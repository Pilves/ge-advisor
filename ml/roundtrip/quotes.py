"""Reconstruct the native session screen before applying wallet-dependent sizing."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor import reference_data, settings
from ge_advisor.config import Config
from ge_advisor.engine import score
from ge_advisor.engine.model import Bucket, Context, ItemData
from ge_advisor.ingest import bucket_stale_after_s
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest, midnight

# Do not store a reference wallet's quantities, rank, outstanding buys or held inventory.
# Those change independently for each trading strategy, even at the same instant.
NUMBERS = (
    "E_buy_rank",
    "E_sell_rank",
    "E_buy",
    "E_sell",
    "touch_rate_buy",
    "touch_rate_sell",
    "hourly_buy_vol",
    "hourly_sell_vol",
    "vol_ratio",
    "spread_ratio",
    "persistent_share",
    "quote_join",
    "sigma",
    "z",
    "base_mid",
    "sigma_mid",
    "base_hourly_vol",
    "base_spread",
    "tod_ratio",
    "exit_loss_per_unit",
)
FIELDS = ("ts", "item_id", "family", "buy_limit", "bid", "ask", "unit_profit", *NUMBERS)
STALE = bucket_stale_after_s("5m", Config())


def templates(market, entries):
    limits = {item: limit for item, _, _, limit in entries}
    exempt = reference_data.load_tax_exempt()
    groups = {}
    for group in reference_data.load_buy_limit_groups():
        if len({limits.get(item) for item in group.item_ids}) != 1:
            limits.update(dict.fromkeys(group.item_ids))
        groups.update(dict.fromkeys(group.item_ids, group.group_id))
    return {
        market.index[item]: ItemData(
            item,
            name,
            limits[item],
            item in exempt,
            (),
            (),
            members=bool(members),
            buy_limit_group=groups.get(item),
        )
        for item, name, members, _ in entries
        if limits[item] and limits[item] > 0
    }


def _buckets(times, values):
    return tuple(
        Bucket(ts, high or None, hv, low or None, lv)
        for ts, (low, lv, high, hv) in zip(times, values.tolist(), strict=True)
        if lv or hv
    )


class Screen:
    """One sequential reader per process. Only unchanged hourly windows share history."""

    def __init__(self, market):
        self.market = market
        self.params = settings.load_params("session")
        self.catalogue = self.hours = None

    def rows(self, ts, *, item_id=None):
        market, params = self.market, self.params
        known = market.five.known(ts, 6 * HOUR)[-params.k_recent :]
        times = tuple((known * STEP + market.five.start).tolist())
        if not times or ts - times[-1] > STALE:
            return []
        stamp, entries = market.catalogue(ts)
        if stamp != self.catalogue:
            self.catalogue = stamp
            self.items = templates(market, entries)
        positions = market.hour.known(ts, int(DAY * params.baseline_days))
        hours = tuple((positions * HOUR + market.hour.start).tolist())
        if hours != self.hours:
            self.hours = hours
            self.history = {}
        observed = frozenset(hours)
        # At least two recent buyer prints are mandatory. The exact recency test and
        # everything else about the quote belong to score.evaluate.
        if item_id is None:
            recent = market.five.bars[known]
            possible = np.flatnonzero((recent["hv"][-3:] > 0).sum(axis=0) >= 2).tolist()
        else:
            j = market.index.get(item_id)
            if j not in self.items:
                return []
            single = market.five.bars[known, j]
            possible = [j] if (single["hv"][-3:] > 0).sum() >= 2 else []
        ctx = Context(now=ts, bankroll=0, liquid=0, slots=1)
        candidates = {}
        for j in possible:
            if j not in self.items:
                continue
            bars = recent[:, j] if item_id is None else single
            item = replace(self.items[j], recent_ts=times, recent=_buckets(times, bars))
            if score.prefilter(item, params, ts):
                candidates[j] = item
        missing = [j for j in candidates if j not in self.history]
        for j, values in market.hourly(positions, missing).items():
            self.history[j] = _buckets(hours, values)
        rows = []
        for j, item in candidates.items():
            full = replace(item, baseline=self.history[j], baseline_ts=observed)
            c = score.evaluate(full, params, ctx)
            n = c.numbers
            # Deliberately pass zero cash. This stops after all cash-independent tests
            # and leaves both fill curves available to reapply the sizing tests later.
            if (
                n.get("volume_flip_ok")
                and n["margin_fraction"] >= params.min_margin_fraction
                and min(n["E_buy_rank"], n["E_sell_rank"]) > 0
            ):
                rows.append(
                    (
                        ts,
                        c.item_id,
                        -c.buy_limit_group if c.buy_limit_group else c.item_id,
                        item.buy_limit,
                        c.bid,
                        c.ask,
                        c.unit_profit,
                        *(n.get(k) for k in NUMBERS),
                    )
                )
        return rows


def path_for(root, day):
    return root / (datetime.fromtimestamp(day, UTC).date().isoformat() + ".parquet")


def read_day(path, day, stride):
    """Check panel identity and economic terms before fitting or scoring."""
    frame = pd.read_parquet(path)
    if tuple(frame.columns) != FIELDS:
        raise ValueError(f"{path.name} has an unexpected quote schema")
    if frame.empty:
        return frame
    if (
        not frame.ts.between(day, day + DAY, inclusive="left").all()
        or not (frame.ts % stride == 30).all()
        or frame.duplicated(["ts", "item_id"]).any()
        or not np.isfinite(frame.fillna({"vol_ratio": 0.0}).to_numpy(dtype=float)).all()
        or (frame[["item_id", "buy_limit", "bid", "ask", "unit_profit"]] <= 0).any().any()
    ):
        raise ValueError(f"{path.name} includes invalid or duplicate quotes")
    return frame


def build_day(args):
    tape, out, day, stride = args
    market = Market(tape)
    target = path_for(out, day)
    reader = Screen(market)
    rows = []
    for ts in range(day + 30, day + DAY, stride):
        rows.extend(reader.rows(ts))
    frame = pd.DataFrame.from_records(rows, columns=FIELDS)
    temporary = target.with_suffix(".partial")
    frame.to_parquet(temporary, index=False)
    temporary.replace(target)
    return target.name, len(rows), int(frame.ts.nunique())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True)
    parser.add_argument("--minutes", type=int, default=5, choices=(5, 10, 15, 30))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    tape = Market(args.market)
    if not tape.start <= args.start < args.stop <= tape.stop:
        parser.error("Choose complete days within this cache")
    args.out.mkdir(exist_ok=True, parents=True)
    manifest = args.out / "quotes.json"
    cfg = {"market": digest(args.market / "manifest.json"), "stride": args.minutes * 60}
    if manifest.exists() and json.loads(manifest.read_text()) != cfg:
        parser.error("Use a new folder for a different market or cadence")
    manifest.write_text(json.dumps(cfg, indent=2) + "\n")
    jobs = [
        (args.market, args.out, day, cfg["stride"])
        for day in range(args.start, args.stop, DAY)
        if not path_for(args.out, day).exists()
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        for record in pool.map(build_day, jobs):
            print(*record, flush=True)


if __name__ == "__main__":
    main()
