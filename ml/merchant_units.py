"""Audit ten-minute stack fractions on the actual buy and sell offers, in aggregate."""

import argparse
from dataclasses import dataclass
from math import fsum
from pathlib import Path

import pandas as pd

from ml import merchant_volume_owner as first
from ml.merchant_volume import SHARES, eligible
from ml.owner_quantity_labels import bounded_offers
from ml.ranker_refit_build import write_json
from ml.roundtrip import managed, owner
from ml.roundtrip.market import Market, digest, midnight
from ml.snapshots import open_snapshot


@dataclass(frozen=True)
class Observation:
    size: int
    lower: int
    upper: int
    predicted: dict[str, int]

    def __post_init__(self):
        if not 0 <= self.lower <= self.upper <= self.size or self.size <= 0:
            raise ValueError("Invalid execution interval")
        if self.predicted.keys() != SHARES.keys() or any(
            not 0 <= v <= self.size for v in self.predicted.values()
        ):
            raise ValueError("Missing or invalid execution estimate")

    def errors(self, mode):
        """Absolute error and paired change in error, both in fractions of a stack."""
        p = self.predicted[mode]
        control = self.predicted["fitted"]
        # The difference of two absolute deviations is monotone over the feasible
        # interval, including when either forecast lies inside it.
        left = abs(p - self.lower) - abs(control - self.lower)
        right = abs(p - self.upper) - abs(control - self.upper)
        return (
            max(0, self.lower - p, p - self.upper) / self.size,
            max(p - self.lower, self.upper - p) / self.size,
            min(left, right) / self.size,
            max(left, right) / self.size,
        )


def aggregate(samples):
    if not samples:
        return {"offers": 0}
    n = len(samples)
    known = [r for r in samples if r.lower == r.upper]
    results = {}
    for mode in SHARES:
        errors = zip(*(r.errors(mode) for r in samples), strict=True)
        low, high, paired_low, paired_high = [fsum(v) / n for v in errors]
        results[mode] = {
            "first_units": sum(r.predicted[mode] > 0 for r in samples),
            "fraction": fsum(r.predicted[mode] / r.size for r in samples) / n,
            "absolute_error": [low, high],
            "error_change_vs_fitted": [paired_low, paired_high],
            "resolved_error": (
                fsum(abs(r.predicted[mode] - r.lower) / r.size for r in known) / len(known)
                if known
                else None
            ),
        }
    return {
        "offers": n,
        "resolved": len(known),
        "observed": [
            fsum(r.lower / r.size for r in samples) / n,
            fsum(r.upper / r.size for r in samples) / n,
        ],
        "models": results,
    }


def units(live, bars, tables, row, active, buy):
    """Count all credited units up to the posted stack and the observed exposure."""
    start, end = active
    history = bars.history(row.item_id, row.ts)
    table = tables["g0b.json"]["buy" if buy else "sell"]
    position = live.position(row.price, history, buy)
    scale, smooth = live.scale_at(table, row.price, position)
    large = row.price < 1000 and not smooth
    tail = live.tail_at(table, row.price)
    queue = live._queue(row.price, history, buy)[0] if large else 0
    queues = dict.fromkeys(SHARES, queue)
    filled = dict.fromkeys(SHARES, 0)
    step = first.STEP_MS
    for at in range(start // step * step, end, step):
        bar = bars.get(row.item_id, at // 1000)
        if bar is None:
            continue
        side = first.overlap(bar.low if buy else bar.high, at, start, end)
        if side is None or side.volume <= 0:
            continue
        for mode, pair in SHARES.items():
            if mode == "through" and not eligible(side, row.price, buy, start, at):
                continue
            amount, queues[mode] = live.take(
                row.price, side, buy, large, scale * pair[0 if buy else 1], queues[mode], tail
            )
            filled[mode] = min(row.qty, filled[mode] + amount)
    indicators = first.simulated(live, bars, tables, row, active, buy)
    if {k: v > 0 for k, v in filled.items()} != indicators:
        raise ValueError("First-unit result changed")
    return filled


def interval(record, row, start):
    """Use only the intersection of defensible quantity and first-unit bounds."""
    low, high = 0, row.qty
    if record is not None:
        if (row.qty, row.price, row.item_id, start) != (
            record["total"],
            record["price"],
            record["item_id"],
            record["placed_ms"],
        ):
            raise ValueError("Different offer terms")
        low, high = record["lower"], record["upper"]
    if not pd.isna(row.label):
        if row.label == 1:
            low = max(1, low)
        elif row.label == 0:
            high = 0
        else:
            raise ValueError("Unknown first-unit label")
    if low > high:
        raise ValueError("Quantity and first-unit evidence disagree")
    return low, high


def evaluate(tape, snapshot, account, start, stop, *, frozen):
    market = Market(tape)
    if not market.meta["reconstruct_before"] <= start < stop <= market.stop:
        raise ValueError("Use a dated observations period")
    factory = managed.wrapper(market, stop)
    engine = {k: factory.keywords[k] for k in ("live", "bars", "tables")}
    times = first.windows(snapshot, account)
    sides = {}
    for side in owner.SIDES:
        raw = owner.extract(market, snapshot, account, side, start, stop, frozen=frozen)
        if raw is None:
            sides[side] = {"offers": 0}
            continue
        with open_snapshot(snapshot, account) as db:
            amounts = dict(
                bounded_offers(
                    db, side=side, as_of=stop if frozen else None, horizon_seconds=owner.HORIZON
                )
            )
        frame, _, supported = raw
        samples, full = [], []
        for row in frame.loc[supported].itertuples(index=False):
            active = times[row.offer_id]
            lower, upper = interval(amounts.get(row.offer_id), row, active[0])
            prediction = units(**engine, row=row, active=active, buy=side == "buy")
            sample = Observation(row.qty, lower, upper, prediction)
            samples.append(sample)
            if active[1] - active[0] == 1000 * owner.HORIZON:
                full.append(sample)
        sides[side] = {**aggregate(samples), "active_for_ten_minutes": aggregate(full)}
    return dict(start=start, stop=stop, market=digest(tape / "manifest.json"), sides=sides)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    for name in ("snapshot", "account", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True)
    parser.add_argument("--frozen", action="store_true")
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    value = evaluate(
        args.market, args.snapshot, args.account, args.start, args.stop, frozen=args.frozen
    )
    write_json(args.out, value)


if __name__ == "__main__":
    main()
