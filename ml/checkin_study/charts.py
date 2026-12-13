"""Prepare candidate charts without using later prices or offer outcomes."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor.engine import checkins as rules
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, HOUR, Market, digest, midnight
from ml.roundtrip.quotes import templates

OFFSET = 120
BOND = 13190
LAYOUTS = {
    "twice": (8, 20),
    "lunch": (8, 12, 20),
    "four": (8, 12, 16, 20),
    "earlier": (6, 20),
}


def schedule(day, stop, layout):
    if layout not in (*LAYOUTS, "optional") or day % DAY or stop % DAY:
        raise ValueError("Check dates and schedule")
    hours = []
    for d in range(day, stop + 2 * DAY, DAY):
        if layout == "optional":
            kind = "lunch" if (d // DAY) % 2 else "twice"
        else:
            kind = layout
        hours.extend(d + t * HOUR for t in LAYOUTS[kind])
    return [
        (t, (n - t) // HOUR, (f - n) // HOUR)
        for t, n, f in zip(hours, hours[1:], hours[2:], strict=False)
        if t < stop
    ]


def hourly(market, t):
    g = market.hour
    end = g.index(t)
    start = end - rules.HISTORY
    if start < 0 or t % HOUR or end > len(g.seen):
        raise ValueError("Require seventeen full days")
    seen = g.seen[start:end]
    mask = (seen > 0) & (seen < t + OFFSET)
    if mask.sum() < 0.8 * rules.HISTORY or not mask[-3:].any():
        return None, dict(available=int(mask.sum()), last=0)
    arr = np.array(g.bars[start:end])
    arr[~mask] = np.zeros((), dtype=arr.dtype)
    return arr, dict(available=int(mask.sum()), last=int(seen[mask].max()))


def name(t, buy, sell):
    return f"{t}-{buy}-{sell}"


def peers(market, at, options):
    """Reuse the hourly chart across all requested gaps at this observation."""
    arr, stats = hourly(market, at)
    stamp, entries = market.catalogue(at + OFFSET)
    stats.update(catalogue=stamp, at=at, training_catalogue=bool(stamp >= at + OFFSET))
    if arr is None:
        return {k: [] for k in options}, stats
    items = templates(market, entries)
    both = (arr["lv"] > 0) & (arr["hv"] > 0)
    possible = np.flatnonzero((both[-168:].sum(axis=0) >= 84) & (both[-6:].sum(axis=0) >= 3))
    record = {k: [] for k in options}
    for j in possible.tolist():
        item = items.get(j)
        if item is None:
            continue
        prices = tuple(
            rules.Bar(int(low), math.ceil(low), int(q), int(h), int(n)) if q or n else rules.EMPTY
            for low, q, h, n in arr[:, j].tolist()
        )
        key = -item.buy_limit_group if item.buy_limit_group else item.item_id
        for b, s in options:
            offers = rules.screen(item.item_id, key, item.buy_limit, item.exempt, prices, b, s)
            record[b, s].extend(offers)
    return record, stats


def save(path, rows):
    fields = list(rules.Market.__dataclass_fields__)
    frame = pd.DataFrame.from_records(
        [
            (
                o.item_id,
                o.family,
                o.limit,
                o.exempt,
                o.bid,
                o.ask,
                o.recipe,
                o.buy_hours,
                o.sell_hours,
                o.limit_qty,
                [x for p in o.passages for x in p],
                list(o.chart),
            )
            for o in rows
        ],
        columns=fields,
    )
    tmp = path.with_suffix(".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def load(path):
    frame = pd.read_parquet(path)
    out = []
    for row in frame.itertuples(index=False, name=None):
        data = row[-2].tolist()
        samples = tuple(rules.Passage(*data[i : i + 5]) for i in range(0, len(data), 5))
        out.append(rules.Market(*row[:-2], samples, tuple(row[-1].tolist())))
    return out


def chart_files(folder, t, b, s):
    root = folder / name(t, b, s)
    return root.with_suffix(".parquet"), root.with_suffix(".json")


def generate(market, folder, requests, tape_hash):
    folder.mkdir(exist_ok=True, parents=True)
    by_t = {}
    for t, b, s in requests:
        by_t.setdefault(t, set()).add((b, s))
    proof = {
        "engine": digest(Path(rules.__file__)),
        "source": digest(Path(__file__)),
        "tape": tape_hash,
    }
    for t, options in sorted(by_t.items()):
        required = []
        for b, s in sorted(options):
            path, meta = chart_files(folder, t, b, s)
            if meta.exists():
                d = json.loads(meta.read_bytes())
                if d["proof"] != proof or digest(path) != d["sha256"] or [t, b, s] != d["window"]:
                    raise ValueError("Unmatched input or saved chart")
                continue
            required.append((b, s))
        if not required:
            continue
        started = time.monotonic()
        result, stats = peers(market, t, required)
        for (b, s), offers in result.items():
            path, meta = chart_files(folder, t, b, s)
            save(path, offers)
            if offers != load(path):
                raise ValueError("Serialized quote mismatch")
            write_json(
                meta,
                dict(
                    proof=proof,
                    window=[t, b, s],
                    clock=stats,
                    rows=len(offers),
                    sha256=digest(path),
                ),
            )
        print(
            t,
            len(required),
            sum(map(len, result.values())),
            round(time.monotonic() - started, 2),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tape", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True)
    parser.add_argument("--layouts", nargs="+", default=["twice"])
    args = parser.parse_args()
    generate(
        Market(args.tape),
        args.cache,
        [v for k in args.layouts for v in schedule(args.start, args.stop, k)],
        digest(args.tape / "manifest.json"),
    )


if __name__ == "__main__":
    main()
