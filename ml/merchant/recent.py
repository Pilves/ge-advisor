"""Chronological updates to the public item table, with all tree weights fixed."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.merchant import memory, model
from ml.roundtrip import fit
from ml.roundtrip.market import DAY, STEP, Market, digest, midnight
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.quotes import path_for, read_day

SCHEMA = "daily-item-prior-v1"


def aggregate(candidates, at):
    """Expose only the preceding 14 days of completely published opportunities."""
    earlier = candidates.loc[
        (candidates.ts >= at - memory.WINDOW)
        & (candidates.ts + HORIZON < at)
        & (candidates.available < at)
    ]
    if earlier.empty or at % DAY or not (earlier.ts % HORIZON == 30).all():
        raise ValueError("Expected supported canonical orders before a UTC boundary")
    return {
        "as_of": at,
        "last_issue": int(earlier.ts.max()),
        "last_receipt": int(earlier.available.max()),
        "count": len(earlier),
        "memory": memory.summarize(earlier, at),
    }


def build(tape, quotes, start, last):
    """Reconstruct canonical decisions from public receipts, independent of wallet picks."""
    market = Market(tape)
    signature = digest(tape / "manifest.json")
    if (
        start % DAY
        or last % DAY
        or start - memory.WINDOW < market.meta["reconstruct_before"]
        or last < start
        or last > market.stop
        or not (market.five.seen >= last).any()
        or json.loads((quotes / "quotes.json").read_bytes())
        != {"market": signature, "stride": STEP}
    ):
        raise ValueError("Use a full dated lookback on matching five-minute panels")
    panels, parts, windows = {}, [], {}
    for day in range(start - memory.WINDOW, last, DAY):
        source = path_for(quotes, day)
        panels[source.name] = digest(source)
        raw = read_day(source, day, STEP)
        canonical = raw.loc[raw.ts % HORIZON == 30]
        data = fit.examples(market, canonical, last, execution="queue")
        if data is not None:
            parts.append(data[list(memory.INPUTS)])
        # Some labels from the last block of a day arrive on a subsequent day.
        # Aggregate masks on both horizon and receipt, including for old backfills.
        if day + DAY >= start:
            windows[str(day + DAY)] = aggregate(pd.concat(parts, ignore_index=True), day + DAY)
            print(source.name, windows[str(day + DAY)]["count"], flush=True)
    return {
        "schema": SCHEMA,
        "first": start,
        "last": last,
        "market": signature,
        "panels": panels,
        "windows": windows,
    }


def select(archive, issued):
    """Select the UTC day directly. Never search ahead for a missing lookup."""
    if archive.get("schema") != SCHEMA or issued < archive["first"]:
        raise ValueError("No earlier item-history update")
    boundary = min(int(issued) // DAY * DAY, archive["last"])
    table = archive["windows"].get(str(boundary))
    if (
        not table
        or boundary > issued
        or boundary % DAY
        or table["as_of"] != boundary
        or not 0 < table["last_issue"] < boundary - HORIZON
        or not table["last_issue"] < table["last_receipt"] < boundary
    ):
        raise ValueError("Missing or future item history")
    return table


def predict(archive, estimator, frame, design, qty):
    """Updates can cross a day boundary in an audit of past placements."""
    if estimator["variant"] != "memory":
        raise ValueError("Use the memory-only fit")
    blocks = []
    for day, indices in frame.groupby(frame.ts // DAY).indices.items():
        window = select(archive, int(day * DAY))
        part = model.predict(
            {**estimator, "memory": window["memory"]},
            frame.iloc[indices],
            design.iloc[indices],
            qty[indices],
        )
        part.index = indices
        blocks.append(part)
    return pd.concat(blocks).sort_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--first", type=midnight, required=True)
    parser.add_argument("--last", type=midnight, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Choose a fresh JSON result")
    result = build(args.market, args.quotes, args.first, args.last)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
