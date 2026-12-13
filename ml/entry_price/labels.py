"""Compare adjacent whole-GP bids on identical stacks and historical intervals."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor.engine.tax import unit_profit
from ml.resale import labels, model
from ml.roundtrip import managed
from ml.roundtrip.market import Market, digest
from ml.roundtrip.selection import Offer, family
from ml.roundtrip.wallet import EXEMPT
from ml.slot_time.labels import validate_panel

CHANGES = {"lower": -1, "higher": 1}
OUTCOMES = tuple(model.BOUNDS)
KEYS = (*labels.TERMS, "available")
FIELDS = (*KEYS, "change", *OUTCOMES, "raw_gp")


def eligible(bid, profit, change):
    """Treat the original market screen as given. Stay in the same execution band."""
    if change not in (-1, 1):
        raise ValueError("Change the bid by one GP at a time")
    return (bid >= 2) & (bid <= 998) & (profit > change) & (profit > 0)


def evaluate(factory, market, row, change):
    bid = row.bid + change
    profit = unit_profit(bid, row.ask, row.item_id in EXEMPT)
    if profit != row.unit_profit - change or profit <= 0 or bid <= 0:
        raise ValueError("Invalid bid, tax or net spread")
    order = Offer(row.item_id, family(row.item_id), bid, row.ask, row.qty, row.qty)
    paths = [labels.one(factory, market, order, row.ts, profit, scale) for scale in labels.SCALES]
    return np.mean(paths, axis=0)


def pairs(factory, market, frame):
    """Verify the original replay before crediting either alternative."""
    results = []
    for row in frame.loc[eligible(frame.bid, frame.unit_profit, -1)].itertuples(index=False):
        original = [getattr(row, k) for k in labels.TARGETS]
        if not np.allclose(evaluate(factory, market, row, 0), original, atol=1e-12, rtol=0):
            raise ValueError("Original managed order did not reproduce")
        terms = [getattr(row, k) for k in KEYS]
        for change in CHANGES.values():
            if eligible(row.bid, row.unit_profit, change):
                values = evaluate(factory, market, row, change)
                results.append((*terms, change, *values[: len(OUTCOMES)], values[-1]))
    return pd.DataFrame.from_records(results, columns=FIELDS)


def generate(tape, root, reference, output, shard, parts):
    if not 0 <= shard < parts:
        raise ValueError("Invalid partition")
    model.validate(reference)
    if digest(tape / "manifest.json") != reference["sources"]["market"]:
        raise ValueError("Use the original training archive")
    market = Market(tape)
    cutoff = reference["fit"]["cutoff"]
    factory = managed.wrapper(market, cutoff)
    manifest = json.loads((root / "labels.json").read_bytes())
    output.mkdir(parents=True, exist_ok=True)
    for name in sorted(reference["sources"]["panels"])[shard::parts]:
        source, dest = root / name, output / name
        if digest(source) != manifest.get(name):
            raise ValueError("Unexpected original outcome panel")
        if dest.exists():
            raise FileExistsError(dest)
        frame = pd.read_parquet(source)
        validate_panel(market, frame, cutoff)
        responses = pairs(factory, market, frame)
        if responses.duplicated(["ts", "item_id", "change"]).any():
            raise ValueError("Repeated price alternatives")
        responses.to_parquet(dest, index=False)
        print(name, len(responses), digest(dest), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(
        args.market,
        args.labels,
        json.loads(args.reference.read_bytes()),
        args.out,
        args.shard,
        args.parts,
    )


if __name__ == "__main__":
    main()
