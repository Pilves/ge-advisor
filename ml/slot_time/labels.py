"""Recover the separate release times underlying the managed order labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.resale import labels, model
from ml.roundtrip import managed
from ml.roundtrip.market import STEP, Market, digest
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.selection import Offer, family

KEYS = (*labels.TERMS, "available")
TIMES = ("half_steps", "full_steps")


def release(factory, market, row):
    """Use whole steps until the manager frees the slot, censored at two hours."""
    order = Offer(row.item_id, family(row.item_id), row.bid, row.ask, row.qty, row.qty)
    paths = [labels.one(factory, market, order, row.ts, row.unit_profit, k) for k in labels.SCALES]
    recorded = np.array([getattr(row, k) for k in labels.TARGETS])
    if not np.allclose(recorded, np.mean(paths, axis=0), rtol=0, atol=1e-12):
        raise ValueError("Replayed orders disagree with the original labels")
    values = np.array([p[2] * 3600 / STEP for p in paths])
    steps = np.rint(values).astype(int)
    if (steps < 1).any() or (steps > HORIZON // STEP).any() or not np.allclose(values, steps):
        raise ValueError("Invalid occupied duration")
    return tuple(steps.tolist())


def validate_panel(market, frame, cutoff):
    if (
        frame.duplicated(["ts", "item_id"]).any()
        or (frame.ts % HORIZON != 30).any()
        or (frame.ts + HORIZON >= cutoff).any()
        or (frame.available >= cutoff).any()
        or (frame.available <= frame.ts).any()
    ):
        raise ValueError("Incomplete, late or duplicated training order")
    indices = market.five.index(frame.ts.to_numpy())[:, None] + np.arange(HORIZON // STEP)
    if (indices < 0).any() or (indices >= len(market.five.seen)).any():
        raise ValueError("Order outside the training archive")
    seen = market.five.seen[indices]
    if (seen <= 0).any() or not np.array_equal(seen.max(axis=1), frame.available.to_numpy()):
        raise ValueError("Mismatched outcome receipts")


def generate(tape, root, reference, output, shard, parts):
    if not 0 <= shard < parts:
        raise ValueError("Invalid shard")
    model.validate(reference)
    if digest(tape / "manifest.json") != reference["sources"]["market"]:
        raise ValueError("Expected the archived training market")
    market = Market(tape)
    cutoff = reference["fit"]["cutoff"]
    factory = managed.wrapper(market, cutoff)
    manifest = json.loads((root / "labels.json").read_bytes())
    output.mkdir(parents=True, exist_ok=True)
    for name in sorted(reference["sources"]["panels"])[shard::parts]:
        source = root / name
        if digest(source) != manifest.get(name):
            raise ValueError("Unregistered label panel")
        dest = output / name
        if dest.exists():
            raise FileExistsError(dest)
        frame = pd.read_parquet(source)
        validate_panel(market, frame, cutoff)
        values = [release(factory, market, row) for row in frame.itertuples(index=False)]
        result = frame.loc[:, list(KEYS)].copy()
        result[list(TIMES)] = pd.DataFrame(values, columns=TIMES, index=frame.index)
        result.to_parquet(dest, index=False)
        print(name, len(result), digest(dest), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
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
