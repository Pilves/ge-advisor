"""Build the single registered pre-November 11 public ask proxy asset from the frozen market."""

import argparse
import json
from pathlib import Path

import numpy as np

from ml import frozen_ask as ask
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot
from ml.stack_completion_study import MARKET_SHA


def build(market, output):
    if digest(market) != MARKET_SHA:
        raise ValueError("Expected the registered November 19 21:14 market copy")
    with open_snapshot(market, market_only=True) as conn:
        ids, clocks, paths = ask.train(conn)
    np.savez_compressed(output, item_id=ids, issue=clocks, paths=paths)
    return {
        "market_sha256": MARKET_SHA,
        "asset_sha256": digest(output),
        "trajectories": len(ids),
        "items": len(set(ids.tolist())),
        "usable_items": len(ask.FrozenAsk.load(output).paths),
        "issue_starts": sorted(set(clocks.tolist())),
        "last_training_bar_close": int(max(clocks)) + ask.STEPS * ask.BAR,
        "training_cutoff": ask.CUTOFF,
        "owner_labels_in_fit": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.market, args.output), indent=2))
