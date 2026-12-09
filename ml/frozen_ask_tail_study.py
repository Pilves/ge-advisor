"""Check the original frozen seller model's probability of zero or complete execution."""

import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

import numpy as np

from ml import frozen_ask as ask
from ml.frozen_ask_study import FROM, TO
from ml.owner_quantity_labels import offers
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot
from ml.stack_completion_study import ACCOUNT_SHA, MARKET_SHA

HORIZON = 5400


def chance_at_least(crossed, units):
    """A uniform share of V delivers k whole units with probability max(0, 1-k/V)."""
    positive = crossed > units
    chances = np.zeros_like(crossed, dtype=float)
    chances[positive] = 1 - units / crossed[positive]
    return float(chances.mean())


def endpoint(rows, name):
    resolved = [r for r in rows if r["resolved"]]
    # For an interval label, a class counts as certain only if both integer ends require it.
    certain = sum(r[name + "_certain"] for r in rows)
    possible = sum(r[name + "_possible"] for r in rows)
    return {
        "expected_count_all_supported": sum(r[name] for r in rows),
        "observed_count_bounds_all_supported": [certain, possible],
        "expected_count_resolved": sum(r[name] for r in resolved),
        "observed_count_resolved": sum(r[name + "_certain"] for r in resolved),
        "brier_resolved": fmean((r[name] - r[name + "_certain"]) ** 2 for r in resolved),
    }


def run(market, owner, asset):
    if (digest(market), digest(owner), digest(asset)) != (MARKET_SHA, ACCOUNT_SHA, ask.ASSET_SHA):
        raise ValueError("Expected the original frozen development sources")
    model = ask.FrozenAsk.load(asset)
    days = defaultdict(list)
    max_diff = 0
    with open_snapshot(market, owner) as con:
        for order in offers(con, horizon_seconds=HORIZON):
            ts = order["placed_ms"] // 1000
            if not FROM <= ts < TO or not order["placement_time_known"]:
                continue
            item, price, qty = order["item_id"], order["price"], order["total"]
            known, bars = ask.inputs(con, ts, item)
            mean = model.units(ts, item, price, qty, HORIZON, known, bars, allow_retrospective=True)
            if mean is None:
                continue
            funded = ask.funded_bars(bars, ts)
            recent = sum(b.high_vol for b in funded)
            paths = model.paths[item][:, : HORIZON // ask.BAR]
            crossed = recent * np.where(
                paths[:, :, 0] >= price / funded[-1].avg_high, paths[:, :, 1], 0.0
            ).sum(axis=1)
            # Integral of min(q, u*V) over u in [0,1], separately from the scorer.
            mean_again = fmean(v / 2 if v <= qty else qty - qty * qty / (2 * v) for v in crossed)
            max_diff = max(max_diff, abs(mean_again - mean))
            if not np.isclose(mean_again, mean, rtol=1e-13, atol=1e-9):
                raise ValueError("Reconstructed mean differs from the published forecast")
            lo, hi = order["lower"], order["upper"]
            days[datetime.fromtimestamp(ts, UTC).date().isoformat()].append(
                {
                    "resolved": lo == hi,
                    "zero": 1 - chance_at_least(crossed, 1),
                    "full": chance_at_least(crossed, qty),
                    "zero_certain": hi == 0,
                    "zero_possible": lo == 0,
                    "full_certain": lo == qty,
                    "full_possible": hi == qty,
                }
            )
    summary = {
        day: {
            "supported": len(rows),
            "resolved": sum(r["resolved"] for r in rows),
            "zero": endpoint(rows, "zero"),
            "full": endpoint(rows, "full"),
        }
        for day, rows in sorted(days.items())
    }
    if [(x["supported"], x["resolved"]) for x in summary.values()] != [(205, 205), (86, 78)]:
        raise ValueError("Original paired development cohort could not be reproduced")
    return {
        "horizon_s": HORIZON,
        "asset_sha256": ask.ASSET_SHA,
        "market_sha256": MARKET_SHA,
        "owner_sha256": ACCOUNT_SHA,
        "maximum_abs_mean_parity_error_units": max_diff,
        "half_chance_reference_brier": 0.25,
        "days": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("market", "owner", "asset"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.market, args.owner, args.asset), indent=2))
