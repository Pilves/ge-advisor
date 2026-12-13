"""Reproduce the empty 100M GP, eight-slot paper board on a saved market."""

import argparse
import json
import sqlite3
import time
from pathlib import Path

from ml.merchant import registry
from ml.merchant.__main__ import display, plan
from ml.merchant_stacks import CAPITAL, POLICIES, SLOTS, replay
from ml.roundtrip import advise
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import Market, last_observation

WEIGHTS = advise.ASSETS / "merchant-stacks-20261202"
RECEIPT = Path(__file__).resolve().parents[2] / "research/r35/merchant-stacks-freeze.json"


def load(variant):
    if variant not in POLICIES:
        raise ValueError("Unknown training policy")
    receipt = json.loads(RECEIPT.read_bytes())
    base, models, checks, samples = replay.load(registry.ROOT / "resale.json", WEIGHTS)
    if (
        receipt["models"] != checks
        or checks["reference"] != registry.RESALE
        or receipt["samples"] != samples
        or receipt["rankings"] != list(POLICIES)
    ):
        raise ValueError("Weights or samples differ from the forecast receipt")
    estimator = {
        **base,
        "heads": {**base["heads"], "repriced": models[variant]["heads"]},
        "variant": "repriced",
    }
    return estimator, samples[variant]


def board(market, at, variant):
    estimator, sample = load(variant)
    report = plan(market, at, estimator, advise.Budget(CAPITAL, CAPITAL, SLOTS))
    report.update(
        paper_only=True,
        training_sizes=variant,
        training_orders=sample["rows"],
        training_dates=sample["dates"],
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path, help="read-only market backup or archive")
    parser.add_argument("--at", required=True, help="time with UTC offset, or latest")
    parser.add_argument("--variant", choices=POLICIES, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        at = last_observation(args.market) if args.at == "latest" else instant(args.at)
        if at > int(time.time()):
            raise ValueError("Use an observed time")
        market = Market(args.market, as_of=at if args.market.is_file() else None)
        result = board(market, at, args.variant)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print("Historical paper comparison with 100M GP, eight empty slots and no prior orders.")
        print(args.variant, f"{result['training_orders']:,} training orders")
        display(result)
