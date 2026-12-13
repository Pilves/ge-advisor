"""Use one registered training length on an offline market checkpoint."""

import argparse
import json
import sqlite3
import time
from pathlib import Path

from ge_advisor.settings import parse_gp
from ml.merchant import registry
from ml.merchant.__main__ import display, plan
from ml.merchant_training import ROUNDS, key, replay
from ml.roundtrip import advise, selection
from ml.roundtrip.__main__ import instant, purchase
from ml.roundtrip.market import Market, last_observation

ROOT = advise.ASSETS / "merchant-training-20261202"
RECEIPT = Path(__file__).resolve().parents[2] / "research/r35/merchant-training-freeze.json"


def load(window, rounds):
    name = key(window, rounds)
    receipt = json.loads(RECEIPT.read_bytes())
    base, models, checks, samples = replay.load(registry.ROOT / "resale.json", ROOT)
    if checks != receipt["models"] or checks["reference"] != registry.RESALE:
        raise ValueError("Weights differ from the forecast receipt")
    if {str(k): v for k, v in samples.items()} != receipt["samples"]:
        raise ValueError("Sample metadata changed")
    # Keep the original resting predictions out of the decision. The repriced
    # branch now evaluates exactly the trees that produced the length comparison.
    adjusted = {
        **base,
        "heads": {**base["heads"], "repriced": models[name]["heads"]},
        "variant": "repriced",
    }
    return adjusted, samples[window]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path, help="read-only market backup or archive")
    parser.add_argument("--at", help="time with UTC offset, or latest")
    parser.add_argument("--window", choices=("all", "7", "14", "28"), default="all")
    parser.add_argument("--rounds", type=int, choices=ROUNDS, default=110)
    parser.add_argument("--capital", type=parse_gp, required=True)
    parser.add_argument("--cash", type=lambda s: 0 if s == "0" else parse_gp(s))
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--free", type=int)
    parser.add_argument("--used", type=purchase, action="append", default=[], metavar="ITEM=QTY")
    parser.add_argument("--exclude", type=int, action="append", default=[], metavar="ITEM")
    parser.add_argument("--account-db", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        now = int(time.time())
        ts = (
            last_observation(args.market)
            if args.at == "latest"
            else instant(args.at)
            if args.at
            else now
        )
        if ts > now or any(i <= 0 for i in args.exclude):
            raise ValueError("Use an observed time and positive item IDs")
        budget = advise.Budget(
            args.capital,
            args.cash if args.cash is not None else args.capital,
            args.slots,
            args.free,
            True,
            frozenset(selection.family(i) for i in args.exclude),
            advise.limits(args.used),
        )
        if args.account_db:
            if not args.market.is_file():
                raise ValueError("Use paired market and account backups")
            budget = budget.restrict(args.market, args.account_db, ts)
        market = Market(args.market, as_of=ts if args.market.is_file() else None)
        estimator, sample = load(0 if args.window == "all" else int(args.window), args.rounds)
        result = plan(market, ts, estimator, budget)
        result.update(
            paper_only=True,
            training_dates=sample["dates"],
            training_orders=sample["rows"],
            rounds=args.rounds,
            window=args.window,
        )
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(f"{sample['dates']} training dates, {sample['rows']:,} orders, {args.rounds} rounds")
        if args.at:
            print("Historical prices and limits may have changed.")
        display(result)


if __name__ == "__main__":
    main()
