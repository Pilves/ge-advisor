"""Compare a refreshed repricing model against its older version on a saved market."""

import argparse
import json
import sqlite3
import time
from pathlib import Path

from ge_advisor.settings import parse_gp
from ml.merchant import registry
from ml.merchant.__main__ import display, plan
from ml.merchant_refresh import POLICIES, replay
from ml.roundtrip import advise, selection
from ml.roundtrip.__main__ import instant, purchase
from ml.roundtrip.market import Market, last_observation

WEIGHTS = advise.ASSETS / "merchant-refresh-20261212.json"
RECEIPT = Path(__file__).resolve().parents[2] / "research/r35/merchant-refresh-freeze.json"


def load():
    receipt = json.loads(RECEIPT.read_bytes())
    base, later, checks = replay.load(registry.ROOT / "resale.json", WEIGHTS)
    if checks != receipt["models"] or checks["reference"] != registry.RESALE:
        raise ValueError("The weights differ from the forecast receipt")
    if receipt["sample"] != later["fit"]:
        raise ValueError("The supervised sample has changed")
    return base, later


def board(market, at, budget, base, later, variant):
    estimate = replay.estimator(base, later, variant)
    report = plan(market, at, estimate, budget)
    weights = later if variant in ("trees", "both") else base
    table = later if variant in ("table", "both") else base
    report.update(
        paper_only=True,
        refresh=variant,
        training_cutoff=weights["fit"]["cutoff"],
        training_orders=weights["fit"]["orders"],
        table_as_of=table["fit"]["cutoff"],
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--at", help="time with UTC offset, or latest")
    parser.add_argument("--variant", choices=POLICIES, default="both")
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
        at = (
            last_observation(args.market)
            if args.at == "latest"
            else instant(args.at)
            if args.at
            else now
        )
        if at > now or any(i <= 0 for i in args.exclude):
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
            budget = budget.restrict(args.market, args.account_db, at)
        market = Market(args.market, as_of=at if args.market.is_file() else None)
        base, later = load()
        result = board(market, at, budget, base, later, args.variant)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(f"Update {args.variant} | {result['training_orders']:,} orders | 110 rounds")
        if args.at:
            print("Historical prices and limits may have changed.")
        display(result)


if __name__ == "__main__":
    main()
