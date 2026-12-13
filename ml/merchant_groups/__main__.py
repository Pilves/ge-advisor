"""Plan one funded paper board using a fixed subset of trader signals."""

import argparse
import json
import sqlite3
import time
from pathlib import Path

from ge_advisor.settings import parse_gp
from ml.merchant.__main__ import display, plan
from ml.merchant_groups import registry
from ml.roundtrip import advise, selection
from ml.roundtrip.__main__ import instant, purchase
from ml.roundtrip.market import Market, last_observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path, help="read-only market backup or archive")
    parser.add_argument("--variant", choices=registry.VARIANTS, default="selected")
    parser.add_argument("--at", help="time with UTC offset or latest")
    parser.add_argument("--capital", type=parse_gp, required=True)
    parser.add_argument("--cash", type=lambda s: 0 if s == "0" else parse_gp(s))
    parser.add_argument("--slots", type=int)
    parser.add_argument("--free", type=int)
    parser.add_argument("--f2p", action="store_true")
    parser.add_argument("--account-db", type=Path)
    parser.add_argument("--used", type=purchase, action="append", default=[], metavar="ITEM=QTY")
    parser.add_argument("--exclude", type=int, action="append", default=[], metavar="ITEM")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        now = int(time.time())
        if args.at == "latest":
            at = last_observation(args.market)
        else:
            at = instant(args.at) if args.at else now
        if at > now or any(i <= 0 for i in args.exclude):
            raise ValueError("Use an observed time and positive item IDs")
        budget = advise.Budget(
            args.capital,
            args.cash if args.cash is not None else args.capital,
            args.slots if args.slots is not None else (3 if args.f2p else 8),
            args.free,
            not args.f2p,
            frozenset(selection.family(i) for i in args.exclude),
            advise.limits(args.used),
        )
        if args.account_db:
            if not args.market.is_file():
                raise ValueError("Use a paired market backup with an account checkpoint")
            budget = budget.restrict(args.market, args.account_db, at)
        estimator, included = registry.load(args.variant)
        market = Market(args.market, as_of=at if args.market.is_file() else None)
        out = plan(market, at, estimator, budget)
        out.update(subset=args.variant, groups=included)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(out, indent=2, allow_nan=False))
    else:
        if args.at:
            print("Historical prices and limits may have changed.")
        print(f"Additional inputs ({args.variant})   {', '.join(included) or 'none'}")
        display(out)


if __name__ == "__main__":
    main()
