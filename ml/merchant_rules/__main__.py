"""Plan a paper GE board using just rules and a dated market checkpoint."""

import argparse
import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ge_advisor.engine.tax import break_even_ask
from ge_advisor.settings import parse_gp
from ml.merchant_rules import CAPITAL, RULES, formula
from ml.roundtrip.__main__ import instant, purchase
from ml.roundtrip.advise import Budget, limits
from ml.roundtrip.market import HOUR, STEP, Market, last_observation
from ml.roundtrip.quotes import FIELDS, STALE, Screen
from ml.roundtrip.selection import choices, family
from ml.roundtrip.wallet import EXEMPT


def board(market, at, wallet, score="repeat"):
    """Read the chart once. Allocation applies cash, slots and shared allowances together."""
    if score not in RULES or at < market.meta["reconstruct_before"] or at > market.stop:
        raise ValueError("Check ranking, decision time and recorded receipts")
    visible = market.five.known(at, 6 * HOUR)
    if not len(visible) or at - (market.five.start + visible[-1] * STEP) > STALE:
        raise ValueError("Stale market checkpoint")
    stamp, entries = market.catalogue(at)
    allowed = {i: name for i, name, members, _ in entries if wallet.members or not members}
    report = dict(
        at=datetime.fromtimestamp(at, UTC).isoformat(),
        market_receipt=int(market.five.seen[visible[-1]]),
        catalogue_receipt=stamp,
        method=score,
        cash=wallet.cash,
        capital=wallet.capital,
        free_slots=wallet.free,
        committed=0,
        picks=[],
    )
    if not wallet.free or not wallet.cash:
        return report
    frame = pd.DataFrame.from_records(Screen(market).rows(at), columns=FIELDS)
    frame = frame.loc[frame.item_id.isin(allowed.keys() - wallet.ignored)]
    table = formula.ranked(market, frame, wallet.capital, slots=wallet.slots, explain=True)
    for i, remaining in choices(
        table, wallet.cash, wallet.free, wallet.blocked, wallet.used, score
    ):
        order = table.iloc[[i]].to_dict("records")[0]
        item = order["item_id"]
        report["committed"] += order["cost"]
        report["picks"].append(
            dict(
                **order,
                name=allowed[item],
                break_even=break_even_ask(order["bid"], item in EXEMPT),
                remaining_limit=remaining,
            )
        )
    return report


def display(out):
    print(f"Paper board  {out['at']}  {out['method']}  {out['committed']:,}/{out['cash']:,} GP")
    if not out["picks"]:
        print("No qualifying orders for this budget.")
    for row in out["picks"]:
        print(
            f"{row['name']} ({row['item_id']})  {row['qty']:,} × {row['bid']:,} GP"
            f"  ask {row['ask']:,}  break even {row['break_even']:,}"
            f"  after tax {row['unit_profit']:+,}/unit  reserve {row['cost']:,}"
        )
        print(
            f"  At 10% volume, {row['filled_10']}/48 bought something and "
            f"{row['exited_10']}/48 resold everything bought."
            f"  Lowest tested rate {row['repeat']:+,.0f} GP/slot-hour."
        )
    print("Overlapping historical paths. These counts do not estimate future fill probabilities.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path, help="checkpointed market database or archive")
    parser.add_argument("--score", choices=RULES, default="repeat")
    parser.add_argument("--at", help="ISO timestamp with offset, or latest. Defaults to now.")
    parser.add_argument("--capital", type=parse_gp, default=CAPITAL)
    parser.add_argument("--cash", type=lambda x: 0 if x == "0" else parse_gp(x))
    parser.add_argument("--slots", type=int)
    parser.add_argument("--free", type=int)
    parser.add_argument("--f2p", action="store_true")
    parser.add_argument("--exclude", type=int, action="append", default=[])
    parser.add_argument("--used", type=purchase, action="append", default=[])
    parser.add_argument("--account-db", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        now = int(time.time())
        at = (
            now
            if args.at is None
            else (last_observation(args.market) if args.at == "latest" else instant(args.at))
        )
        if at > now or any(i < 1 for i in args.exclude):
            raise ValueError("Use a past decision time and positive item IDs")
        wallet = Budget(
            args.capital,
            args.capital if args.cash is None else args.cash,
            args.slots if args.slots is not None else (3 if args.f2p else 8),
            args.free,
            not args.f2p,
            frozenset(family(i) for i in args.exclude),
            limits(args.used),
        )
        if args.account_db:
            if not args.market.is_file():
                raise ValueError("Use a contemporaneous pair of database backups")
            wallet = wallet.restrict(args.market, args.account_db, at)
        market = Market(args.market, as_of=at if args.market.is_file() else None)
        out = board(market, at, wallet, args.score)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(out, indent=2, allow_nan=False))
    else:
        display(out)


if __name__ == "__main__":
    main()
