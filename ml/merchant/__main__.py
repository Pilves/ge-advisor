"""Print a funded, experimental paper plan from an immutable Wiki checkpoint."""

import argparse
import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ge_advisor.engine.tax import break_even_ask, unit_profit
from ge_advisor.settings import parse_gp
from ml.merchant import model
from ml.merchant.registry import load
from ml.resale import model as resale
from ml.roundtrip.__main__ import instant, purchase
from ml.roundtrip.advise import Budget, limits
from ml.roundtrip.market import HOUR, STEP, Market, last_observation
from ml.roundtrip.quotes import FIELDS, STALE, Screen
from ml.roundtrip.selection import choices, family
from ml.roundtrip.wallet import EXEMPT


def plan(market, ts, estimator, budget, *, fills=None):
    """Use only dated quotes and preserve the original planner's account restrictions."""
    direct = estimator.get("schema") == resale.SCHEMA
    runner = resale if direct else model
    runner.validate(estimator)
    if direct and fills is not None:
        raise ValueError("Personal fill ceilings apply only to the eight-predictor models")
    if ts < max(
        market.meta["reconstruct_before"],
        estimator["fit"]["cutoff"],
        estimator.get("table_as_of", 0),
        fills["cutoff"] if fills else 0,
    ):
        raise ValueError("Decision precedes the training cutoff or recorded history")
    known = market.five.known(ts, 6 * HOUR)
    if not len(known) or ts - market.five.start - int(known[-1]) * STEP > STALE:
        raise ValueError("Stale market checkpoint")
    stamp, entries = market.catalogue(ts)
    allowed = {i: name for i, name, members, _ in entries if budget.members or not members}
    report = {
        "at": datetime.fromtimestamp(ts, UTC).isoformat(),
        "variant": "recent" if "table_as_of" in estimator else estimator["variant"],
        "table_as_of": estimator.get("table_as_of"),
        "training_cutoff": estimator["fit"]["cutoff"],
        "owner_cutoff": fills["cutoff"] if fills else None,
        "market_receipt": int(market.five.seen[known[-1]]),
        "catalogue_receipt": stamp,
        "capital": budget.capital,
        "cash": budget.cash,
        "free_slots": budget.free,
        "committed": 0,
        "picks": [],
    }
    if not budget.cash or not budget.free:
        return report
    frame = pd.DataFrame.from_records(Screen(market).rows(ts), columns=FIELDS)
    frame = frame.loc[frame.item_id.isin(allowed.keys() - budget.ignored)]
    if frame.empty:
        return report
    scored = runner.options(market, frame, estimator, budget.capital, budget.slots, fills=fills)
    selected = choices(scored, budget.cash, budget.free, budget.blocked, budget.used, "priority")
    picked = scored.iloc[[i for i, _ in selected]].itertuples(index=False)
    for r, (_, remaining) in zip(picked, selected, strict=True):
        item, bid, ask, qty = r.item_id, r.bid, r.ask, r.qty
        if unit_profit(bid, ask, item in EXEMPT) != r.unit_profit or r.unit_profit < 1:
            raise ValueError("Invalid after-tax margin")
        row = {
            "item_id": item,
            "name": allowed[item],
            "qty": qty,
            "remaining_limit": remaining,
            "bid": bid,
            "ask": ask,
            "cost": bid * qty,
            "unit_profit": int(r.unit_profit),
            "break_even_ask": break_even_ask(bid, item in EXEMPT),
            "p_left": round(float(r.p_pending), 5),
            "expected_marked_gp": round(float(r.gp)),
            "expected_occupied_minutes": round(float(r.hours * 60), 1),
            "ranking_score": round(float(r.priority)),
        }
        if not direct:
            row.update(
                p_purchase=round(float(r.p_buy), 5),
                p_cleared=round(float(r.p_closed), 5),
                expected_held_units=round(float(qty * r.held), 3),
            )
        if "profit_bars" in scored:
            row.update(
                profitable_buyer_bars_last_hour=int(r.profit_bars),
                daily_ask_visits=int(r.daily_sell_runs),
                net_after_one_tick_each_side=unit_profit(bid + 1, ask - 1, item in EXEMPT),
            )
        report["committed"] += bid * qty
        report["picks"].append(row)
    return report


def display(report):
    print(
        f"Paper only | {report['at']} | {report['variant']} | "
        f"{report['committed']:,} of {report['cash']:,} GP reserved"
    )
    if report["variant"] == "repriced":
        print("Forecast includes later price changes by the paper manager. Initial bids only.")
    if not report["picks"]:
        print("No eligible positions.")
    for row in report["picks"]:
        print(
            f"{row['name']} ({row['item_id']})   {row['qty']:,} units   "
            f"bid {row['bid']:,}   ask {row['ask']:,}   break even {row['break_even_ask']:,}"
        )
        print(
            f"  Expected net {row['expected_marked_gp']:+,} GP   "
            f"{row['expected_occupied_minutes']:.1f} minutes   "
            f"chance of stock left after 2 h {row['p_left']:.1%}"
        )
        if "daily_ask_visits" in row:
            print(
                f"  Profitable buyer bars last hour {row['profitable_buyer_bars_last_hour']}/12   "
                f"separate hourly ask visits in 24 h {row['daily_ask_visits']}   "
                f"one tick each side leaves {row['net_after_one_tick_each_side']:+,} GP/unit"
            )
    print("Check current prices, inventory and allowance. Any bid revision needs free cash.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--at", help="dated instant with time zone or 'latest'")
    parser.add_argument("--capital", type=parse_gp, required=True)
    parser.add_argument("--cash", type=lambda s: 0 if s == "0" else parse_gp(s))
    parser.add_argument("--slots", type=int)
    parser.add_argument("--free", type=int)
    parser.add_argument("--f2p", action="store_true")
    parser.add_argument(
        "--variant", choices=(*model.VARIANTS, "recent", *resale.POLICIES), default="combined"
    )
    parser.add_argument("--market-only", action="store_true")
    parser.add_argument("--exclude", type=int, action="append", default=[])
    parser.add_argument("--used", type=purchase, action="append", default=[], metavar="ITEM=QTY")
    parser.add_argument("--account-db", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        now = int(time.time())
        if args.at == "latest":
            ts = last_observation(args.market)
        else:
            ts = instant(args.at) if args.at else now
        if ts > now or any(i <= 0 for i in args.exclude):
            raise ValueError("Use a past decision time and positive item IDs")
        budget = Budget(
            args.capital,
            args.cash if args.cash is not None else args.capital,
            args.slots if args.slots is not None else (3 if args.f2p else 8),
            args.free,
            not args.f2p,
            frozenset(family(i) for i in args.exclude),
            limits(args.used),
        )
        if args.account_db:
            if not args.market.is_file():
                raise ValueError("Use a paired market database with an account checkpoint")
            budget = budget.restrict(args.market, args.account_db, ts)
        estimator, fills = load(args.variant, market_only=args.market_only, as_of=ts)
        market = Market(args.market, as_of=ts if args.market.is_file() else None)
        report = plan(market, ts, estimator, budget, fills=fills)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        display(report)


if __name__ == "__main__":
    main()
