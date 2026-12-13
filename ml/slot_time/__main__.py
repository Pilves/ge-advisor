"""Plan one funded paper board for a player with a limited time to enter new bids."""

import argparse
import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ge_advisor.engine.tax import break_even_ask, unit_profit
from ge_advisor.settings import parse_gp
from ml.merchant import registry
from ml.roundtrip import advise, selection
from ml.roundtrip.__main__ import instant, purchase
from ml.roundtrip.market import HOUR, STEP, Market, last_observation
from ml.roundtrip.quotes import FIELDS, STALE, Screen
from ml.roundtrip.wallet import EXEMPT
from ml.slot_time import model


def plan(market, at, fitted, budget, minutes, rule="release"):
    """Estimate reuse before the final possible bid. Charge tax on whole units."""
    estimator, reference = fitted
    model.validate(estimator)
    if type(minutes) is not int or minutes not in range(5, 61, 5) or rule not in model.POLICIES:
        raise ValueError("Choose a supported policy and 5 to 60 entry minutes in steps of five")
    if at < max(market.meta["reconstruct_before"], estimator["fit"]["cutoff"]):
        raise ValueError("Use a decision time after training and after recorded history begins")
    positions = market.five.known(at, 6 * HOUR)
    if not len(positions) or at - market.five.start - int(positions[-1]) * STEP > STALE:
        raise ValueError("Use a recent market checkpoint or specify a historical time")
    stamp, entries = market.catalogue(at)
    allowed = {i: name for i, name, members, _ in entries if budget.members or not members}
    report = {
        "at": datetime.fromtimestamp(at, UTC).isoformat(),
        "rule": rule,
        "training_cutoff": estimator["fit"]["cutoff"],
        "market_receipt": int(market.five.seen[positions[-1]]),
        "catalogue_receipt": stamp,
        "entry_minutes": minutes,
        "capital": budget.capital,
        "cash": budget.cash,
        "free_slots": budget.free,
        "committed": 0,
        "picks": [],
    }
    if not budget.cash or not budget.free:
        return report
    frame = pd.DataFrame.from_records(Screen(market).rows(at), columns=FIELDS)
    frame = frame.loc[frame.item_id.isin(allowed.keys() - budget.ignored)]
    available = model.proposals(market, frame, estimator, reference, budget.capital, budget.slots)
    chances = minutes // 5
    scored = model.rank(available, budget.capital, budget.slots, chances)
    selected = selection.choices(
        scored, budget.cash, budget.free, budget.blocked, budget.used, rule
    )
    for index, remaining in selected:
        item, bid, ask, qty = (int(scored[k].iat[index]) for k in ("item_id", "bid", "ask", "qty"))
        profit = unit_profit(bid, ask, item in EXEMPT)
        if profit <= 0 or profit != scored.unit_profit.iat[index] or qty > remaining:
            raise ValueError("Infeasible order or incorrect after-tax margin")
        row = scored.iloc[index]
        freed = row[model.COLUMNS[chances - 2]] if chances > 1 else 0
        pick = {
            "item_id": item,
            "name": allowed[item],
            "qty": qty,
            "remaining_limit": remaining,
            "bid": bid,
            "ask": ask,
            "unit_profit": profit,
            "break_even_ask": break_even_ask(bid, item in EXEMPT),
            "cost": bid * qty,
            "expected_marked_gp": round(float(row.profit)),
            "expected_occupied_minutes": round(float(60 * row.hours), 1),
            "p_stock_left_2h": round(float(row.p_pending), 5),
            "p_free_for_new_bid": round(float(freed), 5),
            "release_score_gp": round(float(row.release)),
            "hourly_score_gp_per_hour": round(float(row.hourly)),
            "mean_time_score_gp": round(float(row["mean"])),
        }
        report["committed"] += pick["cost"]
        report["picks"].append(pick)
    return report


def display(out):
    print(
        f"Paper board at {out['at']}  |  {out['entry_minutes']} min for new bids  |  {out['rule']}"
    )
    print(f"Reserved {out['committed']:,} of {out['cash']:,} GP across {len(out['picks'])} slots")
    for p in out["picks"]:
        print(
            f"{p['name']} ({p['item_id']})   {p['qty']:,} units   bid {p['bid']:,}   "
            f"ask {p['ask']:,}   break even {p['break_even_ask']:,}"
        )
        print(
            f"  Estimated net {p['expected_marked_gp']:+,} GP   "
            f"occupied {p['expected_occupied_minutes']:.1f} min   "
            f"free by last bid {p['p_free_for_new_bid']:.0%}   "
            f"stock left at two hours {p['p_stock_left_2h']:.0%}"
        )
    if not out["picks"]:
        print("No eligible bids for this board.")
    print("Cancellations can free slots. The manager may revise prices. Gains are estimates.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path, help="read-only market backup or prepared archive")
    parser.add_argument(
        "--entry-minutes",
        type=int,
        default=60,
        help="remaining entry time in five-minute steps, including now",
    )
    parser.add_argument("--rule", choices=model.POLICIES, default="release")
    parser.add_argument("--capital", type=parse_gp, required=True)
    parser.add_argument("--cash", type=lambda s: 0 if s == "0" else parse_gp(s))
    parser.add_argument("--slots", type=int)
    parser.add_argument("--free", type=int)
    parser.add_argument("--f2p", action="store_true")
    parser.add_argument(
        "--at",
        type=lambda s: s if s == "latest" else instant(s),
        help="time with UTC offset or latest",
    )
    parser.add_argument("--account-db", type=Path)
    parser.add_argument("--exclude", type=int, action="append", default=[], metavar="ITEM")
    parser.add_argument("--used", type=purchase, action="append", default=[], metavar="ITEM=QTY")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        now = int(time.time())
        at = now if args.at is None else args.at
        if at == "latest":
            at = last_observation(args.market)
        if at > now or any(i <= 0 for i in args.exclude):
            raise ValueError("Choose an observed time and positive item IDs")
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
                raise ValueError("Pair an account checkpoint with a market database")
            budget = budget.restrict(args.market, args.account_db, at)
        fitted = model.load(
            advise.ASSETS / "slot-time-20261202.json",
            registry.ROOT / "resale.json",
            expected=model.PIN,
        )
        market = Market(args.market, as_of=at if args.market.is_file() else None)
        out = plan(market, at, fitted, budget, args.entry_minutes, args.rule)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(out, indent=2, allow_nan=False))
    else:
        if args.at is not None:
            print("Historical prices and limits may have changed.")
        display(out)


if __name__ == "__main__":
    main()
