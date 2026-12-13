"""Generate one read-only OSRS paper board for a chosen trading schedule."""

import argparse
import hashlib
import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

from ge_advisor.engine.tax import break_even_ask, unit_profit
from ge_advisor.settings import parse_gp
from ml.ask_choice import __main__ as passive
from ml.merchant import __main__ as merchant
from ml.merchant import registry
from ml.overnight import __main__ as overnight
from ml.overnight.menu import CAPITALS, START
from ml.roundtrip import advise, selection
from ml.roundtrip.__main__ import instant, purchase
from ml.roundtrip.market import DAY, Market, last_observation, midnight
from ml.roundtrip.wallet import EXEMPT
from ml.slot_time import __main__ as slot_time

OVERNIGHT_SHA = "e0eba392df25f63013fbe29ab7e0610c0213e522695ca40ebe49472fbb35a1c3"
POLICIES = {
    "active": "repriced",
    "single": "profit",
    "fixed": "joint",
    "overnight": "ml_rank",
}
EXPLANATIONS = {
    "active": "Rank by expected GP per occupied hour. Later sales or cancellations can free slots.",
    "single": "Rank by expected net GP. No new bids will replace completed orders.",
    "fixed": "Choose the item, stack and asking price together. No later price changes.",
    "overnight": "Rank by expected GP with 5% bids at 20:00 UTC and a return at 04:00 UTC.",
}


def evening(market, at, budget):
    """The overnight study covers empty, eight-slot members' boards at a specific clock."""
    if (
        at % DAY != START
        or budget.capital not in CAPITALS
        or budget != advise.Budget(budget.capital, budget.capital)
    ):
        raise ValueError("Overnight requires a fresh 14M, 100M or 250M board at 20:00 UTC")
    raw = overnight.DEFAULT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != OVERNIGHT_SHA:
        raise ValueError("Unexpected overnight weights")
    estimator = json.loads(raw)
    if at < estimator["fit"]["cutoff"]:
        raise ValueError("Choose an evening after training")
    result = overnight.boards(market, at, budget.capital, estimator)
    picks = result["picks"][POLICIES["overnight"]]
    return dict(
        at=datetime.fromtimestamp(at, UTC).isoformat(),
        training_cutoff=estimator["fit"]["cutoff"],
        market_receipt=result["audit"]["latest"],
        catalogue_receipt=result["audit"]["catalogue"],
        capital=budget.capital,
        cash=budget.cash,
        free_slots=budget.free,
        committed=sum(r["qty"] * r["bid"] for r in picks),
        picks=picks,
    )


def normalize(style, row):
    """Keep actual terms distinct from estimates for an isolated offer."""
    pick = dict(row)
    item, qty, bid, ask = (row[k] for k in ("item_id", "qty", "bid", "ask"))
    if any(type(n) is not int or n <= 0 for n in (item, qty, bid, ask)):
        raise ValueError("A paper offer needs whole units and whole GP")
    margin = unit_profit(bid, ask, item in EXEMPT)
    if margin <= 0 or margin != row["unit_profit"] or row.get("cost", qty * bid) != qty * bid:
        raise ValueError("Invalid cost or net spread")
    if style == "fixed":
        choice = "original" if ask == row["original_ask"] else "lower"
        if ask != row[choice + "_ask"]:
            raise ValueError("Unrecognized passive sale price")
        pick["expected_marked_gp"] = row[choice + "_expected_gp"]
        pick["expected_occupied_minutes"] = row[choice + "_minutes"]
    elif style == "overnight":
        if row["depth"] != 5:
            raise ValueError("Expected the five percent overnight strategy")
        pick["expected_marked_gp"] = round(row["expected_gp"])
    if style != "overnight" and qty > row["remaining_limit"]:
        raise ValueError("Quantity exceeds four-hour allowance")
    pick.update(
        cost=bid * qty,
        break_even_ask=break_even_ask(bid, item in EXEMPT),
        full_sale_gp=margin * qty,
    )
    return pick


def plan(market, at, budget, style):
    """Route by the player's stated schedule without comparing incompatible forecasts."""
    if style == "active":
        fitted, _ = registry.load(POLICIES[style])
        board = merchant.plan(market, at, fitted, budget)
    elif style == "single":
        fitted = slot_time.model.load(
            advise.ASSETS / "slot-time-20261202.json",
            registry.ROOT / "resale.json",
            expected=slot_time.model.PIN,
        )
        board = slot_time.plan(market, at, fitted, budget, 5, POLICIES[style])
    elif style == "fixed":
        board = passive.plan(market, at, budget)
    elif style == "overnight":
        board = evening(market, at, budget)
    else:
        raise ValueError("Choose active, single, fixed or overnight")
    picks = [normalize(style, row) for row in board["picks"]]
    families = {selection.family(o["item_id"]) for o in picks}
    if (
        len(picks) != len(families)
        or len(picks) > budget.free
        or families & budget.blocked
        or any(o["item_id"] in budget.ignored for o in picks)
        or sum(o["cost"] for o in picks) != board["committed"]
        or not 0 <= board["committed"] <= budget.cash
        or board["training_cutoff"] > at
        or max(board["market_receipt"], board["catalogue_receipt"]) > at
    ):
        raise ValueError("Check timestamps, available cash, slots and shared allowances")
    return {
        **board,
        "paper_only": True,
        "style": style,
        "policy": POLICIES[style],
        "objective": EXPLANATIONS[style],
        "uncommitted": budget.cash - board["committed"],
        "picks": picks,
    }


def display(board):
    print(f"Paper only  |  {board['at']}  |  {board['style']}  |  {board['policy']}")
    print(board["objective"])
    print(
        f"{board['committed']:,} GP reserved   {board['uncommitted']:,} GP free   "
        f"{len(board['picks'])} of {board['free_slots']} available slots used"
    )
    if not board["picks"]:
        print("No eligible positions.")
    for p in board["picks"]:
        print(
            f"{p['name']} ({p['item_id']})   {p['qty']:,} units   bid {p['bid']:,}   "
            f"ask {p['ask']:,}   break even {p['break_even_ask']:,}"
        )
        print(
            f"  Cost {p['cost']:,} GP   all units sold as quoted {p['full_sale_gp']:+,} GP"
            f"   model estimate {p['expected_marked_gp']:+,} GP"
        )
        if board["style"] == "overnight":
            print(
                f"  Expected share bought {p['purchase']:.0%}   "
                f"share of purchases left at the end {p['held']:.0%}"
            )
        else:
            details = [f"Estimated time in slot {p['expected_occupied_minutes']:.1f} min"]
            pending = p.get("p_left", p.get("p_stock_left_2h"))
            if pending is not None:
                details.append(f"chance of stock left after two hours {pending:.1%}")
            if board["style"] == "fixed" and p["ask"] != p["original_ask"]:
                details.append(f"original ask {p['original_ask']:,} GP")
            print("  " + "   ".join(details))
    if board["style"] in ("active", "single"):
        print("The forecast assumes later management of offers. Only initial terms are shown.")
    elif board["style"] == "overnight":
        print("Assumes an empty account and two allowance windows. Sales start at 04:05 UTC.")
    else:
        print("The fixed-price study gives unfilled purchases a twenty-minute timeout.")
    print(
        "Check current prices, holdings and limits. Queue positions and actual fills are unknown."
    )


def decision(args, now):
    if args.style == "overnight":
        if args.evening is None or args.at is not None or args.account_db:
            raise ValueError("Use --evening YYYY-MM-DD with a market backup for overnight")
        at = args.evening + START
    else:
        if args.evening is not None:
            raise ValueError("Use --evening only with the overnight style")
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
            raise ValueError("Pair an account backup with a market database")
        budget = budget.restrict(args.market, args.account_db, at)
    market_type = (
        overnight.Evening if args.style == "overnight" and args.market.is_file() else Market
    )
    market = market_type(args.market, as_of=at if args.market.is_file() else None)
    return plan(market, at, budget, args.style)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path, help="read-only market backup or dated archive")
    parser.add_argument(
        "--style",
        choices=POLICIES,
        required=True,
        help="active refills, single board, fixed prices, or overnight purchase",
    )
    parser.add_argument("--capital", type=parse_gp, required=True)
    parser.add_argument("--cash", type=lambda s: 0 if s == "0" else parse_gp(s))
    parser.add_argument("--slots", type=int)
    parser.add_argument("--free", type=int)
    parser.add_argument("--f2p", action="store_true")
    parser.add_argument("--at", help="time with UTC offset or latest")
    parser.add_argument("--evening", type=midnight, help="overnight date in UTC")
    parser.add_argument("--account-db", type=Path)
    parser.add_argument("--used", type=purchase, action="append", default=[], metavar="ITEM=QTY")
    parser.add_argument("--exclude", type=int, action="append", default=[], metavar="ITEM")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        board = decision(args, int(time.time()))
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(board, indent=2, allow_nan=False))
    else:
        if args.at or args.evening is not None:
            print("Historical snapshot. Prices and limits may have changed.")
        display(board)


if __name__ == "__main__":
    main()
