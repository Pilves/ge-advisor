"""Plan a funded set of paper flips from a checkpointed Wiki market backup."""

import argparse
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from ge_advisor.settings import parse_gp
from ml.roundtrip.advise import Budget, limits, load, plan
from ml.roundtrip.market import Market, last_observation
from ml.roundtrip.selection import family


def instant(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("Include Z or a UTC offset")
    return int(dt.timestamp())


def purchase(value):
    item, qty = value.split("=")
    return int(item), int(qty)


def display(result):
    profile = "passive" if result["execution"] == "cross" else "session"
    if result["owner_cutoff"] is not None:
        profile += " with owner fills"
    print(
        f"Paper plan at {result['at']}  |  {profile}  |  {result['free_slots']} free slots  |  "
        f"{result['committed']:,} of {result['cash']:,} GP reserved"
    )
    if not result["picks"]:
        print("No qualifying orders for this wallet at this time.")
        return
    print(
        f"Two-hour estimates include empty bids. The simulation cancels an empty bid after "
        f"{result['empty_bid_minutes']} minutes."
    )
    for i, r in enumerate(result["picks"], 1):
        print(
            f"{i}. {r['name']} ({r['item_id']})   {r['qty']:,} units   "
            f"bid {r['bid']:,}   ask {r['ask']:,}   reserve {r['cost']:,} GP"
        )
        print(
            f"   Break even at {r['break_even_ask']:,}   net {r['unit_profit']:+,} GP per unit   "
            f"{r['expected_sold_units']:,.1f} sold   {r['expected_held_units']:,.1f} left   "
            f"{r['expected_occupied_minutes']:.1f} min   "
            f"{r['expected_marked_gp']:+,} GP after tax   "
            f"{r['expected_gp_per_occupied_hour']:+,} GP/occupied hour"
        )
        print(
            f"   Any buy {r['p_any_purchase']:.0%}   "
            f"bought and cleared {r['p_bought_and_cleared_2h']:.0%}   "
            f"stock left {r['p_stock_left_2h']:.0%}   "
            f"expected markdown {r['expected_markdown_gp']:,} GP"
        )
        if r["above_slot_share"]:
            print(
                f"   Above one slot's share of {result['slot_share']:,} GP. "
                "Fewer large orders support this estimate."
            )
        if "p_market_purchase" in r:
            p = r["p_first_buy_10m_if_posted_now"]
            detail = f"{p:.0%}" if p is not None else "insufficient history"
            print(f"   Market buy estimate {r['p_market_purchase']:.0%}   owner estimate {detail}")
    print("Simulation estimates only. Confirm current prices, inventory and allowances in game.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "market", type=Path, help="read-only market backup or prepared market folder"
    )
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument(
        "--model", type=Path, help="custom round-trip model, no default owner cap"
    )
    strategy.add_argument(
        "--passive", action="store_true", help="fixed quotes, a twenty-minute bid and no owner cap"
    )
    arrival = parser.add_mutually_exclusive_group()
    arrival.add_argument(
        "--market-only", action="store_true", help="omit the owner's ten-minute arrival estimate"
    )
    arrival.add_argument(
        "--fill-model", type=Path, help="use a custom owner model for session bids"
    )
    parser.add_argument(
        "--account-db", type=Path, help="optional contemporaneous account checkpoint"
    )
    parser.add_argument(
        "--at",
        type=lambda value: value if value == "latest" else instant(value),
        help="dated time with offset or 'latest' for the last receipt. Defaults to now",
    )
    parser.add_argument("--capital", type=parse_gp, required=True, help="sizing budget, e.g. 100m")
    parser.add_argument(
        "--cash",
        type=lambda s: 0 if s == "0" else parse_gp(s),
        help="currently spendable, defaults to capital",
    )
    parser.add_argument("--slots", type=int, help="total slots in the strategy")
    parser.add_argument("--free", type=int, help="currently available slots")
    parser.add_argument(
        "--f2p", action="store_true", help="non-member items and at most three slots"
    )
    parser.add_argument("--exclude", action="append", type=int, default=[], metavar="ITEM")
    parser.add_argument(
        "--used",
        action="append",
        type=purchase,
        default=[],
        metavar="ITEM=QTY",
        help="recent purchases still counted against the four-hour limit",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    slots = args.slots if args.slots is not None else (3 if args.f2p else 8)
    try:
        now = int(time.time())
        ts = now if args.at is None else args.at
        if ts == "latest":
            ts = last_observation(args.market)
            if ts > now:
                raise ValueError("The checkpoint contains future receipts")
        if any(i <= 0 for i in args.exclude):
            raise ValueError("Use positive item IDs")
        budget = Budget(
            args.capital,
            args.cash if args.cash is not None else args.capital,
            slots,
            slots if args.free is None else args.free,
            not args.f2p,
            frozenset(family(i) for i in args.exclude),
            limits(args.used),
        )
        if args.model is not None:
            model, fills = json.loads(args.model.read_bytes()), None
        else:
            model, fills = load(
                passive=args.passive, market_only=args.market_only or bool(args.fill_model)
            )
        if args.fill_model is not None:
            if args.passive:
                raise ValueError("Passive orders use a different first-fill horizon")
            fills = json.loads(args.fill_model.read_bytes())
        if args.account_db:
            if not args.market.is_file():
                raise ValueError("An account backup requires its paired market database")
            budget = budget.restrict(args.market, args.account_db, ts)
        market = Market(args.market, as_of=ts if args.market.is_file() else None)
        report = plan(market, ts, model, budget, fills=fills)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        if args.at is not None:
            print("Historical checkpoint. Prices and remaining limits may have changed.")
        display(report)


if __name__ == "__main__":
    main()
