"""Plan passive bids and compare two intended exit prices on a read-only checkpoint."""

import argparse
import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ge_advisor.engine.tax import unit_profit
from ge_advisor.settings import parse_gp
from ml.ask_choice import registry, response
from ml.roundtrip import advise, selection
from ml.roundtrip.__main__ import instant, purchase
from ml.roundtrip.market import HOUR, STEP, Market, last_observation
from ml.roundtrip.quotes import FIELDS, STALE, Screen
from ml.roundtrip.wallet import EXEMPT


def plan(market, at, budget):
    """Report each selected price alongside the counterproposal for the identical bid."""
    model = registry.load()
    if at < max(model["fit"]["cutoff"], market.meta["reconstruct_before"]):
        raise ValueError("Decision precedes fitting or receipt recording")
    seen = market.five.known(at, 6 * HOUR)
    if not len(seen) or at - market.five.start - int(seen[-1]) * STEP > STALE:
        raise ValueError("Stale market checkpoint")
    stamp, entries = market.catalogue(at)
    allowed = {i: name for i, name, member, _ in entries if budget.members or not member}
    result = dict(
        at=datetime.fromtimestamp(at, UTC).isoformat(),
        training_cutoff=model["fit"]["cutoff"],
        market_receipt=int(market.five.seen[seen[-1]]),
        catalogue_receipt=stamp,
        capital=budget.capital,
        cash=budget.cash,
        free_slots=budget.free,
        committed=0,
        picks=[],
    )
    if not budget.cash or not budget.free:
        return result
    frame = pd.DataFrame.from_records(Screen(market).rows(at), columns=FIELDS)
    frame = frame.loc[frame.item_id.isin(allowed.keys() - budget.ignored)]
    if frame.empty:
        return result
    baseline, _ = advise.load(passive=True)
    table = response.extend(
        model, market, selection.options(market, frame, baseline, budget.capital, budget.slots)
    )
    choices = selection.choices(
        table, budget.cash, budget.free, budget.blocked, budget.used, "joint"
    )
    if not choices:
        return result
    rows = table.iloc[[j for j, _ in choices]].itertuples(index=False)
    for r, (_, remaining) in zip(rows, choices, strict=True):
        item = r.item_id
        margin = unit_profit(r.bid, r.chosen_ask, item in EXEMPT)
        if margin <= 0 or 2 * margin < r.unit_profit:
            raise ValueError("Selected price violates the after-tax margin floor")
        result["committed"] += r.cost
        result["picks"].append(
            dict(
                name=allowed[item],
                item_id=item,
                bid=r.bid,
                qty=r.qty,
                remaining_limit=remaining,
                cost=r.cost,
                ask=r.chosen_ask,
                unit_profit=margin,
                original_ask=r.ask,
                lower_ask=r.lower,
                original_expected_gp=round(r.gp),
                lower_expected_gp=round(r.lower_gp),
                original_minutes=round(60 * r.hours, 1),
                lower_minutes=round(60 * r.lower_hours, 1),
                original_gp_per_occupied_hour=round(r.rate),
                lower_gp_per_occupied_hour=round(r.lower_rate),
            )
        )
    return result


def display(plan):
    print(f"Paper only | {plan['at']} | {plan['committed']:,} of {plan['cash']:,} GP reserved")
    if not plan["picks"]:
        print("No eligible positions.")
    for p in plan["picks"]:
        print(
            f"{p['name']} ({p['item_id']})   {p['qty']:,} units   "
            f"bid {p['bid']:,}   ask {p['ask']:,}   net {p['unit_profit']:+,} GP/unit"
        )
        for key in ("original", "lower"):
            if key == "lower" and p["lower_ask"] == p["original_ask"]:
                continue
            print(
                f"  Ask {p[key + '_ask']:,}   expected {p[key + '_expected_gp']:+,} GP   "
                f"{p[key + '_minutes']:.1f} minutes   "
                f"{p[key + '_gp_per_occupied_hour']:+,} GP per occupied hour"
            )
    print("Fixed orders. Check current prices, outstanding stock and four-hour limits.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--at", help="dated time with zone or latest")
    parser.add_argument("--capital", type=parse_gp, required=True)
    parser.add_argument("--cash", type=lambda s: 0 if s == "0" else parse_gp(s))
    parser.add_argument("--slots", type=int)
    parser.add_argument("--free", type=int)
    parser.add_argument("--f2p", action="store_true")
    parser.add_argument("--exclude", type=int, action="append", default=[])
    parser.add_argument("--used", type=purchase, action="append", default=[], metavar="ITEM=QTY")
    parser.add_argument("--account-db", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        now = int(time.time())
        if args.at == "latest":
            at = last_observation(args.market)
        else:
            at = instant(args.at) if args.at else now
        if at > now or any(i <= 0 for i in args.exclude):
            raise ValueError("Use a past decision time and positive exclusions")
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
                raise ValueError("Use paired checkpoints for account restrictions")
            budget = budget.restrict(args.market, args.account_db, at)
        result = plan(Market(args.market, as_of=at if args.market.is_file() else None), at, budget)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)


if __name__ == "__main__":
    main()
