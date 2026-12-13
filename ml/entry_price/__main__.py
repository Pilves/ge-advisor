"""Plan whole-GP initial bids using an immutable market snapshot."""

import argparse
import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ge_advisor.engine.tax import break_even_ask, unit_profit
from ge_advisor.settings import parse_gp
from ml.entry_price import model
from ml.merchant import registry
from ml.roundtrip import advise, selection
from ml.roundtrip.__main__ import instant, purchase
from ml.roundtrip.market import HOUR, STEP, Market, last_observation
from ml.roundtrip.quotes import FIELDS, STALE, Screen
from ml.roundtrip.wallet import EXEMPT

DEFAULT = advise.ASSETS / "entry-price-20261202.json"


def plan(market, at, fits, budget, rule="joint"):
    estimator, reference = fits
    model.validate(estimator)
    if rule not in model.ARMS:
        raise ValueError("Unknown price selection rule")
    if at < max(market.meta["reconstruct_before"], estimator["fit"]["cutoff"]):
        raise ValueError("Choose a decision after training and after observed history begins")
    known = market.five.known(at, 6 * HOUR)
    if not len(known) or at - market.five.start - int(known[-1]) * STEP > STALE:
        raise ValueError("Stale market checkpoint")
    stamp, entries = market.catalogue(at)
    allowed = {i: name for i, name, members, _ in entries if budget.members or not members}
    report = {
        "at": datetime.fromtimestamp(at, UTC).isoformat(),
        "rule": rule,
        "training_cutoff": estimator["fit"]["cutoff"],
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
    frame = pd.DataFrame.from_records(Screen(market).rows(at), columns=FIELDS)
    frame = frame.loc[frame.item_id.isin(allowed.keys() - budget.ignored)]
    menu = model.options(market, frame, estimator, reference, budget.capital, budget.slots)
    chosen = selection.choices(menu, budget.cash, budget.free, budget.blocked, budget.used, rule)
    for j, remaining in chosen:
        item, bid, ask, qty, movement = (
            int(menu[k].iat[j]) for k in ("item_id", "bid", "ask", "qty", "change")
        )
        profit = unit_profit(bid, ask, item in EXEMPT)
        if profit <= 0 or profit != menu.unit_profit.iat[j] or qty > remaining:
            raise ValueError("Invalid terms or exposure after changing the bid")
        report["committed"] += bid * qty
        report["picks"].append(
            dict(
                item_id=item,
                name=allowed[item],
                qty=qty,
                remaining_limit=remaining,
                original_bid=bid - movement,
                change=movement,
                bid=bid,
                ask=ask,
                unit_profit=profit,
                break_even_ask=break_even_ask(bid, item in EXEMPT),
                cost=bid * qty,
                expected_marked_gp=round(float(menu.gp.iat[j])),
                expected_occupied_minutes=round(float(menu.hours.iat[j]) * 60, 1),
                p_left=round(float(menu.pending.iat[j]), 5),
                ranking_score=round(float(menu[rule].iat[j])),
            )
        )
    return report


def display(out):
    print(f"Paper board at {out['at']}  |  {out['rule']}  |  {len(out['picks'])} initial bids")
    print(f"Reserved {out['committed']:,} of {out['cash']:,} GP")
    if out["rule"] == "price_only":
        print("Ranking ignores fill changes. Displayed forecasts include them.")
    if not out["picks"]:
        print("No eligible bids.")
    for p in out["picks"]:
        print(
            f"{p['name']} ({p['item_id']})   {p['qty']:,} units   bid {p['bid']:,} "
            f"({p['change']:+} GP)   ask {p['ask']:,}   break even {p['break_even_ask']:,}"
        )
        print(
            f"  Estimated net {p['expected_marked_gp']:+,} GP   "
            f"occupied {p['expected_occupied_minutes']:.1f} min   "
            f"stock left at two hours {p['p_left']:.1%}"
        )
    print("The replay allows later revisions. Real fills at alternative prices are unknown.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path, help="read-only market backup or dated archive")
    parser.add_argument("--rule", choices=model.ARMS, default="joint")
    parser.add_argument("--capital", type=parse_gp, required=True)
    parser.add_argument("--cash", type=lambda s: 0 if s == "0" else parse_gp(s))
    parser.add_argument("--slots", type=int)
    parser.add_argument("--free", type=int)
    parser.add_argument("--f2p", action="store_true")
    parser.add_argument("--at", help="time with UTC offset or latest")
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
                raise ValueError("Use a paired market database with an account checkpoint")
            budget = budget.restrict(args.market, args.account_db, at)
        fits = model.load(DEFAULT, registry.ROOT / "resale.json", expected=model.PIN)
        market = Market(args.market, as_of=at if args.market.is_file() else None)
        out = plan(market, at, fits, budget, args.rule)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(out, indent=2, allow_nan=False))
    else:
        if args.at:
            print("Historical prices and limits may have changed.")
        display(out)


if __name__ == "__main__":
    main()
