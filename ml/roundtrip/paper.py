"""Issue one set of bids before the market window. Later, mark only those bids."""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from ge_advisor.settings import parse_gp
from ml.roundtrip import advise, grade, managed, selection
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import STEP, Market, digest
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.quotes import FIELDS, Screen
from ml.selloff_trial import seal
from ml.snapshots import open_snapshot


def issue(source, at, capital, slots, dest):
    """Fixed weights and an empty paper account. A late or repeated issue must fail."""
    before = int(time.time())
    if at <= before or at % STEP:
        raise ValueError("Select a future five-minute boundary")
    with open_snapshot(source, market_only=True) as db:
        last = db.execute("SELECT max(fetched_at) FROM fetch_log").fetchone()[0]
        catalogue = db.execute("SELECT max(updated_at) FROM items").fetchone()[0]
    if not last or not catalogue or max(last, catalogue) > before:
        raise ValueError("Input receipts must precede the forecast")
    model, fills = advise.load()
    market = Market(source, as_of=at)
    plan = advise.plan(market, at, model, advise.Budget(capital, capital, slots), fills=fills)
    menu = pd.DataFrame.from_records(Screen(market).rows(at), columns=FIELDS)
    native = selection.baseline(menu, capital, slots, set(), {})
    record = {
        "at": at,
        "inputs_through": max(last, catalogue),
        "snapshot": digest(source),
        "models": advise.PINS,
        "plan": plan,
        "native": [
            {
                "item_id": o.item_id,
                "bid": o.bid,
                "ask": o.ask,
                "qty": o.qty,
                "remaining_limit": o.remaining,
            }
            for o in native
        ],
        "generated_at": int(time.time()),
    }
    seal(dest, record, deadline=at, clock=time.time)
    return digest(dest)


def settle(market, record):
    """Use the archived manager with no replacements, and mark at the two-hour close."""
    at, plan = record["at"], record["plan"]
    end = at + HORIZON
    if (
        at % STEP
        or not record["inputs_through"] <= record["generated_at"] < at
        or record["snapshot"] not in market.meta["sources"]
        or record["models"] != advise.PINS
        or instant(plan["at"]) != at
        or at < market.meta["reconstruct_before"]
        or market.stop < end
        or not (market.five.seen >= end).any()
    ):
        raise ValueError("Expected an earlier sealed forecast and matching complete follow-up")
    factory = managed.wrapper(market, end)
    results = {}
    for arm, picks in (("native", record["native"]), ("priority", plan["picks"])):
        account = factory(plan["capital"], plan["free_slots"], "g0b")
        orders = [
            selection.Offer(
                r["item_id"],
                selection.family(r["item_id"]),
                r["bid"],
                r["ask"],
                r["qty"],
                r["remaining_limit"],
            )
            for r in picks
        ]
        account.place(at, orders)
        for t in range(at + STEP, end + STEP, STEP):
            account.advance(market, t + 30)
            account.equity(market, t + 30)
        results[arm] = grade.single_session(account, market, at, end)
    g = market.five
    return {
        "start": at,
        "end": end,
        "intervals": HORIZON // STEP,
        "on_time_bars": sum(
            int(0 < g.seen[g.index(t)] < t + STEP + 30) for t in range(at, end, STEP)
        ),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    new = sub.add_parser("issue")
    new.add_argument("backup", type=Path)
    new.add_argument("--at", type=instant, required=True)
    new.add_argument("--capital", type=parse_gp, required=True)
    new.add_argument("--slots", type=int, default=8)
    check = sub.add_parser("settle")
    check.add_argument("archive", type=Path)
    check.add_argument("--receipt", type=Path, required=True)
    check.add_argument("--sha256", required=True, help="hash printed before the trading window")
    for p in (new, check):
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("Choose a fresh JSON destination")
    if args.command == "issue":
        print(issue(args.backup, args.at, args.capital, args.slots, args.out))
    else:
        if digest(args.receipt) != args.sha256:
            parser.error("The forecast does not match the pre-issue hash")
        result = settle(Market(args.archive), json.loads(args.receipt.read_bytes()))
        seal(
            args.out,
            {"receipt": args.sha256, "market": digest(args.archive / "manifest.json"), **result},
        )


if __name__ == "__main__":
    main()
