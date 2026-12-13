"""Reconcile sales and markdowns on the managed three-hour paper accounts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from ml.merchant import compare, forward, replay
from ml.merchant_offer_review import line
from ml.roundtrip import grade
from ml.roundtrip.market import HOUR, STEP, Market, digest
from ml.roundtrip.quotes import FIELDS, Screen
from ml.roundtrip.wallet import mark_price
from ml.selloff_trial import seal


def check_orders(rows, result):
    """Recompute the cost of unsold units and the gain on units that actually sold."""
    amounts = Counter()
    for row in rows:
        held = row["bought"] - row["sold"]
        realized = row["proceeds"] + row["held_cost"] - row["spent"]
        value = min(row["held_cost"], row["mark"] * held)
        if not (
            0 <= row["sold"] <= row["bought"] <= row["qty"]
            and 0 <= row["held_cost"] <= row["spent"]
            and (held > 0) == (row["held_cost"] > 0)
            and value == row["marked"] >= 0
            and realized == row["realized"]
            and realized + value - row["held_cost"] == row["gp"]
        ):
            raise ValueError("Inconsistent sale or inventory mark")
        amounts.update(
            bids=1,
            filled_bids=int(row["bought"] > 0),
            bought_gp=row["spent"],
            basis=row["held_cost"],
            marked=value,
            realized=realized,
            gp=row["gp"],
        )
    for field in ("bids", "filled_bids", "bought_gp", "basis", "marked", "realized", "gp"):
        if amounts[field] != result[field]:
            raise ValueError(f"Order totals differ from the managed account for {field}")


def item_changes(first, second):
    """Subtract the observed second portfolio, with zero for items on just one side."""
    changes = {}
    for side, orders in ((1, first), (-1, second)):
        for row in orders:
            change = changes.setdefault(row["item_id"], Counter())
            for key in ("gp", "realized", "held_cost", "marked"):
                change[key] += side * row[key]
    return changes


def account_orders(book, names, market, end):
    rows = []
    for pos in [*book.account.closed, *book.account.open.values()]:
        mark = mark_price(market, end + 30, pos.item_id)
        value = min(pos.held_cost, pos.held * mark)
        terms = dict(
            start=pos.ts,
            item_id=pos.item_id,
            name=names[pos.item_id],
            bid=pos.bid,
            ask=pos.ask,
            qty=pos.qty,
            mark=mark,
            last_bid=pos.buy_price,
            changes=len(pos.relists),
            raised=pos.raised_bought,
        )
        rows.append(line(terms, pos, pos.proceeds + value - pos.spent))
    return rows


def reconstruct(market, models, reference):
    """Rebuild only managed accounts and compare every field with the original replay."""
    start, end = reference["start"], reference["end"]
    if (
        start % HOUR
        or start
        < max(models[0]["fit"]["cutoff"], models[1]["cutoff"], market.meta["reconstruct_before"])
        or end != start + grade.SESSION
        or end > market.stop
        or not (market.five.seen >= end).any()
    ):
        raise ValueError("A full later session is required")
    policies = compare.policies(models[2])
    expected = reference["results"]["g0b"]
    if set(expected) != set(policies):
        raise ValueError("Incomplete managed results")
    screen = Screen(market)
    quotes = (r for u in range(start + 30, start + HOUR, STEP) for r in screen.rows(u))
    frame = pd.DataFrame.from_records(quotes, columns=FIELDS)
    capital, slots = forward.CAPITAL, forward.SLOTS
    table = compare.day_scores(market, models, frame, [capital], slots)[capital]
    menus, offered = replay.group(frame, table, policies)
    if len(frame) != reference["eligible_quotes"] or len(menus) != reference["nonempty_menus"]:
        raise ValueError("Different entry opportunities")
    books = replay.accounts(market, end, capital, slots, ["g0b"], policies)
    grade._run(books, market, menus, offered, start, end, end, {})
    names = {i: name for i, name, *_ in market.catalogue(start + 30)[1]}
    arms = {}
    for (_, policy), book in books.items():
        if grade.single_session(book, market, start, end) != expected[policy]:
            raise ValueError(f"Different outcome for {policy}")
        rows = account_orders(book, names, market, end)
        check_orders(rows, expected[policy])
        arms[policy] = rows
    return dict(start=start, end=end, arms=arms)


def review(tape, report, expected_hash):
    if digest(report) != expected_hash:
        raise ValueError("Report digest does not match")
    ref = json.loads(report.read_bytes())
    models, hashes = forward.bundled()
    if (
        ref["market"] != digest(tape / "manifest.json")
        or ref["models"] != hashes
        or ref["capital"] != forward.CAPITAL
        or ref["slots"] != forward.SLOTS
    ):
        raise ValueError("Different archive, models or wallet")
    starts = [s["start"] for s in ref["sessions"]]
    if not starts or starts != list(range(starts[0], starts[-1] + grade.SESSION, grade.SESSION)):
        raise ValueError("Missing or repeated starts")
    market = Market(tape)
    sessions = [reconstruct(market, models, s) for s in ref["sessions"]]
    return dict(source=expected_hash, sessions=sessions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tape", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".json":
        parser.error("Provide an unused JSON path")
    data = review(args.tape, args.report, args.sha256)
    seal(args.out, data)
    print(digest(args.out))


if __name__ == "__main__":
    main()
