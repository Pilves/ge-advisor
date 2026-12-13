"""Reproduce the allocation comparison on the original market-only Check-ins snapshot."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from ge_advisor import checkin_market
from ge_advisor.config import Config
from ge_advisor.engine import visit_rank
from ml.checkin_allocation import funding
from ml.checkin_exit.funding import Bids
from ml.checkin_receipts import CAPITAL, HOUR, check, digest, read

FIRST = "89fa0a4f621e9f266e7dd800cc01bc4d4a6aa43666abf5cba2ef55af32ec4859"


def build(database, issued, weights):
    check(digest(issued) == FIRST, "Wrong opening receipt")
    doc = read(issued)
    check(digest(database) == doc["market"]["sha256"], "Wrong opening chart")
    check(digest(weights) == doc["training"], "Different forecasts")
    cfg = Config(db_path=database)
    with closing(sqlite3.connect(database.as_uri() + "?immutable=1&mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        chart = checkin_market.load_chart(
            conn, doc["hours"]["at"], doc["market"]["at"], cfg, 9, 12, ("quartile",)
        )
    check(len(chart.menus) == doc["eligible"], "Changed selection")
    listings = {o.item_id: o for o in chart.menus}
    limits = {i: o.limit for i, o in listings.items()}
    caps = {i: n * 2 for i, n in limits.items()}
    results = {}
    for ranking in ("agreement", "rule", "learned"):
        rows = visit_rank.ranked(visit_rank.tickets(chart.menus, CAPITAL), ranking, read(weights))
        board = Bids(listings, limits, caps, 9 * HOUR, {CAPITAL: rows})
        for policy in funding.POLICIES:
            orders, details = funding.fund(board, CAPITAL, CAPITAL, 8, set(), policy)
            offers = [[o.item_id, o.bid, o.qty, o.ask] for o in orders]
            if policy == "greedy":
                expected = doc["boards"][ranking + ".spare"]
                check(
                    offers == [[o["item"], o["price"], o["qty"], o["ask"]] for o in expected],
                    "Different original plan",
                )
            results[ranking + "-" + policy] = dict(orders=offers, **details)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("database", "issued", "weights", "folder"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = build(args.database.resolve(), args.issued, args.weights)
    dest = args.folder / "first-comparable.json"
    if dest.exists():
        check(read(dest) == report, "Changed opening decisions")
    else:
        dest.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("Three ranking methods and three funding rules verified on the first market snapshot.")


if __name__ == "__main__":
    main()
