"""Count owner sell cancellations followed by a compatible relist and reuse of the freed slot."""

import argparse
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from ml.ranker_refit_build import write_json
from ml.selloff_trial import digest
from ml.snapshots import _uri

HALF_HOUR = 1800


def matched_relist_episodes(offers):
    """Match the next same-item episode only; overlapping offers obscure unit identity."""
    items = defaultdict(list)
    slot_buys = defaultdict(list)
    for o in offers:
        items[o["item_id"]].append(o)
        if o["side"] == "buy" and o["placed_observed"]:
            slot_buys[o["slot"]].append(o)
    pairs = []
    counts = Counter()
    for orders in items.values():
        orders.sort(key=lambda o: (o["first_ts"], o["offer_id"]))
        for i, old in enumerate(orders):
            if old["side"] != "sell" or old["ended"] != "cancelled":
                continue
            counts["cancelled_sell_orders"] += 1
            release = old["cleared_ts"]
            remainder = old["total"] - old["done"]
            if (
                not old["placed_observed"]
                or old["unobserved"]
                or old["ended_ts"] is None
                or release is None
                or release < old["ended_ts"]
                or remainder <= 0
            ):
                continue
            counts["observed_cancellations_with_remainder"] += 1
            if i + 1 >= len(orders):
                continue
            new = orders[i + 1]
            if new["side"] != "sell" or not new["placed_observed"] or new["total"] != remainder:
                continue
            when = new["placed_ts"]
            if when <= release or any(
                p["cleared_ts"] is None or p["cleared_ts"] >= release for p in orders[:i]
            ):
                continue
            # Same-second observations cannot establish which listing came first.
            if i + 2 < len(orders) and orders[i + 2]["first_ts"] <= when:
                continue
            buys = [
                b["offer_id"]
                for b in slot_buys[old["slot"]]
                if b["item_id"] != old["item_id"] and release < b["placed_ts"] < when
            ]
            pairs.append((old, new, buys))
    return pairs, counts


def compatible_pairs(offers):
    episodes, counts = matched_relist_episodes(offers)
    return [
        (new["placed_ts"] - old["cleared_ts"], buys, old["price"], new["price"])
        for old, new, buys in episodes
    ], counts


def observed_offers(conn):
    cursor = conn.cursor()
    cursor.row_factory = sqlite3.Row
    return list(
        cursor.execute("""
        SELECT o.*, (e.type='placed' AND o.opening=0 AND o.placed_ts IS NOT NULL
                   AND coalesce(json_extract(e.body, '$.unobserved'),0)=0
                   AND coalesce(json_extract(e.body, '$.offline'),0)=0) AS placed_observed
        FROM event_offers o JOIN ge_bridge_events e ON e.event_id=o.offer_id
    """)
    )


def summarize(offers, owner_bids):
    pairs, counts = compatible_pairs(offers)
    groups = {}
    for label, delays in (("under_30_minutes", False), ("at_least_30_minutes", True)):
        group = [p for p in pairs if (p[0] >= HALF_HOUR) == delays]
        replacements = {key for _, keys, _, _ in group for key in keys}
        mask = owner_bids.order_id.isin(replacements)
        supported = owner_bids.loc[mask & owner_bids.label72_valid, "label72_gp"]
        changes = [np.sign(new - old) for _, _, old, new in group]
        groups[label] = dict(
            pairs=len(group),
            median_unlisted_seconds=float(np.median([p[0] for p in group])) if group else None,
            same_ask=changes.count(0),
            lower_ask=changes.count(-1),
            higher_ask=changes.count(1),
            with_freed_slot_reused=sum(bool(p[1]) for p in group),
            distinct_replacement_bids=len(replacements),
            replacements_with_72h_evidence=len(supported),
            replacement_signed_gp_in_72h=int(supported.sum()),
        )
    return dict(
        cancelled_sell_orders=counts["cancelled_sell_orders"],
        observed_cancellations_with_remainder=counts["observed_cancellations_with_remainder"],
        compatible_pairs=len(pairs),
        groups=groups,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("account", "owner-bids", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() in {args.owner_bids.resolve(), args.account.resolve()}:
        parser.error("Choose an output path distinct from the account and labels")
    with closing(sqlite3.connect(_uri(args.account), uri=True)) as conn:
        offers = observed_offers(conn)
    labels = pd.read_parquet(args.owner_bids, columns=["order_id", "label72_valid", "label72_gp"])
    result = summarize(offers, labels)
    result["source_sha256"] = {
        "account": digest(args.account),
        "owner_bids": digest(args.owner_bids),
    }
    write_json(args.out, result)


if __name__ == "__main__":
    main()
