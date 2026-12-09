"""Audit training-label provenance and public-crossing agreement on approved owner copies."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from ge_advisor import quality
from ge_advisor.config import Config
from ml.policy_fill.labels import offers
from ml.snapshots import open_snapshot

CUTOFF = int(datetime(2026, 11, 11, tzinfo=UTC).timestamp())
DEV_START = int(datetime(2026, 11, 18, tzinfo=UTC).timestamp())
CAPTURE = int(datetime(2026, 11, 19, 21, 14, 47, tzinfo=UTC).timestamp())
FIVE = 300
SOURCE_HASHES = {
    "combined": "19bb9f53631eaeb049ef7f55244e594901a10878cfd0f27420a90d8e6ba2c6f5",
    "market": "a26c9f8bd24032099b2273aef8fed982a0787aa1dc48518766de95387e98ee5d",
    "owner": "5bd70ad1fce6d84b9b3f1d3e870bfad57acda19867bf67e0194cbff602790c6e",
}


def legacy_counts(conn):
    report = {}
    for side in ("buy", "sell"):
        row = conn.execute(
            """SELECT count(*) AS imported_orders,
                    sum((SELECT count(*) FROM fills f WHERE f.offer_id=o.id)=1)
                        AS exactly_one_fill_record,
                    sum(EXISTS(SELECT 1 FROM import_events e WHERE e.offer_id=o.id
                        AND e.observed_at IS NOT NULL)) AS source_observation_time_known,
                    sum(EXISTS(SELECT 1 FROM import_events e WHERE e.offer_id=o.id
                        AND e.placement_ms IS NOT NULL)) AS source_placement_ms_known,
                    sum(EXISTS(SELECT 1 FROM fills f WHERE f.offer_id=o.id
                        AND f.filled_at>=?)) AS fill_record_at_or_after_cutoff
               FROM offers o WHERE o.source='import' AND o.side=? AND o.placed_at<?""",
            (CUTOFF, side, CUTOFF - FIVE),
        ).fetchone()
        report[side] = dict(row)
    return report


def eligible_markers(conn):
    cfg = Config()
    records = conn.execute(
        """SELECT ts,n_items,revised FROM fetch_log WHERE endpoint='5m'
           AND ts>=? AND ts+300<=fetched_at AND fetched_at<=?
           AND http_status=200 AND n_items>0 ORDER BY ts""",
        (DEV_START - 2 * quality.TRAILING_N * FIVE, CAPTURE),
    ).fetchall()
    suspect = quality.flag_suspects(((r[0], r[1]) for r in records), cfg.suspect_share)
    return {ts for ts, _, revised in records if not revised and ts not in suspect}


def public_hit(conn, supported, placed_ms, item_id, bid):
    """Any average crossing in both touching buckets. None if either receipt is missing."""
    start = placed_ms // (FIVE * 1000) * FIVE
    end = start + FIVE
    if start not in supported or end not in supported:
        return None
    return bool(
        conn.execute(
            """SELECT 1 FROM bucket_5m WHERE ts IN (?,?) AND item_id=?
               AND low_vol>0 AND avg_low>0 AND avg_low<=? LIMIT 1""",
            (start, end, item_id, bid),
        ).fetchone()
    )


def evidence(combined, market, owner):
    for key, path in (("combined", combined), ("market", market), ("owner", owner)):
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != SOURCE_HASHES[key]:
                raise ValueError(f"Expected the authorized {key} data digest")
    with open_snapshot(combined) as conn:
        legacy = legacy_counts(conn)
    with open_snapshot(market, owner) as conn:
        raw = dict(
            conn.execute(
                """SELECT count(*) AS event_count, min(t_ms) AS first_event_ms,
                    min(received_at) AS first_server_receipt,
                    sum(t_ms<?) AS pre_cutoff_events FROM ge_bridge_events""",
                (CUTOFF * 1000,),
            ).fetchone()
        )
        raw["pre_cutoff_explicit_bids"] = conn.execute(
            """SELECT count(*) FROM event_offers o JOIN ge_bridge_events e
               ON e.event_id=o.offer_id WHERE o.side='buy' AND e.type='placed'
               AND o.placed_ts IS NOT NULL AND o.opening=0 AND e.t_ms<?""",
            (CUTOFF * 1000,),
        ).fetchone()[0]
        raw["pre_cutoff_opened_lifecycles"] = conn.execute(
            "SELECT count(*) FROM offer_lifecycles WHERE opened_min_ts<?", (CUTOFF,)
        ).fetchone()[0]
        cursor = conn.execute(
            "SELECT covered_to,skipped_lines FROM ge_bridge_event_cursor WHERE id=1"
        ).fetchone()
        if not cursor or cursor["skipped_lines"] or not DEV_START < cursor["covered_to"] <= CAPTURE:
            raise ValueError("Expected the verified November 19 owner cursor")
        placements = {
            r["event_id"]: r
            for r in conn.execute(
                """SELECT event_id,t_ms,json_extract(body,'$.offline') AS offline,
                   json_extract(body,'$.unobserved') AS unobserved FROM ge_bridge_events
                   WHERE type='placed' AND t_ms>=? AND t_ms<=?""",
                (DEV_START * 1000, cursor["covered_to"] * 1000),
            )
        }
        markers = eligible_markers(conn)
        days = defaultdict(Counter)
        for order in offers(conn, FIVE, side="buy"):
            p = placements.get(order["offer_id"])
            if p is None:
                continue
            day = datetime.fromtimestamp(p["t_ms"] // 1000, UTC).date().isoformat()
            group = days[day]
            group["placed"] += 1
            if p["offline"] or p["unobserved"]:
                group["placement_time_unknown"] += 1
                continue
            if p["t_ms"] + FIVE * 1000 > cursor["covered_to"] * 1000:
                group["immature"] += 1
                continue
            label = order["label"]
            if label is None:
                group["owner_outcome_unknown"] += 1
                continue
            group["resolved_owner"] += 1
            hit = public_hit(conn, markers, p["t_ms"], order["item_id"], order["price"])
            if hit is None:
                group["tape_unsupported"] += 1
                continue
            group[f"public_{int(hit)}_owner_{label}"] += 1
    return {
        "source_sha256": SOURCE_HASHES,
        "training_cutoff": CUTOFF,
        "training_placement_embargo_seconds": FIVE,
        "training_owner_coverage": raw,
        "legacy_imports": legacy,
        "development_cursor": cursor["covered_to"],
        "development_days": days,
        "models_fit": 0,
        "gp_increment": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("combined", "market", "owner"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(evidence(args.combined, args.market, args.owner), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
