"""Build the November 11 ranker from independently verified, event-dated public history."""

import csv
import json
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path

from ge_advisor import db, quality, settings, storage_split
from ge_advisor.config import Config
from ml import native_candidates as native
from ml import native_pick_replay as replay
from ml import ranker_refit_build as build
from ml import wiki_5m_audit as archive
from ml.ranker_refit import DAYS
from ml.replay_session_engine import run as replay_engine
from ml.snapshots import _uri, open_snapshot

DAY = DAYS["validation"]
CUT = DAY - 7200
FIRST_ISSUE = DAY - 7 * 86400
FIVE_START = FIRST_ISSUE - 3 * 86400
FIRST_HOUR = max(
    Config().model_epoch,
    FIRST_ISSUE - int(max(30, settings.load_params("session").baseline_days)) * 86400,
)
LAST_ISSUE = DAY - 5 * 3600


def verify_dependency(cert, directory):
    if (
        not cert["status"].startswith("verified")
        or not cert["physical_item_rows_verified"]
        or cert["violation_count"]
        or cert["archive"] != str(directory.resolve())
        or cert["official_endpoint"] != archive.SOURCE
        or cert["first"] != archive.FIRST
        or cert["end_exclusive"] != archive.END
        or cert["terminal_starts"] != archive.TOTAL
        or cert["pending"]
    ):
        raise build.EvidenceError(
            "Five-minute archive lacks final independent receipt and row verification"
        )
    invalid = [
        g
        for g in cert["gaps_closed_open"]
        if g["first"] < archive.END and g["end_exclusive"] > FIVE_START and g["kind"] != "empty"
    ]
    if invalid:
        raise build.EvidenceError(
            f"Required five-minute source has unavailable or malformed starts: {invalid}"
        )


def create_market(path):
    con = sqlite3.connect(path, uri=True)
    with con:
        con.execute("BEGIN")
        storage_split._numbered(con, "market")
        con.execute(f"PRAGMA application_id={db.MARKET_ID}")
    con.execute("PRAGMA temp_store=MEMORY")
    return con


def copy_period(con, period, begin, stop, lag):
    """Require every expected interval to have a verified terminal receipt, including empty 200s."""
    step = {"5m": 300, "1h": 3600}[period]
    expected = list(range(begin, stop, step))
    records = con.execute(
        "SELECT ts,fetched_at,http_status,n_items,revised FROM src.fetch_log "
        "WHERE endpoint=? AND ts>=? AND ts<? ORDER BY ts",
        (period, begin, stop),
    ).fetchall()
    if (
        not expected
        or [r[0] for r in records] != expected
        or any(
            status != 200 or n < 0 or revision != 0 or received <= 0
            for _, received, status, n, revision in records
        )
        or records[-1][0] + lag >= CUT
    ):
        raise build.EvidenceError(f"Invalid or incomplete {period} receipts at {begin} to {stop}")
    table = "bucket_" + period
    with con:
        con.execute(
            "INSERT INTO fetch_log SELECT endpoint,ts,ts+?,http_status,n_items,revised "
            "FROM src.fetch_log WHERE endpoint=? AND ts>=? AND ts<?",
            (lag, period, begin, stop),
        )
        con.execute(
            f"INSERT INTO {table} SELECT * FROM src.{table} WHERE ts>=? AND ts<?", (begin, stop)
        )
    physical = dict(
        con.execute(
            f"SELECT ts,count(*) FROM {table} WHERE ts>=? AND ts<? GROUP BY ts", (begin, stop)
        )
    )
    if physical != {t: n for t, _, _, n, _ in records if n}:
        raise build.EvidenceError(f"Physical {period} rows differ from receipt counts")
    return {
        "expected_starts": len(expected),
        "first_bar": records[0][0],
        "last_bar": records[-1][0],
        "empty": sum(r[3] == 0 for r in records),
        "item_observations": sum(physical.values()),
        "first_actual_acquisition_utc": build.utc(min(r[1] for r in records)),
        "last_actual_acquisition_utc": build.utc(max(r[1] for r in records)),
    }


def materialize(root, directory, work):
    old = root / build.MARKET
    mapping = root / build.CATALOGUE
    build.checked_file(old, build.warm.MARKET_SHA)
    build.checked_file(mapping, build.warm.MAP_SHA)
    market = work / "training-market.db"
    catalogue = work / "static-mapping.db"
    references = {}
    with closing(create_market(market)) as con:
        con.execute(
            "ATTACH DATABASE ? AS src",
            ((directory / "market.db").resolve(strict=True).as_uri() + "?mode=ro",),
        )
        references["backfill_5m"] = copy_period(con, "5m", FIVE_START, archive.END, 315)
        con.execute("DETACH DATABASE src")
        con.execute("ATTACH DATABASE ? AS src", (_uri(old),))
        references["frozen_5m"] = copy_period(con, "5m", archive.END, CUT - 315, 315)
        references["frozen_1h"] = copy_period(con, "1h", FIRST_HOUR, CUT - 4200, 4200)
        con.execute("DETACH DATABASE src")
    with closing(create_market(catalogue)) as con:
        con.execute("ATTACH DATABASE ? AS meta", (_uri(mapping),))
        con.execute("ATTACH DATABASE ? AS events", (_uri(market),))
        if con.execute(
            "SELECT count(*), min(updated_at),max(updated_at) FROM meta.items"
        ).fetchone() != (4681, build.MAPPING_RECEIVED, build.MAPPING_RECEIVED):
            raise build.EvidenceError(
                "First-known catalogue differs from the November 17 static receipt"
            )
        with con:
            con.execute(
                """INSERT INTO items
                (item_id,name,members,buy_limit,lowalch,highalch,value,updated_at,icon)
                SELECT item_id,name,members,buy_limit,lowalch,highalch,value,?,icon
                FROM meta.items m
                WHERE EXISTS(SELECT 1 FROM events.bucket_1h h WHERE h.item_id=m.item_id
                             AND (h.high_vol>0 OR h.low_vol>0))
                OR EXISTS(SELECT 1 FROM events.bucket_5m b WHERE b.item_id=m.item_id
                             AND (b.high_vol>0 OR b.low_vol>0))""",
                (Config().model_epoch,),
            )
        references["mapping_ids_seen_trading"] = con.execute(
            "SELECT count(*) FROM items"
        ).fetchone()[0]
    return market, catalogue, references


def eligible_clocks(market):
    with open_snapshot(market, market_only=True) as con:
        starts = dict(
            con.execute(
                "SELECT ts,n_items FROM fetch_log WHERE endpoint='5m' AND http_status=200 "
                "AND n_items>0 ORDER BY ts"
            )
        )
    clocks = []
    nonsuspect = starts.keys() - set(
        quality.flag_suspects(sorted(starts.items()), Config().suspect_share)
    )
    for issue in range(FIRST_ISSUE, LAST_ISSUE + 1, 3600):
        queue = range(issue - 3900, issue - 300, 300)
        labels = range(issue, issue + 7200, 300)
        if all(t in nonsuspect and t + 315 < issue for t in queue) and all(
            t in nonsuspect and t + 315 < CUT for t in labels
        ):
            clocks.append(issue)
    return clocks


class ValidationTape:
    """Use the original execution rules while keeping only one issue's bars in memory."""

    def __init__(self, market, menus):
        self.market = market
        first = min(menus)
        self.first = {first: menus[first]}

    def known(self, cutoff):
        # All ExecutionTapes for this immutable file see the same full receipt history.
        return replay.ExecutionTape(self.market, self.first).known(cutoff)

    def outcomes(self, issue, menu, scenario, arrived, cutoff):
        tape = replay.ExecutionTape(self.market, {issue: menu})
        return tape.outcomes(issue, menu, scenario, arrived, cutoff)


def validation(root, directory, certificate):
    cert = json.loads(certificate.read_bytes())
    verify_dependency(cert, directory)
    area = root / "ranker-refit"
    with tempfile.TemporaryDirectory(prefix="validation-", dir=area / "tmp") as tmp:
        work = Path(tmp)
        market, catalogue, references = materialize(root, directory, work)
        clocks = eligible_clocks(market)
        menus = {}

        def collect(row, ranked, params, ctx):
            q = native.alternatives(row, ranked, params, ctx, None)
            if q:
                if (ctx.liquid, ctx.bankroll, ctx.slots) != (2_500_000, 2_500_000, 1):
                    raise build.EvidenceError("Historical native planner sizing context changed")
                menus[row["ts"]] = q

        planner = work / "planner"
        planner.mkdir()
        rows = replay_engine(
            clocks, market, [catalogue], planner, on_screen=collect, include_market_catalogue=False
        )
        if [r["ts"] for r in rows] != clocks or any(r.get("latest_rows") != 0 for r in rows):
            raise build.EvidenceError("Unregistered historical screen or time")
        provenance = {
            **references,
            "archive_receipt_sha256": build.digest(certificate),
            "archive_sha256_definition": (
                "The independent request/row audit and the exact synthetic source "
                "identify the input and its actual historical retrieval times."
            ),
            "market_sha256": build.warm.MARKET_SHA,
            "bounded_event_tape_sha256": build.digest(market),
            "static_catalogue_sha256": build.warm.MAP_SHA,
            "static_catalogue_actual_receipt_utc": build.utc(build.MAPPING_RECEIVED),
            "static_catalogue_effective_at_for_proxy": Config().model_epoch,
            "candidate_clocks_by_utc_date": dict(
                sorted(Counter(replay.utc_date(t) for t in clocks).items())
            ),
            "nonempty_menus_by_utc_date": dict(
                sorted(Counter(replay.utc_date(t) for t in menus).items())
            ),
            "first_possible_issue_utc": build.utc(FIRST_ISSUE),
            "last_possible_issue_utc": build.utc(LAST_ISSUE),
            "available_event_clocks": len(clocks),
            "considered_clocks": (LAST_ISSUE - FIRST_ISSUE) // 3600 + 1,
            "genuine_contemporaneous_menus": 0,
            "request_completed_before_validation_cutoff": False,
            "publication_lag_seconds": {"5m": 315, "1h": 4200},
            "timing_caveat": (
                "All historical publication times are modeled. Actual market receipts are dated "
                "Nov17 or later. The Nov17 mapping is carried backward. Buy-limit revisions or "
                "removed items cannot be recovered."
            ),
        }
        build.write_json(area / "validation-support.json", provenance)
        if (
            len(menus) < 12
            or sum(map(len, menus.values())) < 500
            or len(provenance["nonempty_menus_by_utc_date"]) < 4
        ):
            raise build.EvidenceError(
                "Reconstructed cohort misses the four-date / 12-menu / 500-ticket support floor"
            )
        csvfile = area / "validation-native-candidates.csv"
        with csvfile.open("w", newline="") as stream:
            output = csv.DictWriter(stream, fieldnames=native.COLUMNS)
            output.writeheader()
            for t in sorted(menus):
                output.writerows(menus[t])
        provenance["reconstructed_menus_sha256"] = build.digest(csvfile)
        tape = ValidationTape(market, menus)
        return build.publish(root, "validation", tape, menus, provenance)
