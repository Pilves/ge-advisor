"""Preserve R65 snapshots and grade the frozen December owner detector in a private directory."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ge_advisor import ge_events
from ge_advisor.event_ledger import VERSION
from ml import owner_entry_features as entry
from ml import owner_winner_evaluation as evaluation
from ml import owner_winner_labels as labels
from ml import owner_winner_model as model
from ml.ranker_refit_build import write_json
from ml.selloff_trial import digest
from ml.snapshots import _uri, open_snapshot

START, SPLIT, STOP, THROUGH = 1796774400, 1798502400, 1799193600, 1799712000
DAY = 86400
MODEL_SHA = "ca5aec0a31543738584a7ae2f76d60e50b6eaa2eace2dc12225612ce65360ed6"
ACCOUNT_SHA = "8a66041a0b512a3fbba74e2f28e465221b16f5d33454004b304140ae12b3c0c3"
ROOT = Path.home() / ".local/share/ge-advisor/ml/owner-winner-forward-20261209"
R65 = Path.home() / ".local/share/ge-advisor/dev/research/r65"
FINISHED = re.compile(r"(\S+) refresh rc=0 (\d{8}T\d{4}Z)")
SOURCE = Path(__file__).resolve().parents[1]


def utcstamp(stamp):
    return int(datetime.strptime(stamp, "%Y%m%dT%H%MZ").replace(tzinfo=UTC).timestamp())


def read(path):
    return json.loads(path.read_bytes())


def captures(r65, now):
    done = []
    for line in (r65 / "daily.log").read_text().splitlines():
        if m := FINISHED.fullmatch(line):
            finish = int(datetime.fromisoformat(m[1]).timestamp())
            if utcstamp(m[2]) <= finish <= now:
                done.append((utcstamp(m[2]), finish, m[2]))
    return sorted(set(done))


def matched_account(r65, start, end):
    options = [
        p
        for p in (r65 / "snap").glob("visitor0-*.db")
        if start // 60 <= utcstamp(p.stem.split("-")[1]) // 60 <= end // 60
    ]
    if len(options) != 1:
        raise ValueError("Completed R65 market has no unique canonical account counterpart")
    return options[0]


def prefix_hash(db, count):
    h = hashlib.sha256()
    for r in db.execute(
        "SELECT event_id,t_ms,type,body,received_at FROM ge_bridge_events "
        "WHERE event_id<=? ORDER BY event_id",
        (count,),
    ):
        h.update((json.dumps(tuple(r), separators=(",", ":")) + "\n").encode())
    return h.hexdigest()


def account_info(db):
    if prefix_hash(db, 100) != ACCOUNT_SHA:
        raise ValueError("Canonical account continuation fingerprint differs")
    labels.account_receipts(db)
    version, head = db.execute(
        "SELECT version,last_event_id FROM event_ledger_state WHERE id=1"
    ).fetchone()
    if version != VERSION:
        raise ValueError("Source ledger version differs from the frozen fold")
    last_event, last_receipt = db.execute(
        "SELECT max(t_ms)/1000,max(received_at) FROM ge_bridge_events"
    ).fetchone()
    covered, updated = db.execute(
        "SELECT covered_to,updated_at FROM ge_bridge_event_cursor WHERE id=1"
    ).fetchone()
    forget = db.execute(
        "SELECT value_json FROM settings WHERE key=?", (ge_events.FORGOTTEN_KEY,)
    ).fetchone()
    return dict(
        head=head,
        last_event=last_event,
        last_receipt=last_receipt,
        covered_to=covered,
        cursor_received=updated,
        forgotten_sha256=hashlib.sha256(
            json.dumps(json.loads(forget[0]) if forget else [], sort_keys=True).encode()
        ).hexdigest(),
    )


def preserve(r65, root, phase, now):
    directory = root / phase
    if directory.exists():
        return read(directory / "source.json")
    first = STOP if phase == "early" else THROUGH
    if now < first:
        return None
    options = captures(r65, now)
    # Both original markets retain enough history, even on the last allowed retry day.
    for start, finish, stamp in options:
        if not first <= start < first + 2 * DAY:
            continue
        market = r65 / "market" / f"market-daily-{stamp}.db"
        if not market.exists():
            continue
        files = {"market.db": market}
        with open_snapshot(market, market_only=True) as db:
            first_bar, last_bar, last_receipt = db.execute(
                "SELECT min(ts),max(ts),max(fetched_at) FROM fetch_log WHERE endpoint='5m' "
                "AND http_status=200 AND revised=0 AND n_items>0 AND fetched_at>=ts+300"
            ).fetchone()
            begin = START if phase == "early" else SPLIT
            if (
                first_bar is None
                or first_bar
                > entry._window(begin).start - 2 * entry.quality.TRAILING_N * entry.BUCKET_5M
                or last_bar < first - 600
                or last_receipt > finish
            ):
                continue
        if phase == "closing":
            before = [x for x in options if first - DAY <= x[0] and x[1] < first]
            if not before:
                raise ValueError("Missing canonical account backup immediately before cutoff")
            files["before.db"] = matched_account(r65, *before[-1][:2])
            files["account.db"] = matched_account(r65, start, finish)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            bundle = Path(temp) / "bundle"
            bundle.mkdir()
            manifests = {}
            for name, path in files.items():
                _uri(path)
                path_digest = digest(path)
                dest = bundle / name
                # A hard link retains the original immutable SQLite backup across R65 rotation.
                try:
                    os.link(path, dest)
                except OSError:
                    shutil.copyfile(path, dest)
                if digest(dest) != path_digest:
                    raise ValueError("Completed R65 backup changed during capture")
                manifests[name] = dict(source=path.name, sha256=path_digest)
            info = dict(
                stamp=stamp,
                finished=finish,
                files=manifests,
                first_bar=first_bar,
                last_bar=last_bar,
                last_receipt=last_receipt,
            )
            write_json(bundle / "source.json", info)
            bundle.rename(directory)
        return info
    return None


def account_at(before, after, market, through, target):
    """Build the ledger from exactly the received event prefix in a disposable offline copy."""
    with (
        closing(sqlite3.connect(_uri(before), uri=True)) as a,
        closing(sqlite3.connect(_uri(after), uri=True)) as b,
    ):
        early, late = account_info(a), account_info(b)
        if early["last_receipt"] > through or early["head"] > late["head"]:
            raise ValueError("Invalid cutoff-bracketing accounts")
        if prefix_hash(a, early["head"]) != prefix_hash(b, early["head"]):
            raise ValueError("Later account does not extend the earlier raw ledger")
        if early["forgotten_sha256"] != late["forgotten_sha256"]:
            raise ValueError("Manual inventory changes across the cutoff lack receipt timestamps")
        with closing(sqlite3.connect(target)) as db:
            b.backup(db)
            db.row_factory = sqlite3.Row
            removed = db.execute(
                "DELETE FROM ge_bridge_events WHERE received_at>?", (through,)
            ).rowcount
            # Exposure attribution and snapshots never supply outcome or score inputs.
            # Remove evidence that the historical reporter could only have seen later.
            for table, field in (
                ("recommendation_exposures", "shown_ts"),
                ("event_offer_links", "linked_at"),
                ("event_offer_links", "shown_ts"),
                ("screener_recommendations", "created_ts"),
                ("bank_snapshot", "saved_at"),
                ("ge_bridge_snapshot", "saved_at"),
            ):
                db.execute(f"DELETE FROM {table} WHERE {field}>?", (through,))
            db.execute(
                "DELETE FROM event_offer_links WHERE offer_id NOT IN "
                "(SELECT event_id FROM ge_bridge_events)"
            )
            if late["cursor_received"] > through:
                cursor = a.execute(
                    "SELECT byte_offset,anchor,covered_to,skipped_lines,updated_at "
                    "FROM ge_bridge_event_cursor WHERE id=1"
                ).fetchone()
                db.execute(
                    "UPDATE ge_bridge_event_cursor SET byte_offset=?,anchor=?,covered_to=?,"
                    "skipped_lines=?,updated_at=? WHERE id=1",
                    cursor,
                )
            db.commit()
            if removed:
                db.execute("ATTACH DATABASE ? AS market", (_uri(market),))
                ge_events.rebuild(db)
            pinned = account_info(db)
            if labels.account_receipts(db) > through:
                raise ValueError("A later account receipt survived the historical cutoff")
    return dict(before=early, after=late, asof=pinned, later_events_excluded=removed)


def issued(labels_frame, account, first, stop):
    """Keep actual bids after the archived reporter's last completed session in the denominator."""
    known = labels_frame[labels_frame.ts.between(first, stop, inclusive="left")][
        model.LABEL_COLUMNS
    ]
    with closing(sqlite3.connect(_uri(account), uri=True)) as db:
        raw = pd.read_sql_query(
            "SELECT o.offer_id AS order_id,coalesce(o.placed_ts,o.first_ts) AS ts,o.item_id,"
            "o.price AS bid,o.total AS qty,e.type,e.body,e.received_at,o.opening,o.placed_ts "
            "FROM event_offers o JOIN ge_bridge_events e ON e.event_id=o.offer_id "
            "WHERE o.side='buy' AND coalesce(o.placed_ts,o.first_ts)>=? "
            "AND coalesce(o.placed_ts,o.first_ts)<? ORDER BY ts,order_id",
            db,
            params=(first, stop),
        )
    tail = raw[~raw.order_id.isin(known.order_id)].copy()
    if not tail.empty:
        tail["placed_observed"] = [
            bool(
                r.type == "placed"
                and pd.notna(r.placed_ts)
                and not r.opening
                and not (body := json.loads(r.body)).get("unobserved")
                and not body.get("offline")
            )
            for r in tail.itertuples()
        ]
        tail["entry_known_ts"] = tail[["ts", "received_at"]].max(axis=1)
        tail["label72_valid"] = False
        tail["label72_horizon_ts"] = tail.ts + labels.HORIZON
        tail["label72_known_ts"] = pd.NA
        tail["label72_gp"] = pd.NA
        known = pd.concat([known, tail[model.LABEL_COLUMNS]], ignore_index=True)
    if len(known) != len(raw) or known.order_id.duplicated().any():
        raise ValueError("Issue denominator differs from canonical account")
    return known, len(tail)


def grade_sources(
    account,
    early_market,
    late_market,
    reporter,
    artifact,
    start=START,
    split=SPLIT,
    stop=STOP,
    through=THROUGH,
):
    """Extract the same frozen labels and predictors independently in each fixed date half."""
    rows = []
    skipped = 0
    for first, last, market in [(start, split, early_market), (split, stop, late_market)]:
        data = labels.extract(account, None, market, reporter)
        orders, tail = issued(data, account, first, last)
        skipped += tail
        if orders.empty:
            features = pd.DataFrame(columns=[*entry.KEY, "features_ok", "latest_receipt_ts"])
        else:
            features = entry.build(orders, market)
        rows.append(model.join_inputs(orders, features))
    all_rows = pd.concat(rows, ignore_index=True).sort_values(["ts", "order_id"], ignore_index=True)
    report = evaluation.grade(artifact, all_rows, start, through, stop)
    report["outside_completed_session"] = skipped
    return report


def run(root, r65, reporter, model_path, now, replay=False):
    root.mkdir(exist_ok=True, parents=True)
    if digest(model_path) != MODEL_SHA:
        raise ValueError("December detector digest differs")
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root / "grade.json").exists() and not replay:
            return read(root / "status.json")
        if replay and not all(
            (root / p).is_file() for p in ("grade.json", "early/source.json", "closing/source.json")
        ):
            raise ValueError("A completed retained grade is required for reproduction")
        early = preserve(r65, root, "early", now)
        end = preserve(r65, root, "closing", now)
        if not early or not end:
            status = dict(status="awaiting archives", early=bool(early), closing=bool(end))
            if (not early and now >= STOP + 2 * DAY) or (not end and now >= THROUGH + 2 * DAY):
                status["status"] = "missing required physical archive"
            write_json(root / "status.json", status)
            return status
        for phase, info in (("early", early), ("closing", end)):
            for name, stored in info["files"].items():
                if digest(root / phase / name) != stored["sha256"]:
                    raise ValueError("Retained SQLite snapshot checksum differs")
        with tempfile.TemporaryDirectory(dir=root) as temp:
            account = Path(temp) / "asof.db"
            late = root / "closing"
            proof = account_at(
                late / "before.db", late / "account.db", late / "market.db", THROUGH, account
            )
            result = grade_sources(
                account, root / "early/market.db", late / "market.db", reporter, read(model_path)
            )
        result.update(
            account_evidence=proof, sources={"early": early, "closing": end}, model_sha256=MODEL_SHA
        )
        status = dict(
            status="graded",
            issued=result["issued"],
            supported=result.get("supported_bids", result.get("all", {}).get("bids", 0)),
            canonical_cursor_covers_issuance=bool(
                proof["asof"]["covered_to"] and proof["asof"]["covered_to"] >= STOP
            ),
        )
        if not status["canonical_cursor_covers_issuance"]:
            status["status"] = "graded observed receipts with incomplete account coverage"
        if replay:
            if read(root / "grade.json") != result or read(root / "status.json") != status:
                raise ValueError("Replay differs from the frozen result")
            return {**status, "reproduced": True}
        write_json(root / "status.json", status)
        write_json(root / "grade.json", result)
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--r65", type=Path, default=R65)
    parser.add_argument("--reporter", type=Path, required=True)
    parser.add_argument(
        "--replay", action="store_true", help="Verify a completed grade from retained sources"
    )
    parser.add_argument(
        "--model", type=Path, default=SOURCE / "ml/artifacts/owner-large-win-20261208.json"
    )
    args = parser.parse_args()
    try:
        status = run(
            args.root,
            args.r65,
            args.reporter,
            args.model,
            int(datetime.now(UTC).timestamp()),
            args.replay,
        )
    except (ValueError, sqlite3.Error, OSError) as exc:
        if not args.replay and args.root.is_dir() and not (args.root / "grade.json").exists():
            write_json(
                args.root / "status.json",
                dict(status="unresolved source evidence", reason=str(exc)),
            )
        raise
    print(json.dumps(status))


if __name__ == "__main__":
    main()
