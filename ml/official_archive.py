"""Official Wiki market archives and the bounded, standalone hourly training pilot."""

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from datetime import UTC
from email.utils import parsedate_to_datetime
from math import ceil
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx

from ge_advisor import db, quality, storage_split
from ge_advisor.config import Config, load_config
from ge_advisor.ingest import PERIOD_S
from ge_advisor.wiki_api import parse_bucket
from ml.snapshots import _uri, open_snapshot

OFFICIAL = "https://prices.runescape.wiki/api/v2/osrs"
EPOCH = Config().model_epoch
DEFAULT = Path.home() / ".local/share/ge-advisor/ml/official-bulk-v1/market.db"
MARKER = "ml.official-archive.v1"
PACE_S = 3.2
PILOT_HOURS = 168
PILOT = "hourly-training-only"


def _meta(conn):
    row = conn.execute("SELECT etag FROM poll_state WHERE endpoint=?", (MARKER,)).fetchone()
    if not row:
        raise ValueError("Expected an initialized ML-only official archive")
    meta = json.loads(row[0])
    if meta.get("purpose") == PILOT:
        if not (
            meta["until"] == EPOCH
            and 0 < EPOCH - meta["start"] <= PILOT_HOURS * 3600
            and meta["start"] % 3600 == 0
        ):
            raise ValueError("Invalid training-only pilot window")
    elif meta["start"] != EPOCH:
        raise ValueError("Invalid post-epoch archive")
    if meta["source"] != OFFICIAL:
        raise ValueError("Archive source or epoch does not match")
    return meta


def _seed_recon(conn, index, start, until, as_of, periods):
    imported = []
    for line in index.read_text().splitlines():
        entry = json.loads(line)
        url = urlsplit(entry["url"])
        period = url.path.rsplit("/", 1)[-1]
        stamps = parse_qs(url.query).get("timestamp", [])
        if (
            period not in periods
            or f"{url.scheme}://{url.netloc}{url.path}" != f"{OFFICIAL}/{period}"
            or entry["status"] != 200
            or len(stamps) != 1
        ):
            continue
        ts, when = int(stamps[0]), int(entry["t_end_unix"])
        if (
            ts % PERIOD_S[period]
            or ts < start
            or ts + PERIOD_S[period] > min(when, until)
            or when > as_of
            or conn.execute(
                "SELECT 1 FROM fetch_log WHERE endpoint=? AND ts=?", (period, ts)
            ).fetchone()
        ):
            continue
        with gzip.open(index.parent / entry["raw"], "rt") as f:
            _, rows = parse_bucket(json.load(f), expected_ts=ts)
        db.upsert_buckets(conn, period, ts, rows, fetched_at=when)
        imported.append(
            {"period": period, "ts": ts, "source_file": entry["raw"], "item_rows": len(rows)}
        )
    return imported


def seed(
    snapshot: Path,
    output: Path,
    until: int,
    as_of: int,
    index: Path | None = None,
    *,
    pilot_hours: int = 0,
):
    """Only named market tables cross the boundary, even when the source is a combined backup."""
    start = EPOCH - pilot_hours * 3600
    periods = ("1h",) if pilot_hours else tuple(PERIOD_S)
    if pilot_hours and (not 1 <= pilot_hours <= PILOT_HOURS or until != EPOCH):
        raise ValueError(
            "Only a bounded hourly training pilot immediately before the epoch is allowed"
        )
    if not start < until <= as_of or until % 300:
        raise ValueError(
            "Expected a closed, post-epoch five-minute boundary and later capture time"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with snapshot.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    meta = {
        "source": OFFICIAL,
        "start": start,
        "until": until,
        "seed_as_of": as_of,
        "seed_sha256": digest,
        "recon_index_sha256": hashlib.sha256(index.read_bytes()).hexdigest() if index else None,
    }
    if pilot_hours:
        meta["purpose"] = PILOT
    if output.exists():
        with closing(sqlite3.connect(_uri(output), uri=True)) as conn:
            existing = _meta(conn)
            if any(existing[k] != v for k, v in meta.items()):
                raise ValueError("Destination already contains a different frozen archive")
        return
    with open_snapshot(snapshot, market_only=True):
        pass  # Validate the checkpoint's real layout before opening it as a read-only attachment.
    fd, temp = tempfile.mkstemp(dir=output.parent, prefix=".seed-", suffix=".db")
    os.close(fd)
    temp = Path(temp)
    try:
        with closing(sqlite3.connect(temp, uri=True)) as conn:
            conn.execute("ATTACH DATABASE ? AS src", (_uri(snapshot),))
            with conn:
                conn.execute("BEGIN")
                storage_split._numbered(conn, "market")
                conn.execute(f"PRAGMA application_id={db.MARKET_ID}")
                # Historical combined schemas before icons have the same named price columns.
                cols = [r[1] for r in conn.execute("PRAGMA src.table_info(items)")]
                fields = ",".join(
                    k
                    for k in (
                        "item_id",
                        "name",
                        "members",
                        "buy_limit",
                        "lowalch",
                        "highalch",
                        "value",
                        "updated_at",
                        "icon",
                    )
                    if k in cols
                )
                conn.execute(
                    f"INSERT INTO main.items({fields}) SELECT {fields} FROM src.items "
                    "WHERE updated_at<=?",
                    (as_of,),
                )
                for period in periods:
                    p = PERIOD_S[period]
                    conn.execute(
                        "INSERT INTO main.fetch_log SELECT * FROM src.fetch_log "
                        "WHERE endpoint=? AND ts>=? AND ts+?<=? AND ts%?=0 AND http_status=200 "
                        "AND fetched_at BETWEEN ts+? AND ?",
                        (period, start, p, until, p, p, as_of),
                    )
                    conn.execute(
                        f"INSERT INTO main.bucket_{period} SELECT b.* FROM main.fetch_log f "
                        f"JOIN src.bucket_{period} b USING(ts) WHERE f.endpoint=?",
                        (period,),
                    )
            meta["recon_additions"] = (
                _seed_recon(conn, index, start, until, as_of, periods) if index else []
            )
            with conn:
                conn.execute(
                    "INSERT INTO poll_state(endpoint,etag) VALUES(?,?)",
                    (MARKER, json.dumps(meta, sort_keys=True)),
                )
        os.link(temp, output)  # Only a complete seed can become visible; never overwrite a store.
    finally:
        temp.unlink(missing_ok=True)


def _missing(conn, period, start, until):
    p = PERIOD_S[period]
    fetched = {
        row[0]
        for row in conn.execute(
            "SELECT ts FROM fetch_log WHERE endpoint=? AND http_status=200 AND ts>=? AND ts+?<=?",
            (period, start, p, until),
        )
    }
    return [ts for ts in range(start, until - p + 1, p) if ts not in fetched]


def status(output):
    with closing(
        sqlite3.connect(output.resolve(strict=True).as_uri() + "?mode=ro", uri=True)
    ) as conn:
        conn.row_factory = sqlite3.Row
        meta = _meta(conn)
        summary = {}
        for period in ("1h",) if meta.get("purpose") == PILOT else PERIOD_S:
            p = PERIOD_S[period]
            n, empty, on_time, rows = conn.execute(
                "SELECT count(*),sum(n_items=0),sum(n_items>0 AND fetched_at<=ts+?),sum(n_items) "
                "FROM fetch_log WHERE endpoint=?",
                (p + 300, period),
            ).fetchone()
            missing = _missing(conn, period, meta["start"], meta["until"])
            suspects = quality.suspect_buckets(
                conn, period, meta["start"], meta["until"], share=Config().suspect_share
            )
            summary[period] = {
                "expected": (meta["until"] - meta["start"]) // p,
                "fetched": n,
                "settled_empty": empty or 0,
                "nonempty_fetched_within_5m_of_close": on_time or 0,
                "suspect": len(suspects),
                "item_rows": rows or 0,
                "missing": len(missing),
                "missing_ranges": quality.compact_ranges(missing, p),
            }
        return meta | {"periods": summary, "acquisition": _mode(conn)}


def _mode(conn):
    row = conn.execute("SELECT etag FROM poll_state WHERE endpoint='ml.acquisition'").fetchone()
    return row[0] if row else "paused"


def set_mode(output, mode):
    """A stop after a failed regime comparison is permanent for this pilot."""
    if mode not in {"active", "paused", "stopped"}:
        raise ValueError("Unknown acquisition state")
    with (
        closing(
            sqlite3.connect(output.resolve(strict=True).as_uri() + "?mode=rw", uri=True)
        ) as conn,
        conn,
    ):
        conn.execute("BEGIN IMMEDIATE")
        if _meta(conn).get("purpose") != PILOT or (_mode(conn) == "stopped" and mode != "stopped"):
            raise ValueError("Acquisition is restricted to the approved, unstopped hourly pilot")
        conn.execute(
            "INSERT INTO poll_state(endpoint,etag) VALUES('ml.acquisition',?) "
            "ON CONFLICT(endpoint) DO UPDATE SET etag=excluded.etag",
            (mode,),
        )


def _retry_delay(value, now):
    if value:
        try:
            return max(600, int(value))
        except ValueError:
            try:
                when = parsedate_to_datetime(value)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=UTC)
                return max(600, ceil(when.timestamp() - now))
            except (ValueError, OverflowError, TypeError):
                pass
    return 600


def _step(conn, client, clock):
    """Return seconds to wait, or None when disabled or complete. Caller owns the writer lease."""
    meta = _meta(conn)
    if meta.get("purpose") != PILOT or _mode(conn) != "active":
        return None
    missing = _missing(conn, "1h", meta["start"], meta["until"])
    if not missing:
        return None
    row = conn.execute(
        "SELECT last_ok_at FROM poll_state WHERE endpoint='ml.next-attempt-ms'"
    ).fetchone()
    now = clock()
    if row and row[0] > now * 1000:
        return row[0] / 1000 - now
    ts = missing[-1]
    if ts + 3600 > now:
        raise ValueError("Pilot bucket has not closed")
    # If interrupted after any request, conservatively wait at least ten minutes before retrying.
    db.set_poll_state(conn, "ml.next-attempt-ms", ok_at=ceil((now + 600) * 1000))
    try:
        resp = client.get(OFFICIAL + "/1h", params={"timestamp": ts})
    except httpx.RequestError as exc:
        db.set_poll_state(conn, "ml.next-attempt-ms", ok_at=ceil((clock() + 600) * 1000))
        print(
            f"Transport unavailable ({type(exc).__name__}); waiting at least 600 seconds",
            flush=True,
        )
        return 600
    when = clock()
    if resp.status_code == 429 or 500 <= resp.status_code < 600:
        delay = _retry_delay(resp.headers.get("Retry-After"), when)
        db.set_poll_state(conn, "ml.next-attempt-ms", ok_at=ceil((when + delay) * 1000))
        print(f"Wiki HTTP {resp.status_code}; waiting at least {delay} seconds", flush=True)
        return delay
    # An unexpected response fails the unit and leaves the timestamp missing.
    resp.raise_for_status()
    _, rows = parse_bucket(resp.json(), expected_ts=ts)
    db.upsert_buckets(conn, "1h", ts, rows, fetched_at=ceil(when))
    db.set_poll_state(conn, "ml.next-attempt-ms", ok_at=ceil((when + PACE_S) * 1000))
    print(
        f"Stored official hour {ts} ({len(rows)} items); {len(missing) - 1} hours remain",
        flush=True,
    )
    return PACE_S


def download(output, *, cfg=None, transport=None, clock=time.time, sleep=time.sleep):
    """One resumable, paced, hourly-only writer for the authorized 168-hour ML pilot."""
    cfg = load_config() if cfg is None else cfg
    path = output.resolve(strict=True)
    if path == cfg.db_path.resolve() or cfg.api_base.rstrip("/") != OFFICIAL:
        raise ValueError("Use a separate ML store and the official Wiki endpoint")
    with path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        with (
            closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as conn,
            httpx.Client(
                headers={"User-Agent": cfg.user_agent},
                transport=transport,
                follow_redirects=False,
                timeout=30,
            ) as client,
        ):
            while (delay := _step(conn, client, clock)) is not None:
                sleep(min(delay, 15))  # Check for a persisted operator pause during a long embargo.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, default=DEFAULT)
    sub = p.add_subparsers(dest="command", required=True)
    init = sub.add_parser("seed")
    init.add_argument("snapshot", type=Path)
    init.add_argument("--until", type=int, required=True)
    init.add_argument("--as-of", type=int, required=True)
    init.add_argument("--recon-index", type=Path)
    init.add_argument("--pilot-hours", type=int, default=0)
    sub.add_parser("status")
    sub.add_parser("download")
    mode = sub.add_parser("acquisition")
    mode.add_argument("state", choices=("active", "paused", "stopped"))
    a = p.parse_args()
    if a.command == "download":
        download(a.store)
        return
    if a.command == "seed":
        seed(a.snapshot, a.store, a.until, a.as_of, a.recon_index, pilot_hours=a.pilot_hours)
    elif a.command == "acquisition":
        set_mode(a.store, a.state)
    print(json.dumps(status(a.store), indent=2))


if __name__ == "__main__":
    main()
