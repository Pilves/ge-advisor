"""Acquire the fixed post-epoch Wiki five-minute history in a separate market-only store."""

import fcntl
import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from math import ceil
from pathlib import Path

import httpx

from ge_advisor import db, storage_split
from ge_advisor.config import load_config
from ge_advisor.wiki_api import WikiAPIError, parse_bucket
from ml.official_archive import EPOCH, OFFICIAL, PACE_S, _retry_delay

ROOT = Path.home() / ".local/share/ge-advisor/ml/wiki-5m-post-epoch-20261120"
END = 1794313200  # November 10, 2026 12:20 UTC, exclusive
PERIOD = 300
MARKER = "ml.official-5m-postepoch.v1"
SPEC = {"source": OFFICIAL + "/5m", "start": EPOCH, "end_exclusive": END, "step_s": PERIOD}


def _market(path):
    if not path.exists():
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".db")
        os.close(fd)
        try:
            with closing(sqlite3.connect(tmp)) as con, con:
                con.execute("BEGIN")
                storage_split._numbered(con, "market")
                con.execute(f"PRAGMA application_id={db.MARKET_ID}")
                con.execute(
                    "INSERT INTO poll_state(endpoint, etag) VALUES(?,?)", (MARKER, json.dumps(SPEC))
                )
            os.link(tmp, path)
        finally:
            os.unlink(tmp)
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=30)
    try:
        row = con.execute("SELECT etag FROM poll_state WHERE endpoint=?", (MARKER,)).fetchone()
        if not row or json.loads(row[0]) != SPEC:
            raise ValueError("Expected the dedicated post-epoch market archive")
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=FULL")
    except BaseException:
        con.close()
        raise
    return con


def _journal(con):
    con.executescript("""
        CREATE TABLE IF NOT EXISTS progress (
            id INTEGER PRIMARY KEY CHECK (id=1), next_ts INTEGER NOT NULL,
            not_before_ms INTEGER NOT NULL,
            start_ts INTEGER NOT NULL, end_ts INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS attempts (
            id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, started_ms INTEGER NOT NULL,
            received_ms INTEGER,
            http_status INTEGER, outcome TEXT NOT NULL, n_items INTEGER
        );
        CREATE INDEX IF NOT EXISTS attempts_ts ON attempts(ts);
        CREATE UNIQUE INDEX IF NOT EXISTS in_flight ON attempts(outcome) WHERE outcome='in_flight';
    """)
    with con:
        con.execute("INSERT OR IGNORE INTO progress VALUES(1,?,0,?,?)", (EPOCH, EPOCH, END))
    row = con.execute("SELECT start_ts,end_ts FROM progress WHERE id=1").fetchone()
    if row != (EPOCH, END):
        raise ValueError("Request journal window differs from the frozen market archive")


def _finish(log, seq, next_ts, received, status, outcome, count, cooldown):
    with log:
        log.execute(
            "UPDATE attempts SET received_ms=?, http_status=?, outcome=?, n_items=? WHERE id=?",
            (ceil(received * 1000), status, outcome, count, seq),
        )
        log.execute(
            "UPDATE progress SET next_ts=?,not_before_ms=? WHERE id=1",
            (next_ts, ceil((received + cooldown) * 1000)),
        )


def _recover(log, market, now):
    # Market rows commit first. Recover their receipt marker if a shutdown separated the commits.
    row = log.execute("SELECT id,ts FROM attempts WHERE outcome='in_flight'").fetchone()
    if row:
        seq, ts = row
        fetched = market.execute(
            "SELECT fetched_at,http_status,n_items FROM fetch_log WHERE endpoint='5m' AND ts=?",
            (ts,),
        ).fetchone()
        if fetched:
            when, code, n = fetched
            result = ("nonempty" if n else "empty") if code == 200 else "unavailable"
            _finish(log, seq, ts + PERIOD, when, code, result, n, PACE_S)
        else:
            with log:
                log.execute("UPDATE attempts SET outcome='interrupted' WHERE id=?", (seq,))
                log.execute(
                    "UPDATE progress SET not_before_ms=max(not_before_ms,?) WHERE id=1",
                    (ceil((now + 600) * 1000),),
                )


def _step(log, market, client, clock):
    ts, wait = log.execute("SELECT next_ts,not_before_ms FROM progress WHERE id=1").fetchone()
    if ts == END:
        return None
    if not EPOCH <= ts < END or ts % PERIOD:
        raise ValueError("Invalid request cursor")
    now = clock()
    if now < wait / 1000:
        return wait / 1000 - now
    if ts + PERIOD > now:
        raise ValueError("Requested Wiki bar has not closed")
    with log:
        seq = log.execute(
            "INSERT INTO attempts(ts,started_ms,outcome) VALUES(?,?,'in_flight')",
            (ts, ceil(now * 1000)),
        ).lastrowid
        log.execute("UPDATE progress SET not_before_ms=? WHERE id=1", (ceil((now + 600) * 1000),))
    try:
        response = client.get(SPEC["source"], params={"timestamp": ts})
    except httpx.RequestError as exc:
        _finish(log, seq, ts, clock(), None, "transport_" + type(exc).__name__, None, 600)
        print(
            f"Bucket {ts} transport {type(exc).__name__}, retry after at least 600 seconds",
            flush=True,
        )
        return 600
    received = clock()
    code = response.status_code
    if code == 429 or 500 <= code < 600:
        delay = _retry_delay(response.headers.get("Retry-After"), received)
        _finish(log, seq, ts, received, code, "retry", None, delay)
        print(f"Bucket {ts} HTTP {code}, retry after {delay} seconds", flush=True)
        return delay
    if code == 200:
        try:
            _, rows = parse_bucket(response.json(), expected_ts=ts)
        except (ValueError, WikiAPIError, TypeError) as exc:
            # Keep this failed receipt visible. Never synthesize a market observation from it.
            _finish(
                log, seq, ts + PERIOD, received, code, "invalid_" + type(exc).__name__, None, PACE_S
            )
            print(f"Bucket {ts} HTTP 200 invalid {type(exc).__name__}", flush=True)
            return PACE_S
        db.upsert_buckets(market, "5m", ts, rows, fetched_at=ceil(received))
        n = len(rows)
        result = "nonempty" if n else "empty"
    elif code in (404, 410):
        n = 0
        result = "unavailable"
        db.record_fetch(market, "5m", ts, ceil(received), code, 0)
    else:
        _finish(log, seq, ts, received, code, "unexpected_http", None, 600)
        raise RuntimeError(f"Unexpected Wiki HTTP {code} at {ts}, bucket remains pending")
    _finish(log, seq, ts + PERIOD, received, code, result, n, PACE_S)
    print(
        f"Bucket {ts} HTTP {code} {result} {n} items, {(END - ts - PERIOD) // PERIOD} remaining",
        flush=True,
    )
    return PACE_S


def download(directory=ROOT, *, config=None, transport=None, clock=time.time, sleep=time.sleep):
    config = load_config() if config is None else config
    if config.api_base.rstrip("/") != OFFICIAL or not config.user_agent.strip():
        raise ValueError("The official endpoint and configured User-Agent are required")
    directory = directory.resolve()
    if (directory / "market.db").resolve() == config.db_path.resolve():
        raise ValueError("Backfill requires its own market store")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / "writer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        with (
            closing(_market(directory / "market.db")) as market,
            closing(sqlite3.connect(directory / "requests.db", timeout=30)) as log,
            httpx.Client(
                headers={"User-Agent": config.user_agent},
                transport=transport,
                timeout=30,
                follow_redirects=False,
            ) as client,
        ):
            _journal(log)
            _recover(log, market, clock())
            while (delay := _step(log, market, client, clock)) is not None:
                sleep(delay)


if __name__ == "__main__":
    download()
