"""Wake each public cockpit on its own collector writes and the shared market feed."""

import asyncio
import json
import sqlite3
import time
from contextlib import closing

from starlette.concurrency import run_in_threadpool

from ge_advisor import db, ge_bridge, holding_watch
from ge_advisor.web.stream import PING_S, RETRY_MS

CHECK_S = 1.0


def _bridge_state(conn):
    # Primary-key singleton reads. Comparison excludes recommendation exposure writes caused
    # by rendering. The payloads distinguish two different snapshots written in the same second.
    game = conn.execute(
        "SELECT saved_at, checked_at, json_remove(data_json, '$.saved_at') AS payload "
        "FROM ge_bridge_snapshot WHERE id=1"
    ).fetchone()
    other = tuple(
        conn.execute(f"SELECT * FROM {table} WHERE id=1").fetchone()
        for table in ("ge_bridge_event_cursor", "bank_snapshot", "fu_snapshot")
    )
    return game, (*other, tuple(holding_watch.saved_entries(conn)))


def _bridge_topic(before, after, now):
    previous, previous_other = before
    current, current_other = after
    if previous_other != current_other or previous is None or current is None:
        return "bridge"
    if previous["payload"] != current["payload"]:
        return "bridge"
    was_current = ge_bridge.times_current(previous["saved_at"], previous["checked_at"], now)
    is_current = ge_bridge.times_current(current["saved_at"], current["checked_at"], now)
    # After a stalled feed resumes the panels must replace their last-seen instructions.
    # A regular ten-second save of identical offers only updates the Game clock.
    return "bridge" if is_current != was_current else "link"


def _versions(conn):
    return (
        conn.execute("PRAGMA main.data_version").fetchone()[0],
        conn.execute("PRAGMA market.data_version").fetchone()[0],
    )


async def account_messages(
    cfg, pulse, authorized, *, check_s=CHECK_S, ping_s=PING_S, clock=time.time, live=lambda: True
):
    """One read-only watcher per open stream. No subscriber means no polling. The stream ends
    within `check_s` once `live()` is false; the page's EventSource then reconnects."""
    with closing(db.account_connection(cfg)) as conn:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA busy_timeout=100")
        sub = pulse.subscribe()
        try:
            private, market = _versions(conn)
            bridge = _bridge_state(conn)
            next_check = time.monotonic() + ping_s
            yield f"retry: {RETRY_MS}\n\n"
            while True:
                try:
                    await asyncio.wait_for(sub.wake.wait(), timeout=check_s)
                except TimeoutError:
                    pass
                if not live():
                    return
                topics = pulse.take(sub)
                now = time.monotonic()
                if now >= next_check:
                    if not await run_in_threadpool(authorized):
                        return
                    next_check = now + ping_s
                    yield "event: ping\ndata: \n\n"
                try:
                    new_private, new_market = _versions(conn)
                    if private != new_private:
                        observed = _bridge_state(conn)
                        if bridge != observed:
                            topics.add(_bridge_topic(bridge, observed, int(clock())))
                        bridge = observed
                    if market != new_market:
                        topics.add("prices")
                    private, market = new_private, new_market
                except sqlite3.OperationalError:
                    # An exclusive DDL lock is transient. Leave versions at their last good values.
                    continue
                if topics:
                    if not await run_in_threadpool(authorized):
                        return
                    yield f"event: sync\ndata: {json.dumps(sorted(topics))}\n\n"
        finally:
            pulse.unsubscribe(sub)
