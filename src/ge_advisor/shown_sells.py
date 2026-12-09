"""Every sell call the page shows, kept for the record only (r68 R1): the price and quantity a row
told the owner to type, on which panel and from when to when, so his asks can be compared with the
advice. One row per piece of advice while it stays the same. Nothing in the app reads it."""

import json
import logging
import sqlite3
from collections.abc import Iterable, Mapping

log = logging.getLogger(__name__)

# Pruned like the record-only buy rows (DECISIONS 189).
RETENTION_S = 2 * 86400
# A row still on screen has its last showing moved forward at most this often...
TOUCH_S = 60
# ...and advice not shown for this long starts a new row when it shows again, so a row's span is
# time it was on screen (open pages refresh at least every 5 minutes).
GAP_S = 15 * 60
SAME = ("price", "qty", "verdict", "action")
_failed = False  # record_quietly has logged a failure in this process


def record(conn: sqlite3.Connection, rows: Iterable[Mapping], now: int) -> None:
    """Store `rows` (cockpit.sell_calls and the like: panel, slot, item_id, price, qty, verdict,
    action, record) as shown at `now`, then prune rows last shown over RETENTION_S ago."""
    for r in rows:
        last = conn.execute(
            "SELECT id, price, qty, verdict, action, last_ts FROM shown_sells "
            "WHERE panel = ? AND item_id = ? AND slot IS ? ORDER BY id DESC LIMIT 1",
            (r["panel"], r["item_id"], r["slot"]),
        ).fetchone()
        if (
            last is not None
            and tuple(last)[1:5] == tuple(r[k] for k in SAME)
            and now - last[5] <= GAP_S
        ):
            if now - last[5] >= TOUCH_S:
                conn.execute("UPDATE shown_sells SET last_ts = ? WHERE id = ?", (now, last[0]))
            continue
        conn.execute(
            "INSERT INTO shown_sells (panel, slot, item_id, price, qty, verdict, action, "
            "record_json, first_ts, last_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                r["panel"],
                r["slot"],
                r["item_id"],
                r["price"],
                r["qty"],
                r["verdict"],
                r["action"],
                json.dumps(r["record"], separators=(",", ":")),
                now,
                now,
            ),
        )
    # Only a due prune writes: most requests change nothing and take no write lock.
    cutoff = now - RETENTION_S
    if conn.execute("SELECT 1 FROM shown_sells WHERE last_ts < ? LIMIT 1", (cutoff,)).fetchone():
        conn.execute("DELETE FROM shown_sells WHERE last_ts < ?", (cutoff,))


def record_quietly(conn: sqlite3.Connection, rows: Iterable[Mapping], now: int) -> bool:
    """record() inside its own savepoint of the caller's transaction. This record is never read by
    the app, so any failure undoes only its own writes, is logged once per process, and is not
    raised: the buy rows recorded in the same transaction and the page carry on. True when
    recorded."""
    global _failed
    try:
        conn.execute("SAVEPOINT shown_sells")
        try:
            record(conn, rows, now)
        except Exception:
            conn.execute("ROLLBACK TO shown_sells")
            raise
        finally:
            conn.execute("RELEASE shown_sells")
    except Exception:
        if not _failed:
            _failed = True
            log.exception("Recording the sell calls shown failed; they are not recorded")
        return False
    return True
