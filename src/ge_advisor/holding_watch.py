"""Account-local decisions to keep an item. A confirmed change in buyer prices invites review."""

import json
import math
import sqlite3
from itertools import pairwise
from statistics import median

from ge_advisor import quality
from ge_advisor.config import Config
from ge_advisor.ingest import PERIOD_S

_PREFIX = "holding.watch."
_PERIOD = PERIOD_S["5m"]
_LOOKBACK = 86400
_MAX_AVERAGE = 2**53  # wiki_api accepts average GE prices only in this exactly representable range.


def saved_entries(conn: sqlite3.Connection):
    """Indexed, stable account-watch fingerprint; unrelated writes never wake a dashboard."""
    for key, value in conn.execute(
        "SELECT key, value_json FROM settings WHERE key GLOB ? ORDER BY key", (_PREFIX + "*",)
    ):
        suffix = key[len(_PREFIX) :]
        if suffix.isascii() and suffix.isdecimal():
            yield int(suffix), value


def watched_ids(conn: sqlite3.Connection) -> set[int]:
    """Cheap policy membership for a cached sale. No market reads or writes."""
    return {item_id for item_id, _ in saved_entries(conn)}


def _prices(conn, item_id, start, now, suspects):
    """Distinct closed, successfully fetched buyer-paid observations, in time order."""
    rows = conn.execute(
        "SELECT b.ts,b.avg_high FROM bucket_5m b JOIN fetch_log f ON f.endpoint='5m' AND f.ts=b.ts "
        "WHERE b.item_id=? AND b.ts BETWEEN ? AND ? AND b.high_vol>0 "
        "AND b.avg_high BETWEEN 1 AND ? AND f.http_status=200 AND f.n_items>0 "
        "AND f.fetched_at BETWEEN b.ts AND ? ORDER BY b.ts",
        (item_id, start, now - _PERIOD, _MAX_AVERAGE, now),
    )
    return [(ts, price) for ts, price in rows if ts not in suspects]


def save(conn: sqlite3.Connection, item_id: int, now: int, cfg: Config) -> None:
    """Start or explicitly restart a watch. Only this action captures a new baseline."""
    start = max(cfg.model_epoch, now - _LOOKBACK)
    suspects = quality.suspect_buckets(conn, "5m", start, now, share=cfg.suspect_share)
    prices = _prices(conn, item_id, start, now, suspects)
    recent = [gp for ts, gp in prices if now - (ts + _PERIOD) <= 3 * _PERIOD]
    changes = [abs(b - a) for (t, a), (u, b) in pairwise(prices) if u - t == _PERIOD]
    state = {
        "since": now,
        # Re-ticking a rising market must silence it at its current price. A lagging median
        # alone could alert again after two entirely flat bars.
        "baseline_gp": math.ceil(max(recent[-1], median(recent))) if len(recent) >= 2 else None,
        "noise_gp": max(1, math.ceil(2 * median(changes))) if changes else 1,
    }
    with conn:
        conn.execute(
            "INSERT INTO settings(key,value_json) VALUES(?,?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
            (_PREFIX + str(item_id), json.dumps(state)),
        )


def release(conn: sqlite3.Connection, item_id: int) -> bool:
    with conn:
        removed = conn.execute("DELETE FROM settings WHERE key=?", (_PREFIX + str(item_id),))
        if removed.rowcount:
            # Resume selling also clears this item's older quantity-specific "Not selling" choice.
            conn.execute("DELETE FROM holding_dismissals WHERE item_id=?", (item_id,))
    return bool(removed.rowcount)


def _signal(state, prices, now):
    # Exclude the click's whole inclusive second, even at a bucket boundary. Fresh evidence must
    # come strictly later. A lone cheap print cannot establish
    # a trough, and the two confirming prints cannot also establish their own reference.
    new = [(ts, gp) for ts, gp in prices if ts > state["since"]]
    lows = [math.ceil(max(a, b)) for (t, a), (u, b) in pairwise(new[:-2]) if u - t == _PERIOD]
    if state["baseline_gp"] is not None:
        lows.append(state["baseline_gp"])
    reference = min(lows, default=None)
    current = None
    review = False
    if prices and now - (prices[-1][0] + _PERIOD) <= 2 * _PERIOD:
        current = math.floor(prices[-1][1])
        if reference is not None and len(new) >= 2:
            (t, a), (u, b) = new[-2:]
            review = u - t == _PERIOD and b >= a >= reference + state["noise_gp"]
    return dict(current_gp=current, reference_gp=reference, review=review)


def plans(conn: sqlite3.Connection, now: int, cfg: Config) -> dict[int, dict]:
    """Latest market evidence for each saved preference. A review never releases the watch."""
    saved = dict(saved_entries(conn))
    if not saved:
        return {}
    start = max(cfg.model_epoch, now - _LOOKBACK)
    suspects = quality.suspect_buckets(conn, "5m", start, now, share=cfg.suspect_share)
    names = dict(
        conn.execute(
            "SELECT item_id, name FROM items WHERE item_id IN (SELECT value FROM json_each(?))",
            (json.dumps(list(saved)),),
        )
    )
    result = {}
    for item_id, value in saved.items():
        state = json.loads(value)
        prices = _prices(conn, item_id, max(start, state["since"] - 3 * _PERIOD), now, suspects)
        result[item_id] = dict(
            item_id=item_id,
            name=names.get(item_id, f"Item {item_id}"),
            **state,
            **_signal(state, prices, now),
        )
    return result
