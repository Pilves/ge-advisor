"""Items the player chose never to be suggested for buying, per account.

Kept in the account's settings like Keep for later (holding_watch), one key per item: an extra
table would fail db.check_layout on the previous release after a rollback. Ignoring removes an
item from the buy screens only (cockpit); holding, selling and counting the profit of an item
already bought are untouched. No expiry: an item stays until the player removes it.
"""

import json
import sqlite3

_PREFIX = "ignore.item."
# The facts offered as a hint: items bought nothing from at least this many buy offers lately.
NEVER_FILLED_DAYS = 14
NEVER_FILLED_OFFERS = 3
NEVER_FILLED_ROWS = 10


def _key(item_id: int) -> str:
    return _PREFIX + str(item_id)


def _entries(conn: sqlite3.Connection):
    for key, value in conn.execute(
        "SELECT key, value_json FROM settings WHERE key GLOB ? ORDER BY key", (_PREFIX + "*",)
    ):
        suffix = key[len(_PREFIX) :]
        if suffix.isascii() and suffix.isdecimal():
            yield int(suffix), value


def ids(conn: sqlite3.Connection) -> frozenset[int]:
    """The ignored item ids: one indexed read."""
    return frozenset(item_id for item_id, _ in _entries(conn))


def add(conn: sqlite3.Connection, item_id: int, now: int) -> bool:
    """Ignore an item; False when it already was (its original time is kept)."""
    with conn:
        done = conn.execute(
            "INSERT INTO settings(key, value_json) VALUES (?, ?) ON CONFLICT(key) DO NOTHING",
            (_key(item_id), json.dumps({"since": now})),
        )
    return bool(done.rowcount)


def remove(conn: sqlite3.Connection, item_id: int) -> bool:
    with conn:
        done = conn.execute("DELETE FROM settings WHERE key = ?", (_key(item_id),))
    return bool(done.rowcount)


def never_filled(conn: sqlite3.Connection, now: int, skip=frozenset()) -> list[dict]:
    """Items with at least NEVER_FILLED_OFFERS buy offers placed in the last NEVER_FILLED_DAYS
    and not one unit bought by any of them, most offers first: facts from the event log, no
    model. Offers open when the log began, or whose slot was later found changed without the
    log saying why (fills may be missing), keep an item out, since "none filled" is not known."""
    rows = conn.execute(
        "SELECT o.item_id, i.name, count(*) AS offers FROM event_offers o "
        "JOIN items i USING (item_id) "
        "WHERE o.side = 'buy' AND coalesce(o.placed_ts, o.first_ts) >= ? "
        "GROUP BY o.item_id HAVING count(*) >= ? AND max(o.done) = 0 "
        "AND max(o.unobserved) = 0 AND max(o.opening) = 0 "
        "ORDER BY offers DESC, max(coalesce(o.placed_ts, o.first_ts)) DESC",
        (now - NEVER_FILLED_DAYS * 86400, NEVER_FILLED_OFFERS),
    )
    out = [dict(r) for r in rows if r["item_id"] not in skip]
    return out[:NEVER_FILLED_ROWS]


def view(conn: sqlite3.Connection, now: int) -> dict:
    """The Flip page's list: ignored items newest first, and the never-filled facts."""
    saved = {item_id: json.loads(value).get("since", 0) for item_id, value in _entries(conn)}
    names = dict(
        conn.execute(
            "SELECT item_id, name FROM items WHERE item_id IN (SELECT value FROM json_each(?))",
            (json.dumps(list(saved)),),
        )
    )
    rows = sorted(
        (
            {"item_id": i, "name": names.get(i, f"Item {i}"), "since": since}
            for i, since in saved.items()
        ),
        key=lambda r: (-r["since"], r["name"].casefold()),
    )
    return {"rows": rows, "never_filled": never_filled(conn, now, frozenset(saved))}
