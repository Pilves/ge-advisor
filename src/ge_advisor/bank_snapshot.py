"""Last bank snapshot, from Bank Memory or GE Bridge (the newer observation wins), kept separate
from the trade ledger."""

import json
import sqlite3


def save(conn: sqlite3.Connection, payload: dict, now: int) -> None:
    if not isinstance(payload, dict) or set(payload) != {"saved_at", "items"}:
        raise ValueError("invalid bank snapshot")
    saved, items = payload["saved_at"], payload["items"]
    if type(saved) is not int or not 0 <= saved <= now + 60:
        raise ValueError("invalid snapshot time")
    if not isinstance(items, list) or len(items) > 2000:
        raise ValueError("invalid bank items")
    safe = []
    seen = set()
    for item in items:
        if not isinstance(item, dict) or set(item) != {"item_id", "qty"}:
            raise ValueError("invalid bank item")
        item_id, qty = item["item_id"], item["qty"]
        if (
            type(item_id) is not int
            or type(qty) is not int
            or not 0 < item_id <= 2**31 - 1
            or not 0 < qty <= 2**31 - 1
            or item_id in seen
        ):
            raise ValueError("invalid bank item")
        seen.add(item_id)
        safe.append({"item_id": item_id, "qty": qty})
    with conn:
        conn.execute(
            "INSERT INTO bank_snapshot VALUES (1, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET saved_at=excluded.saved_at, "
            "checked_at=excluded.checked_at, items_json=excluded.items_json "
            "WHERE excluded.saved_at >= bank_snapshot.saved_at",
            (saved, now, json.dumps(safe)),
        )


def load(conn: sqlite3.Connection) -> dict | None:
    row = conn.execute("SELECT * FROM bank_snapshot WHERE id=1").fetchone()
    if row is None:
        return None
    return {
        "saved_at": row["saved_at"],
        "checked_at": row["checked_at"],
        "items": json.loads(row["items_json"]),
    }
