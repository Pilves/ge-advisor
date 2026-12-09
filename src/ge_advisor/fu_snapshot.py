"""Read-only offer snapshots from the owner's Flipping Utilities file."""

import json
import sqlite3

STATES = {"BUYING", "BOUGHT", "SELLING", "SOLD", "CANCELLED_BUY", "CANCELLED_SELL"}


def save(conn: sqlite3.Connection, payload: dict, now: int) -> None:
    """Store only the fields needed to show slots; never alter the trade ledger."""
    if not isinstance(payload, dict) or set(payload) != {"saved_at", "slots"}:
        raise ValueError("invalid snapshot")
    saved = payload["saved_at"]
    slots = payload["slots"]
    if type(saved) is not int or saved < 0 or saved > now + 60:
        raise ValueError("invalid snapshot time")
    if not isinstance(slots, list) or len(slots) > 8:
        raise ValueError("invalid slots")
    safe = []
    for s in slots:
        if not isinstance(s, dict) or set(s) != {
            "slot",
            "item_id",
            "state",
            "qty",
            "filled",
            "price",
        }:
            raise ValueError("invalid slot")
        if any(type(s[k]) is not int for k in ("slot", "item_id", "qty", "filled", "price")):
            raise ValueError("invalid slot values")
        if (
            not isinstance(s["state"], str)
            or not 0 <= s["slot"] < 8
            or not 0 < s["item_id"] <= 2**31 - 1
            or not 0 < s["qty"] <= 2**31 - 1
            or not 0 <= s["filled"] <= s["qty"]
            or not 0 <= s["price"] <= 2**63 - 1
            or s["state"] not in STATES
        ):
            raise ValueError("invalid slot values")
        safe.append(s)
    if len({s["slot"] for s in safe}) != len(safe):
        raise ValueError("duplicate slots")
    with conn:
        conn.execute(
            "INSERT INTO fu_snapshot(id, saved_at, checked_at, slots_json) VALUES (1, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET saved_at=excluded.saved_at, "
            "checked_at=excluded.checked_at, slots_json=excluded.slots_json "
            "WHERE excluded.saved_at >= fu_snapshot.saved_at",
            (saved, now, json.dumps(safe)),
        )


def load(conn: sqlite3.Connection) -> dict | None:
    row = conn.execute(
        "SELECT saved_at, checked_at, slots_json FROM fu_snapshot WHERE id=1"
    ).fetchone()
    if row is None:
        return None
    slots = json.loads(row["slots_json"])
    for slot in slots:
        item = conn.execute("SELECT name FROM items WHERE item_id=?", (slot["item_id"],)).fetchone()
        slot["name"] = item["name"] if item else f"Item {slot['item_id']}"
    return {"saved_at": row["saved_at"], "checked_at": row["checked_at"], "slots": slots}
