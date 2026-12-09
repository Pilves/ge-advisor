"""Model defaults and personal conversion-alert preferences."""

import json
import re
import sqlite3
from dataclasses import replace

from ge_advisor.engine.model import OVERNIGHT_DEFAULTS, Params

# Sizes the Flip now page, labelled as an example, until GE Bridge has sent a snapshot. The owner's
# liquid on 2026-11-17 (prompt.md).
DEFAULT_OPENING_LIQUID = 14_000_000
MAX_GP = 2**63 - 1  # SQLite integer storage limit; all recorded money remains integer GP.

# Flip now defaults to the capture measured on the owner's resting offers (R1: 0.19-0.33 at the
# quote); Overnight keeps the Params prior.
SESSION_DEFAULTS = {"capture": 0.2}


def load_params(mode: str = "session") -> Params:
    """Flip now's Params, or Overnight's with its horizon from overnight_horizon_h."""
    if mode == "overnight":
        return replace(OVERNIGHT_DEFAULTS, horizon_h=float(OVERNIGHT_DEFAULTS.overnight_horizon_h))
    return replace(Params(), **SESSION_DEFAULTS)


GP_DECIMALS = {"k": 3, "m": 6, "b": 9}


def parse_gp(text: str) -> int:
    """'14,000,000', '14 000 000' and '14_000_000' all mean 14000000, and so do '14m' and '14M',
    the way the pages print gp: k, m and b scale by a thousand, a million and a billion and may
    carry decimals ('1.5b') as long as the result is a whole gp. Raises ValueError."""
    cleaned = "".join(text.split()).replace(",", "").replace("_", "")
    match = re.fullmatch(r"([0-9]+)(?:\.([0-9]+))?([kmbKMB])?", cleaned)
    if match is None or (match[2] is not None and match[3] is None):
        raise ValueError("must be a whole number of gp, like 14,000,000 or 14m")
    places = GP_DECIMALS.get((match[3] or "").lower(), 0)
    fraction = (match[2] or "").rstrip("0")
    if len(fraction) > places:
        raise ValueError("must be a whole number of gp, like 14,000,000 or 14m")
    gp = int(match[1] + fraction.ljust(places, "0"))
    if gp <= 0:
        raise ValueError("must be > 0")
    if gp > MAX_GP:
        raise ValueError(f"must be at most {MAX_GP:,} gp")
    return gp


_HIDDEN_CONVERSIONS = "conversions.hidden"


def hidden_conversions(conn: sqlite3.Connection) -> frozenset[str]:
    """Conversion keys the owner chose never to be shown (he may lack the level or quest)."""
    row = conn.execute(
        "SELECT value_json FROM settings WHERE key = ?", (_HIDDEN_CONVERSIONS,)
    ).fetchone()
    try:
        keys = json.loads(row[0]) if row else []
    except ValueError:
        keys = []
    if not isinstance(keys, list):
        return frozenset()
    return frozenset(k for k in keys if isinstance(k, str))


def set_conversion_hidden(conn: sqlite3.Connection, key: str, hidden: bool) -> None:
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        keys = hidden_conversions(conn)
        keys = keys | {key} if hidden else keys - {key}
        if keys:
            conn.execute(
                "INSERT INTO settings(key, value_json) VALUES (?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                (_HIDDEN_CONVERSIONS, json.dumps(sorted(keys))),
            )
        else:
            conn.execute("DELETE FROM settings WHERE key = ?", (_HIDDEN_CONVERSIONS,))


_SLOT_ALERTS = "alerts.slots"


def slot_alerts(conn: sqlite3.Connection) -> bool:
    """Whether the open Flip page alerts this account when an offer completes or a slot frees
    (r68 U2). Off unless the owner turned it on."""
    row = conn.execute("SELECT value_json FROM settings WHERE key = ?", (_SLOT_ALERTS,)).fetchone()
    try:
        return row is not None and json.loads(row[0]) is True
    except ValueError:
        return False


def set_slot_alerts(conn: sqlite3.Connection, on: bool) -> None:
    with conn:
        if on:
            conn.execute(
                "INSERT INTO settings(key, value_json) VALUES (?, 'true')"
                " ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                (_SLOT_ALERTS,),
            )
        else:
            conn.execute("DELETE FROM settings WHERE key = ?", (_SLOT_ALERTS,))
