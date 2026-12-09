"""The published ranker that chooses Buy now (DECISIONS 185; engine/ml_slot.py), and the record of
the single ML slot that came before it (DECISIONS 182, 183), kept as history.

Codex publishes the model it currently ranks best into GE_ML_LIVE_DIR: `current.json` names the
schema, the model id, the weights file beside it and that file's sha256. `current` reads them on
use and keeps a valid model until either file's modification time or size changes, so a new
current.json takes effect when the page is next computed, without a release: on new data, and at
the latest at the next five-minute boundary (cockpit.expires_at). A missing, unreadable or invalid
file means the engine's own plan (the page is exactly as without the setting), logged once per
problem, and
is read again on the next use, whichever of the two files the publisher writes last.
"""

import hashlib
import json
import logging
import re
import sqlite3
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ge_advisor import ge_events, profit
from ge_advisor.config import Config
from ge_advisor.engine import ml_slot

log = logging.getLogger(__name__)

POINTER = "current.json"
STARTED_KEY = "ml_slot.started"
# When a Buy now row the model chose (a plan or next-up row, DECISIONS 185) was first recorded: the
# end of the single ML slot's record, since later Buy now rows are the model's without an ML stamp.
# Nothing writes STARTED_KEY any more, so the record shows only where the ML slot ran.
ALL_KEY = "ml_all.started"
_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Model:
    model_id: str
    ranker: ml_slot.Ranker


_lock = threading.Lock()
# (folder, pointer stamp, weights file name, weights stamp, Model) of the last valid model
_cache: tuple | None = None
_reported: str | None = None


def _stamp(path: Path) -> tuple[int, int]:
    st = path.stat()
    return st.st_mtime_ns, st.st_size


def _read(folder: Path) -> tuple[str, tuple[int, int], Model]:
    """The published model, or ValueError/OSError saying what is wrong with it."""
    pointer = json.loads((folder / POINTER).read_bytes())
    if not isinstance(pointer, dict):
        raise ValueError(f"{POINTER} is not an object")
    if pointer.get("schema") != ml_slot.SCHEMA:
        raise ValueError(f"unknown schema {pointer.get('schema')!r}")
    model_id, name, digest = pointer.get("model_id"), pointer.get("file"), pointer.get("sha256")
    if not isinstance(model_id, str) or not model_id.strip() or len(model_id) > 80:
        raise ValueError("model_id missing")
    if not isinstance(name, str) or not _FILE.fullmatch(name) or name == POINTER:
        raise ValueError("weights file name missing or not a plain file name")
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
        raise ValueError("sha256 missing")
    path = folder / name
    stamp = _stamp(path)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name} does not match its sha256")
    ranker = ml_slot.ranker(json.loads(data))
    if ranker is None:
        raise ValueError(f"{name} is not a {ml_slot.SCHEMA} ranker")
    return name, stamp, Model(model_id.strip(), ranker)


def _report(message: str, level: int = logging.WARNING) -> None:
    global _reported
    if message != _reported:
        _reported = message
        log.log(level, "%s", message)


def current(cfg: Config) -> Model | None:
    """The published model, or None (feature off, or nothing valid published)."""
    global _cache
    folder = cfg.ml_live_dir
    if folder is None:
        return None
    with _lock:
        try:
            stamp = _stamp(folder / POINTER)
        except OSError as e:
            _cache = None
            _report(f"ML slot off: {folder / POINTER} unreadable ({e.strerror or e})")
            return None
        hit = _cache
        if hit is not None and hit[:2] == (folder, stamp):
            try:
                if _stamp(folder / hit[2]) == hit[3]:
                    return hit[4]
            except OSError:
                pass  # read again below, which says what is wrong
        try:
            name, wstamp, model = _read(folder)
        except (OSError, ValueError) as e:
            _cache = None
            _report(f"ML slot off: {e}")
            return None
        _cache = (folder, stamp, name, wstamp, model)
        _report(f"ML slot model {model.model_id}", logging.INFO)
        return model


# --- in the account ------------------------------------------------------------------------------


def _setting(conn: sqlite3.Connection, key: str) -> int | None:
    row = conn.execute("SELECT value_json FROM settings WHERE key = ?", (key,)).fetchone()
    return None if row is None else json.loads(row[0])


def started(conn: sqlite3.Connection) -> int | None:
    return _setting(conn, STARTED_KEY)


def mark_all_started(conn: sqlite3.Connection, now: int) -> None:
    """Every slot's pick is the model's from the first recorded row it chose."""
    conn.execute(
        "INSERT OR IGNORE INTO settings (key, value_json) VALUES (?, ?)", (ALL_KEY, json.dumps(now))
    )


def record(conn: sqlite3.Connection, now: int) -> dict | None:
    """ML-linked buys per model id against the engine's Buy now buys (app-linked, not ML), placed
    since the ML slot started: offers, completed trips (cleared, every unit bought sold), after-tax
    profit of the units sold, gp per occupied slot-hour and units still held. Slot time is each
    buy's from placing to clearing (or now), plus each sell offer's that sold its units, shared by
    the units the sell offer sold. None before the first ML pick was shown. Buys placed once the
    model chose every slot (ALL_KEY) are left out: those rows carry no ML stamp."""
    start = started(conn)
    if start is None:
        return None
    until = _setting(conn, ALL_KEY)
    end = now if until is None else min(now, until - 1)
    buys = conn.execute(
        """
        SELECT o.offer_id, o.done, o.cleared_ts, l.ml_model,
               coalesce(o.cleared_ts, ?) - o.placed_ts AS slot_s
        FROM event_offers o JOIN event_offer_links l USING (offer_id)
        WHERE o.side = 'buy' AND l.status = 'app' AND l.mode = 'flip_now'
          AND o.placed_ts >= ? AND o.placed_ts <= ?
        ORDER BY o.placed_ts, o.offer_id
        """,
        (now, start, end),
    ).fetchall()
    ids = json.dumps([b["offer_id"] for b in buys])
    trips = conn.execute(
        "SELECT buy_offer_id, sell_offer_id, sum(qty), coalesce(sum(profit_gp), 0) "
        "FROM event_trips WHERE buy_offer_id IN (SELECT value FROM json_each(?)) "
        "GROUP BY buy_offer_id, sell_offer_id",
        (ids,),
    ).fetchall()
    sells = {
        offer_id: (slot_s, sold)
        for offer_id, slot_s, sold in conn.execute(
            "SELECT o.offer_id, coalesce(o.cleared_ts, ?) - coalesce(o.placed_ts, o.first_ts), "
            "(SELECT sum(t.qty) FROM event_trips t WHERE t.sell_offer_id = o.offer_id) "
            "FROM event_offers o WHERE o.offer_id IN (SELECT value FROM json_each(?))",
            (now, json.dumps(sorted({t[1] for t in trips}))),
        )
    }
    held: dict[int, int] = defaultdict(int)
    for lot in ge_events.held_lots(conn) or ():
        if lot["buy_offer_id"] is not None:
            held[lot["buy_offer_id"]] += lot["qty"]
    sold: dict[int, int] = defaultdict(int)
    gain: dict[int, int] = defaultdict(int)
    sell_s: dict[int, int] = defaultdict(int)
    for buy_id, sell_id, qty, gp in trips:
        sold[buy_id] += qty
        gain[buy_id] += gp
        slot_s, total = sells.get(sell_id, (0, 0))
        if total:
            sell_s[buy_id] += max(0, slot_s) * qty // total
    rows: dict[str | None, dict] = {}
    for b in buys:
        key = b["ml_model"]
        row = rows.setdefault(
            key,
            {"model_id": key, "offers": 0, "completed": 0, "profit_gp": 0, "slot_s": 0, "held": 0},
        )
        offer = b["offer_id"]
        row["offers"] += 1
        row["completed"] += (
            b["cleared_ts"] is not None and b["done"] > 0 and sold[offer] > 0 and not held[offer]
        )
        row["profit_gp"] += gain[offer]
        row["slot_s"] += max(0, b["slot_s"]) + sell_s[offer]
        row["held"] += held[offer]
    for row in rows.values():
        row["gp_per_slot_hour"] = profit.per_hour(row["profit_gp"], row["slot_s"])
    engine = rows.pop(None, None)
    return {
        "started": start,
        "until": until,
        "models": list(rows.values()),
        "engine": engine
        or {"model_id": None, "offers": 0, "completed": 0, "profit_gp": 0, "slot_s": 0,
            "held": 0, "gp_per_slot_hour": None},
    }  # fmt: skip
