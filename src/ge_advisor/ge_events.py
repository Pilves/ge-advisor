"""GE Bridge's event log: validated storage, the collector's read cursor, and the exact trade
ledger folded from it (event_ledger), with readers the Bridge views prefer while it is current.

The collector reads events.jsonl incrementally from the cursor stored here and sends whitelisted
fields only. Each batch is stored and the cursor moved in one transaction; the derived tables are
then advanced in a second one, so a derivation error never loses raw events (the next batch or a
rebuild catches up, and readers fall back to snapshot diffs meanwhile).
"""

import heapq
import json
import re
import sqlite3
from collections.abc import Mapping
from itertools import batched, chain
from typing import NamedTuple

from ge_advisor import allowance_events, ge_bridge, offer_ledger, reference_data
from ge_advisor.event_ledger import (
    LINK_LOOKBACK_S,
    RULES,
    VERSION,
    Changes,
    Context,
    State,
    fold,
    link_buy,
)

MAX_EVENTS = 10_000
FOLD_BATCH = 256
# The event ledger replaces snapshot diffs while the log is known complete up to at least this
# long before the latest slot snapshot (both are read in the same collector run).
LAG_S = ge_bridge.MAX_AGE
_INT32 = 2**31 - 1
_GP = 2**62
_ANCHOR = re.compile(r"[0-9a-f]{64}")
# Each PC that runs RuneLite keeps its own events.jsonl, so a browser reading one keeps its own
# position, under a random name it chose (connect.js). The SSH collector sends no name and keeps
# using the cursor row. Positions are kept in settings, the newest MAX_READERS of them.
_READER = re.compile(r"[0-9a-f]{32}")
READERS_KEY = "ge_bridge.readers"
MAX_READERS = 8
# Units the owner forgot (`forget`), kept with the account's settings because the derived ledger
# is rebuilt from the events alone: a list of {"item", "t" (ms), "qty"}.
FORGOTTEN_KEY = "ge_bridge.forgotten"
_STATES = frozenset(
    {"EMPTY", "BUYING", "BOUGHT", "SELLING", "SOLD", "CANCELLED_BUY", "CANCELLED_SELL"}
)
_OFFER = {
    "slot": (0, 7),
    "itemId": (1, _INT32),
    "price": (1, _INT32),
    "total": (1, _INT32),
    "done": (0, _INT32),
    "spent": (0, _GP),
}
_REQUIRED: dict[str, dict] = {
    "start": {},
    "login": {},
    "logout": {},
    "baseline": _OFFER,
    "placed": _OFFER,
    "cancelled": _OFFER,
    "completed": _OFFER,
    "cleared": _OFFER,
    "fill": _OFFER | {"qty": (1, _INT32), "gp": (0, _GP)},
    "collected": _OFFER
    | {
        "qty": (0, _INT32),
        "coins": (0, _GP),
        "collectedQty": (0, _INT32),
        "collectedCoins": (0, _GP),
    },
    "decant": {"doses": (1, _GP)},
}
_OFFER_FLAGS = ("offline", "unobserved")


def _int(value: object, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def check_event(event: object, now_ms: int) -> dict:
    """The event if it has exactly the whitelisted fields of its type, else ValueError."""
    if not isinstance(event, dict) or event.get("type") not in _REQUIRED:
        raise ValueError("unknown GE Bridge event")
    kind = event["type"]
    newest = now_ms + 86_400_000  # tolerate a game-PC clock running up to a day ahead
    if not _int(event.get("t"), 1_500_000_000_000, newest):
        raise ValueError("invalid GE Bridge event time")
    required = _REQUIRED[kind]
    allowed = {"t", "type"} | set(required)
    if "slot" in required:
        allowed |= {"side", "state", "since", *_OFFER_FLAGS}
        if kind == "collected":
            allowed.add("items")
        if event.get("side") not in ("buy", "sell") or event.get("state") not in _STATES:
            raise ValueError("invalid GE Bridge offer side or state")
        if "since" in event and not _int(event["since"], 1_500_000_000_000, event["t"]):
            raise ValueError("invalid GE Bridge offline bound")
        for flag in _OFFER_FLAGS:
            if flag in event and type(event[flag]) is not bool:
                raise ValueError("invalid GE Bridge event flag")
    if kind == "decant":
        allowed |= {"from", "to"}
        for side in ("from", "to"):
            _check_items(event.get(side), minimum=1)
    if kind == "collected":
        _check_items(event.get("items"), minimum=0)
    if not set(required) <= set(event) <= allowed:
        raise ValueError(f"unexpected GE Bridge {kind} fields")
    for key, (low, high) in required.items():
        if not _int(event[key], low, high):
            raise ValueError(f"invalid GE Bridge {kind} value")
    if "done" in required and event["done"] > event["total"]:
        raise ValueError("GE Bridge offer filled beyond its quantity")
    return event


def _check_items(items: object, *, minimum: int) -> None:
    if not isinstance(items, list) or not minimum <= len(items) <= 8:
        raise ValueError("invalid GE Bridge item list")
    for item in items:
        if (
            not isinstance(item, dict)
            or set(item) != {"id", "quantity"}
            or not _int(item["id"], 1, _INT32)
            or not _int(item["quantity"], 1, _GP)
        ):
            raise ValueError("invalid GE Bridge item")


def check_reader(reader: object) -> None:
    if reader is not None and not (isinstance(reader, str) and _READER.fullmatch(reader)):
        raise ValueError("invalid GE Bridge reader")


def _readers(conn: sqlite3.Connection) -> dict:
    row = conn.execute("SELECT value_json FROM settings WHERE key=?", (READERS_KEY,)).fetchone()
    return json.loads(row[0]) if row else {}


def _position(conn: sqlite3.Connection, reader: str | None) -> tuple[int, str] | None:
    """(offset, anchor) a reader continues from, None before anything was read. A named reader
    without a position of its own is offered the newest other reader's, else the cursor row's:
    if it fits this PC's files the reader carries on from there, else it reads its log from 0."""
    if reader is not None:
        readers = _readers(conn)
        own = readers.get(reader) or max(readers.values(), key=lambda r: r["at"], default=None)
        if own is not None:
            return own["offset"], own["anchor"]
    row = conn.execute("SELECT byte_offset, anchor FROM ge_bridge_event_cursor").fetchone()
    return None if row is None else (row[0], row[1])


def cursor(conn: sqlite3.Connection, reader: str | None = None) -> dict:
    """Where the collector continues: {"offset", "anchor"} (offset 0: the start of the file)."""
    check_reader(reader)
    start = _position(conn, reader)
    return (
        {"offset": 0, "anchor": ""} if start is None else {"offset": start[0], "anchor": start[1]}
    )


def save(
    conn: sqlite3.Connection,
    payload: dict,
    now: int,
    *,
    refresh_ledger=None,
    reader: str | None = None,
) -> dict:
    """Store one collector batch and move the cursor, then advance the derived ledger.

    `payload`: from/to (byte offsets the read started at and reached; to is 0 with an empty
    anchor when a rotated file was drained and the live file starts next), anchor (hash of the
    bytes before `to`), eof (the read reached the end of the live file), read_at (game-PC clock,
    ms, taken before reading), skipped (unreadable lines stepped over) and events (any outside
    the whitelist are dropped and counted with the skipped lines). The cursor
    moves only if this read started where the stored cursor points (or from 0, after the file
    was replaced), so an outdated concurrent run cannot move it back.

    Optional `base`: the cursor ({"offset", "anchor"}) the reader fetched and planned this read
    from. With it the cursor moves only while it is still that cursor. Without it a read from 0
    always moves it, and one planned from an outdated cursor (another reader moved it since) can
    jump past a rotated log's unread tail.

    `reader`: a browser's name for its own position (see `_position`). Its batches move only that
    position; coverage and the skipped-line count stay one per account, in the cursor row.
    """
    check_reader(reader)
    keys = {"from", "to", "anchor", "eof", "read_at", "skipped", "events"}
    if not isinstance(payload, dict) or set(payload) - {"base"} != keys:
        raise ValueError("invalid GE Bridge event batch")
    base = payload.get("base")
    if "base" in payload and (
        not isinstance(base, dict)
        or set(base) != {"offset", "anchor"}
        or not _int(base["offset"], 0, _GP)
        or not isinstance(base["anchor"], str)
        or not (_ANCHOR.fullmatch(base["anchor"]) if base["offset"] else base["anchor"] == "")
        or payload["from"] not in (0, base["offset"])
    ):
        raise ValueError("invalid GE Bridge event cursor")
    now_ms = now * 1000
    if (
        not _int(payload["from"], 0, _GP)
        or not _int(payload["to"], 0, _GP)
        or not _int(payload["skipped"], 0, _INT32)
        or not _int(payload["read_at"], 0, now_ms + 86_400_000)
        or type(payload["eof"]) is not bool
        or not isinstance(payload["anchor"], str)
    ):
        raise ValueError("invalid GE Bridge event cursor")
    if payload["to"] == 0:
        if payload["anchor"]:
            raise ValueError("invalid GE Bridge event cursor")
    elif not _ANCHOR.fullmatch(payload["anchor"]) or payload["to"] < payload["from"]:
        raise ValueError("invalid GE Bridge event cursor")
    events = payload["events"]
    if not isinstance(events, list) or len(events) > MAX_EVENTS:
        raise ValueError("invalid GE Bridge event list")
    rows, valid = [], []
    for event in events:
        # An event the ledger cannot read is counted and dropped, not stored: rejecting the batch
        # would re-send it every minute and stall the log behind it. Its counters still reach the
        # ledger through the offer's next event.
        try:
            check_event(event, now_ms)
        except (TypeError, ValueError):
            continue
        valid.append(event)
        rows.append(
            (
                event["t"],
                event["type"],
                event.get("slot"),
                json.dumps(event, sort_keys=True, separators=(",", ":")),
                now,
            )
        )
    dropped = len(events) - len(valid)
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        before = conn.total_changes
        conn.executemany(
            "INSERT OR IGNORE INTO ge_bridge_events (t_ms, type, slot, body, received_at) "
            "VALUES (?, ?, ?, ?, ?)",
            rows,
        )
        inserted = conn.total_changes - before
        stored = conn.execute("SELECT * FROM ge_bridge_event_cursor").fetchone()
        start = _position(conn, reader)
        if base is not None:
            moves = base == cursor(conn, reader)
        else:
            moves = start is None or payload["from"] in (0, start[0])
        if moves:
            offset, anchor = payload["to"], payload["anchor"]
            # A newly selected file with no complete line yet has no replayable identity.
            # Keep the last archive's cursor until its successor supplies a positive offset.
            if base is not None and payload["from"] == offset == 0:
                offset, anchor = base["offset"], base["anchor"]
                coverage_packet = {**payload, "from": offset, "to": offset, "anchor": anchor}
            else:
                coverage_packet = payload
            # A read that does not continue this reader's position is a break in the history.
            mine = start and {"byte_offset": start[0], "anchor": start[1]}
            allowance_events.record_cursor(conn, mine, coverage_packet, valid, dropped, now)
            # The log is complete up to the read when it reached the end of the live file, else
            # up to the newest event read (lines are in time order).
            covered = None if stored is None else stored["covered_to"]
            reached = (
                payload["read_at"]
                if payload["eof"]
                else max((event["t"] for event in valid), default=None)
            )
            if reached is not None:
                covered = max(covered or 0, reached // 1000)
            if reader is not None:
                # This reader first, so a tie on the second never evicts the one just moved.
                readers = {reader: {"offset": offset, "anchor": anchor, "at": now}}
                readers |= {k: v for k, v in _readers(conn).items() if k != reader}
                newest = sorted(readers.items(), key=lambda kv: kv[1]["at"], reverse=True)
                conn.execute(
                    "INSERT INTO settings(key, value_json) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                    (READERS_KEY, json.dumps(dict(newest[:MAX_READERS]), separators=(",", ":"))),
                )
                # The cursor row keeps the SSH collector's position: 0 if it has none yet.
                offset, anchor = (
                    (0, "") if stored is None else (stored["byte_offset"], stored["anchor"])
                )
            conn.execute(
                "INSERT INTO ge_bridge_event_cursor "
                "(id, byte_offset, anchor, covered_to, skipped_lines, updated_at) "
                "VALUES (1, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET "
                "byte_offset = excluded.byte_offset, anchor = excluded.anchor, "
                "covered_to = excluded.covered_to, "
                "skipped_lines = ge_bridge_event_cursor.skipped_lines + excluded.skipped_lines, "
                "updated_at = excluded.updated_at",
                (offset, anchor, covered, payload["skipped"] + dropped, now),
            )
    (refresh_ledger or refresh)(conn, now=now)
    position = cursor(conn, reader)
    result = {"inserted": inserted, "dropped": dropped, "offset": position["offset"]}
    if base is not None:
        result["anchor"] = position["anchor"]
    return result


# --- derived ledger -------------------------------------------------------------------------


def _context(conn: sqlite3.Connection) -> Context:
    return Context(
        exempt=reference_data.load_tax_exempt(),
        names=dict(conn.execute("SELECT item_id, name FROM items")),
    )


def _load_state(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM event_ledger_state WHERE id = 1").fetchone()


def refresh(conn: sqlite3.Connection, *, now: int | None = None) -> bool:
    """Fold stored events. With a decision clock, update attribution in the same transaction.

    A changed version or a late event rebuilds the fold and rechecks still-covered links.
    A failed attribution leaves the previous version and its links visible for a clean retry.
    """
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        rebuilt = _refresh(conn)
        if now is not None:
            _link_buys(conn, now, relink=rebuilt)
        return rebuilt


def _refresh(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT version, last_event_id, last_t_ms, "
        "coalesce(json_extract(state_json, '$.rules'), 0) AS rules "
        "FROM event_ledger_state WHERE id=1"
    ).fetchone()
    if row is None or (row["version"], row["rules"]) != (VERSION, RULES):
        _rebuild(conn)
        return True
    new = conn.execute(
        "SELECT event_id, t_ms, body FROM ge_bridge_events WHERE event_id > ? "
        "ORDER BY t_ms, event_id",
        (row["last_event_id"],),
    )
    first = new.fetchone()
    if first is None:
        return False
    if first["t_ms"] < row["last_t_ms"]:
        _rebuild(conn)
        return True
    state = State.from_dict(json.loads(_load_state(conn)["state_json"]))
    _fold_rows(conn, state, chain((first,), new))
    return False


def rebuild(conn: sqlite3.Connection) -> None:
    """Derive every offer, fill, trip and lot again from the stored events."""
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        _rebuild(conn)


def _rebuild(conn: sqlite3.Connection) -> None:
    for table in (
        "event_decant_lots",
        "event_trips",
        "event_fills",
        "event_offers",
        "event_ledger_state",
    ):
        conn.execute(f"DELETE FROM {table}")
    state = State()
    events = conn.execute(
        "SELECT event_id, t_ms, body FROM ge_bridge_events ORDER BY t_ms, event_id"
    )
    forgets = (
        {
            "event_id": None,
            "t_ms": f["t"],
            "body": json.dumps(
                {"type": "forget", "t": f["t"], "itemId": f["item"], "qty": f["qty"]}
            ),
        }
        for f in _forgotten(conn)
    )
    # A forget is stamped 1 ms after the newest event it saw (`forget`), and goes before the events
    # of its own millisecond (merge keeps the first input first). Those arrived after it, so a
    # later incremental fold puts them after it too; earlier ones trigger this rebuild.
    _fold_rows(conn, state, heapq.merge(forgets, events, key=lambda r: r["t_ms"]))


def _forgotten(conn: sqlite3.Connection) -> list[dict]:
    row = conn.execute("SELECT value_json FROM settings WHERE key=?", (FORGOTTEN_KEY,)).fetchone()
    return sorted(json.loads(row[0]), key=lambda f: f["t"]) if row else []


def forget(conn: sqlite3.Connection, units: Mapping[int, int]) -> None:
    """Forget `units` (item id -> count) the owner says are gone, just after the newest folded
    event (what the page showed), and rebuild so the ledger drops them (event_ledger._forget).
    Every later rebuild drops them again. ValueError while the ledger is not folded in this
    version. Inside a caller's transaction (one that read `units`) it joins it."""
    if conn.in_transaction:
        return _forget(conn, units)
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        _forget(conn, units)


def forgotten(conn: sqlite3.Connection) -> list[dict]:
    """The owner's forgets, newest first: item_id, t_ms (its key with item_id), dropped (units the
    ledger dropped for it, fewer than asked if fewer were left) and cost_gp (their known cost)."""
    entries = _forgotten(conn)
    if not entries:
        return []
    row = _load_state(conn)
    pieces = (
        json.loads(row["state_json"]).get("forgotten", [])
        if row is not None and row["version"] == VERSION
        else []
    )
    out = []
    for f in entries:
        mine = [p for p in pieces if p["item_id"] == f["item"] and p["t"] == f["t"]]
        out.append(
            {
                "item_id": f["item"],
                "t_ms": f["t"],
                "dropped": sum(p["qty"] for p in mine),
                "cost_gp": sum(p["cost"] for p in mine if p["cost"] is not None),
            }
        )
    return sorted(out, key=lambda r: -r["t_ms"])


def unforget(conn: sqlite3.Connection, item_id: int, t_ms: int) -> bool:
    """Undo one forget (`forgotten`'s item_id and t_ms) and rebuild, so its units are unsold stock
    again at their cost. False if there was no such forget."""
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        entries = _forgotten(conn)
        kept = [f for f in entries if (f["item"], f["t"]) != (item_id, t_ms)]
        if len(kept) == len(entries):
            return False
        conn.execute(
            "UPDATE settings SET value_json = ? WHERE key = ?",
            (json.dumps(kept, separators=(",", ":")), FORGOTTEN_KEY),
        )
        _rebuild(conn)
        return True


def _forget(conn: sqlite3.Connection, units: Mapping[int, int]) -> None:
    row = _load_state(conn)
    if row is None or row["version"] != VERSION:
        raise ValueError("the event ledger is not current")
    # Folded forgets count in last_t_ms too, so each is later than all before it: (item, t) is a
    # unique key (`unforget`).
    t = row["last_t_ms"] + 1
    added = [{"item": i, "t": t, "qty": n} for i, n in sorted(units.items())]
    conn.execute(
        "INSERT INTO settings(key, value_json) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
        (FORGOTTEN_KEY, json.dumps(_forgotten(conn) + added, separators=(",", ":"))),
    )
    _rebuild(conn)


def _fold_rows(conn, state, events):
    # A backlog or version change can replay the account's entire event log. Flush derived rows
    # in bounded batches in the same transaction; write the continuing state only once at the end.
    ctx = _context(conn)
    for batch in batched(events, FOLD_BATCH):
        decoded = ((r["event_id"], json.loads(r["body"])) for r in batch)
        _write_changes(conn, fold(state, decoded, ctx))
    conn.execute(
        "INSERT INTO event_ledger_state (id, version, last_event_id, last_t_ms, state_json) "
        "VALUES (1, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET version = excluded.version, "
        "last_event_id = excluded.last_event_id, last_t_ms = excluded.last_t_ms, "
        "state_json = excluded.state_json",
        (VERSION, state.last_event_id, state.last_t, json.dumps(state.to_dict())),
    )


def _write_changes(conn: sqlite3.Connection, changes: Changes) -> None:
    offer_columns = (
        "offer_id, slot, side, item_id, price, total, placed_ts, first_ts, done, spent, "
        "done_before, spent_before, ended, ended_ts, cleared_ts, unobserved, opening"
    )
    names = offer_columns.split(", ")
    updates = ", ".join(f"{name} = excluded.{name}" for name in names[1:])
    conn.executemany(
        f"INSERT INTO event_offers ({offer_columns}) VALUES ({', '.join('?' * len(names))}) "
        f"ON CONFLICT(offer_id) DO UPDATE SET {updates}",
        [tuple(row[name] for name in names) for row in changes.offers.values()],
    )
    _insert(conn, "event_fills", changes.fills)
    _insert(conn, "event_trips", changes.trips)
    _insert(conn, "event_decant_lots", changes.decants)


def _insert(conn: sqlite3.Connection, table: str, rows: list[dict]) -> None:
    if rows:
        names = list(rows[0])
        conn.executemany(
            f"INSERT INTO {table} ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
            [tuple(row[name] for name in names) for row in rows],
        )


def link_buys(conn: sqlite3.Connection, now: int, *, relink: bool = False) -> int:
    """Link every placed buy offer not linked yet to the recommendation shown when it was placed
    (event_ledger.link_buy) and return how many were written. Links are written once: the first
    run after the migration backfills the offers already in the ledger, later runs link new buys.

    Exposures are known complete from the first one still stored, and at most for the retention
    period before `now` (older unlinked ones are pruned). With `relink` (the ledger was just
    rebuilt, possibly under a new rule), links whose whole look-back window those exposures still
    cover are rechecked. Captured forecasts stay with their original card, and experiment
    eligibility follows the available exposures. Older links stay as written."""
    if conn.in_transaction:
        return _link_buys(conn, now, relink=relink)
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        return _link_buys(conn, now, relink=relink)


_BUY_LINKS = """
    SELECT o.offer_id AS buy_offer_id, o.item_id, o.price, o.placed_ts,
           CASE WHEN g.t_ms < (g.received_at + 1) * 1000
                THEN min(g.t_ms, g.received_at * 1000) END AS forecast_cutoff_ms, l.*
    FROM {sources}
    LEFT JOIN event_offer_links l ON o.offer_id = l.offer_id
    WHERE o.side = 'buy' AND o.placed_ts IS NOT NULL
"""


def _link_buys(conn: sqlite3.Connection, now: int, *, relink: bool) -> int:
    pending = conn.execute(
        _BUY_LINKS.format(sources="event_offers o JOIN ge_bridge_events g ON g.event_id=o.offer_id")
        + " AND (l.offer_id IS NULL OR (? AND o.placed_ts - ? >= ?)) ORDER BY o.offer_id",
        (relink, LINK_LOOKBACK_S, now - offer_ledger.RECOMMENDATION_RETENTION_S),
    ).fetchall()
    return _write_buy_links(conn, now, pending)


def reconcile_sampled_buys(
    conn: sqlite3.Connection,
    inserted: set[tuple[int, int]],
    shown_ts: int,
    handoff_ms: int,
    written_ms: int,
) -> int:
    """An offer writer can win the lock after a real response was sent. Check only placements
    for this response's sampled items already linked during that handoff-to-write interval.
    The caller holds the account's write transaction. The raw event-time index bounds the query.
    """
    pending = conn.execute(
        _BUY_LINKS.format(
            sources=(
                "ge_bridge_events g INDEXED BY ge_bridge_events_time "
                "CROSS JOIN event_offers o ON o.offer_id=g.event_id"
            )
        )
        + """
        AND g.t_ms > :sent AND g.t_ms <= :written AND g.type='placed'
        AND g.received_at BETWEEN :sent / 1000 AND :written / 1000
        AND l.linked_at BETWEEN :sent / 1000 AND :written / 1000
        AND o.item_id IN (SELECT value FROM json_each(:items))
        AND (l.rec_id IS NULL OR l.forecast_json IS NOT NULL OR l.shown_rec_id IS NULL
             OR l.shown_json ->> '$.recorded_at_ms' IS NOT NULL)
        """,
        {
            "sent": handoff_ms,
            "written": written_ms,
            "items": json.dumps(sorted({item for item, _ in inserted})),
        },
    ).fetchall()
    keys = {(rec_id, shown_ts) for _, rec_id in inserted}
    return _write_buy_links(conn, written_ms // 1000, pending, raced_keys=keys)


def _write_buy_links(
    conn: sqlite3.Connection,
    now: int,
    pending: list[sqlite3.Row],
    *,
    raced_keys: set[tuple[int, int]] | None = None,
) -> int:
    if not pending:
        return 0
    first_ms = conn.execute(
        f"SELECT min({offer_ledger.EXPOSURE_TIME_MS}) FROM recommendation_exposures e "
        "JOIN screener_recommendations r USING (rec_id) WHERE r.record_only IS NULL"
    ).fetchone()[0]
    covered_from = (
        max(now - offer_ledger.RECOMMENDATION_RETENTION_S, (first_ms + 999) // 1000)
        if first_ms is not None
        else None
    )
    forecast_fields = (
        "status",
        "rec_id",
        "mode",
        "shown_ts",
        "rec_bid",
        "rec_ask",
        "rec_qty",
        "expected_sold_qty",
        "forecast_json",
        "liquidity_tier",
        "shadow_a8",
        "shadow_a8_version",
        "shadow_fill5",
        "shadow_fill5_version",
        "ml_model",
    )
    fields = (*forecast_fields, "bid_arm", "bid_ref", "bid_test", "shown_rec_id", "shown_json")
    rows = []
    for offer in pending:
        if (
            raced_keys is None
            and offer["offer_id"] is not None
            and (covered_from is None or offer["placed_ts"] - LINK_LOOKBACK_S < covered_from)
        ):
            continue  # the ordinary refold cannot verify an existing link outside coverage
        # The game clock is on the player's machine. If it is provably ahead of even the
        # end of the server receipt second, initial placement time cannot be aligned with a
        # response. Legacy rows retain their matching rule; an unmatched buy is unclassified.
        coverage = covered_from if offer["forecast_cutoff_ms"] is not None else None
        shown = conn.execute(
            f"""
            SELECT r.rec_id, r.mode, e.shown_ts, r.item_id, r.rec_buy_price, r.rec_sell_price,
                   r.rec_qty, e.forecast_json ->> '$.expected_sold_qty' AS expected_sold_qty,
                   r.liquidity_tier, r.bid_arm, r.bid_ref,
                   r.shadow_a8, r.shadow_a8_version, r.shadow_fill5, r.shadow_fill5_version,
                   r.ml_model, r.record_only, e.forecast_json,
                   {offer_ledger.EXPOSURE_TIME_MS} AS served_ms
            FROM recommendation_exposures e JOIN screener_recommendations r USING (rec_id)
            WHERE e.shown_ts <= :placed AND {offer_ledger.EXPOSURE_TIME_MS} >= :start * 1000
              AND r.item_id = :item
              AND {offer_ledger.EXPOSURE_BEFORE_OFFER}
            """,
            {
                "forecast_cutoff_ms": offer["forecast_cutoff_ms"],
                "start": offer["placed_ts"] - LINK_LOOKBACK_S,
                "placed": offer["placed_ts"],
                "item": offer["item_id"],
            },
        ).fetchall()
        placed = (offer["item_id"], offer["price"], offer["placed_ts"])
        canonical = [row for row in shown if row["record_only"] is None]
        link = link_buy(*placed, canonical, coverage)
        across_panels = link_buy(*placed, shown, coverage)
        write_detail = offer["shown_rec_id"] is None
        if raced_keys is not None:
            # Each source must itself be a newly inserted winning sample. A previously
            # captured source can be displaced only by a strictly later confirmed response.
            replace_canonical = _won_race(link, offer["rec_id"], offer["forecast_json"], raced_keys)
            write_detail = _won_race(
                across_panels, offer["shown_rec_id"], offer["shown_json"], raced_keys
            )
            if not (replace_canonical or write_detail):
                continue
            if not replace_canonical:
                link = {
                    field: offer[field]
                    for field in (*forecast_fields, "bid_arm", "bid_ref", "bid_test")
                }
        elif offer["rec_id"] is not None:
            # Keep the forecast with its original recommendation. A newly discovered exposure
            # can change experiment eligibility, but cannot supply an older card's missing field.
            same_card = link.get("rec_id") == offer["rec_id"]
            same_sample = (
                same_card
                and link.get("shown_ts") == offer["shown_ts"]
                and link.get("forecast_json")
            )
            for field in forecast_fields:
                if (
                    offer[field] is not None
                    or not same_card
                    or (field in ("expected_sold_qty", "forecast_json") and not same_sample)
                ):
                    link[field] = offer[field]
            if link.get("ml_model") is not None:
                # A buy kept on its ML card stays outside the bid placement test (DECISIONS 182).
                link |= {"bid_arm": None, "bid_ref": None, "bid_test": None}
        if write_detail:
            link |= _shown_link(across_panels)
        else:  # kept with the row it was first linked to, like the forecast above
            link |= {"shown_rec_id": offer["shown_rec_id"], "shown_json": offer["shown_json"]}
        values = tuple(link.get(field) for field in fields)
        if values != tuple(offer[field] for field in fields):
            rows.append((offer["buy_offer_id"], *values, now))
    columns = ("offer_id", *fields, "linked_at")
    updates = ", ".join(f"{name}=excluded.{name}" for name in columns[1:])
    conn.executemany(
        f"INSERT INTO event_offer_links ({', '.join(columns)}) "
        f"VALUES ({', '.join('?' * len(columns))}) ON CONFLICT(offer_id) DO UPDATE SET {updates}",
        rows,
    )
    return len(rows)


def _won_race(
    seen: dict, previous_id: int | None, previous: str | None, keys: set[tuple[int, int]]
) -> bool:
    if (seen.get("rec_id"), seen.get("shown_ts")) not in keys:
        return False
    if previous_id is None:
        return True
    previous_ms = json.loads(previous).get("recorded_at_ms") if previous else None
    return (
        previous_ms is not None
        and json.loads(seen["forecast_json"])["recorded_at_ms"] > previous_ms
    )


def _shown_link(seen: dict) -> dict:
    """Freeze the exact exposure chosen across all panels, including record-only rows."""
    if seen["status"] != "app":
        return {"shown_rec_id": None, "shown_json": None}
    sample = seen.get("forecast_json")
    record = json.loads(sample) if sample is not None else {"forecast_source": "uncaptured"}
    record |= {
        "mode": seen["mode"],
        "shown_ts": seen["shown_ts"],
        "bid": seen["rec_bid"],
        "ask": seen["rec_ask"],
        "qty": seen["rec_qty"],
    }
    return {"shown_rec_id": seen["rec_id"], "shown_json": json.dumps(record, separators=(",", ":"))}


# --- readers --------------------------------------------------------------------------------


class UnconfirmedBuys(NamedTuple):
    items: set[int]
    slots: set[int]
    changed: set[int]
    waiting: bool


def buy_changed_since(conn: sqlite3.Connection, saved_at: int, now: int) -> bool:
    """A known buy mutation on or after the account board used for a cached plan."""
    return (
        conn.execute(
            "SELECT 1 FROM ge_bridge_events WHERE t_ms>=? AND received_at<=? "
            "AND json_extract(body,'$.side')='buy' LIMIT 1",
            (saved_at * 1000, now),
        ).fetchone()
        is not None
    )


def unconfirmed_buys(conn: sqlite3.Connection, snapshot: dict | None, now: int) -> UnconfirmedBuys:
    """Buy placements newer than the purse or their last observed slot, by the plugin clock.

    A placement commits the entire escrow. Its cancellation, completion or collection cannot
    establish the new purse total. A newer purse and partial board can fund the slots actually seen
    free. A same-second sighting cannot establish order against a millisecond event.
    """
    if snapshot is None:
        return UnconfirmedBuys(set(), set(), set(), False)
    pocket = snapshot["saved_at"]
    if not snapshot["inventory_loaded"] or not snapshot["logged_in"]:
        row = conn.execute(
            "SELECT max(ts) FROM cash_series WHERE inventory_cash IS NOT NULL AND ts<=?", (pocket,)
        ).fetchone()
        last = conn.execute(
            "SELECT value_json FROM settings WHERE key=?", (ge_bridge.LAST_PURSE_KEY,)
        ).fetchone()
        pocket = max(row[0] or 0, int(last[0]) if last and int(last[0]) <= pocket else 0)
    sighted = dict(conn.execute("SELECT slot,source_at FROM ge_bridge_buy_slots"))
    since = min(pocket, min(sighted.values())) if len(sighted) == 8 else 0
    items, slots, changed = set(), set(), set()
    waiting = False
    events = conn.execute(
        "SELECT g.slot,g.t_ms,json_extract(g.body,'$.itemId'),g.type,o.ended_ts,o.cleared_ts,"
        "o.offer_id IS NULL AND g.event_id<="
        "(SELECT last_event_id FROM event_ledger_state WHERE id=1) "
        "FROM ge_bridge_events g LEFT JOIN event_offers o ON o.offer_id=g.event_id "
        "WHERE g.t_ms>=? AND g.type IN "
        "('placed','fill','completed','cancelled','collected','cleared') "
        "AND json_extract(g.body,'$.side')='buy' "
        "AND g.received_at<=?",
        (since * 1000, now),
    )
    for slot, ms, item, kind, ended, cleared, merged in events:
        ts = ms // 1000
        newer_slot = ts >= sighted.get(slot, 0)
        if newer_slot:
            changed.add(slot)
        # A folded "placed" without an order row is another PC's sighting of an order that has
        # its own row, under the event that placed it.
        if kind != "placed" or merged:
            continue
        waiting |= ts >= pocket
        if newer_slot:
            slots.add(slot)
            if ts >= pocket or (ended is None and cleared is None):
                items.add(item)
    if slots and not any(s["seen"] for s in snapshot["slots"] if snapshot["ge_loaded"]):
        waiting = True
    return UnconfirmedBuys(items, slots, changed, waiting)


def active(conn: sqlite3.Connection) -> bool:
    """Whether the event ledger is complete and current enough to replace snapshot diffs: every
    stored event is folded in this version, and the log is known complete up to LAG_S before the
    latest slot snapshot."""
    state = conn.execute(
        "SELECT version, last_event_id FROM event_ledger_state WHERE id = 1"
    ).fetchone()
    newest = conn.execute("SELECT max(event_id) FROM ge_bridge_events").fetchone()[0]
    if state is None or newest is None or tuple(state) != (VERSION, newest):
        return False
    covered = conn.execute("SELECT covered_to FROM ge_bridge_event_cursor").fetchone()
    if covered is None or covered[0] is None:
        return False
    snapshot = conn.execute("SELECT saved_at FROM ge_bridge_snapshot WHERE id = 1").fetchone()
    return snapshot is None or covered[0] >= snapshot[0] - LAG_S


def legacy_collections(
    conn: sqlite3.Connection, slots: list[dict], at: int
) -> dict[int, tuple[int, int]]:
    """Cumulative (items, coins) at a legacy snapshot, only for identified, covered offers.

    The collector truncates the snapshot time to seconds. An event later in that same second
    makes its relation to the snapshot ambiguous. New collectors include both counters directly.
    """
    need = [s for s in slots if s["state"] != "EMPTY" and "collected_gp" not in s]
    if not need or not active(conn):
        return {}
    cursor = conn.execute("SELECT covered_to, skipped_lines FROM ge_bridge_event_cursor").fetchone()
    if cursor["covered_to"] < at + 1 or cursor["skipped_lines"]:
        return {}
    found = {}
    for slot in need:
        idx = slot["slot"]
        # The latest event must agree with this actual snapshot, including both fill counters.
        row = conn.execute(
            "SELECT t_ms, body FROM ge_bridge_events WHERE slot = ? AND t_ms < ? "
            "ORDER BY t_ms DESC, event_id DESC LIMIT 1",
            (idx, (at + 1) * 1000),
        ).fetchone()
        if row is None or row["t_ms"] > at * 1000:
            continue
        e = json.loads(row["body"])
        if e["type"] == "cleared" or (
            e["itemId"],
            e["price"],
            e["total"],
            e["done"],
            e["spent"],
            e["state"],
        ) != (
            slot["item_id"],
            slot["price"],
            slot["qty"],
            slot["filled"],
            slot["spent"],
            slot["state"],
        ):
            continue
        offer = conn.execute(
            "SELECT g.t_ms, o.offer_id, o.placed_ts FROM event_offers o JOIN ge_bridge_events g "
            "ON g.event_id = o.offer_id WHERE o.slot = ? AND o.first_ts <= ? "
            "AND (o.cleared_ts IS NULL OR o.cleared_ts >= ?) ORDER BY g.t_ms DESC, "
            "o.offer_id DESC LIMIT 1",
            (idx, at, at),
        ).fetchone()
        if offer is None or offer["placed_ts"] is None:
            continue
        last = conn.execute(
            "SELECT body FROM ge_bridge_events WHERE slot = ? AND type = 'collected' "
            "AND (t_ms, event_id) >= (?, ?) AND t_ms <= ? "
            "ORDER BY t_ms DESC, event_id DESC LIMIT 1",
            (idx, offer["t_ms"], offer["offer_id"], at * 1000),
        ).fetchone()
        if last is None:
            found[idx] = (0, 0)
            continue
        c = json.loads(last[0])
        counters = (c["collectedQty"], c["collectedCoins"])
        if (
            c["qty"] <= counters[0]
            and c["coins"] <= counters[1]
            and ge_bridge.plausible_collections(
                c["state"], c["price"], c["total"], c["done"], c["spent"], *counters
            )
        ):
            found[idx] = counters
    return found


def open_lots(conn: sqlite3.Connection) -> dict[int, list[tuple]] | None:
    """Unsold lots per item, oldest first, as (lot_id, qty, cost_gp or None, bought_ts,
    buy_offer_id or None); None while the event ledger is not active."""
    if not active(conn):
        return None
    state = State.from_dict(json.loads(_load_state(conn)["state_json"]))
    return {
        item_id: [
            (lot["id"], lot["qty"], lot["cost"], lot["t"] // 1000, lot.get("offer")) for lot in lots
        ]
        for item_id, lots in state.lots.items()
        if lots
    }


def held_lots(conn: sqlite3.Connection) -> list[dict] | None:
    """Unsold lots in the stored fold state, whether or not the log is current: item_id, qty,
    cost_gp (None: unknown), bought_ts and buy_offer_id (None for decanted stock of unknown
    origin). None until the ledger has been folded in this version."""
    row = _load_state(conn)
    if row is None or row["version"] != VERSION:
        return None
    state = State.from_dict(json.loads(row["state_json"]))
    return [
        {
            "item_id": item_id,
            "qty": lot["qty"],
            "cost_gp": lot["cost"],
            "bought_ts": lot["t"] // 1000,
            "buy_offer_id": lot["offer"],
        }
        for item_id, lots in state.lots.items()
        for lot in lots
    ]


def trip_rows(conn: sqlite3.Connection, start: int, end: int) -> list[dict]:
    """Sold units paired with a logged buy, sold in (start, end], in the shape of
    bridge_views.flip_profit's snapshot pairs (offer ids stand in for lifecycle ids)."""
    return [
        dict(row)
        for row in conn.execute(
            """
            SELECT item_id, qty AS quantity, cost_gp AS buy_cost_gp,
                   gross_gp AS sell_gross_gp, tax_gp AS sell_tax_gp,
                   profit_gp AS realised_profit_gp, sold_ts,
                   sell_offer_id AS sell_lifecycle, buy_offer_id AS buy_lifecycle,
                   coalesce(buy_placed_ts, bought_ts) AS buy_opened_ts
            FROM event_trips
            WHERE lot_id IS NOT NULL AND sold_ts > ? AND sold_ts <= ?
            ORDER BY sold_ts, sell_fill_id, seq
            """,
            (start, end),
        )
    ]


def liquidations(conn: sqlite3.Connection, start: int, end: int) -> dict:
    """Sold units with no logged buy, sold in (start, end]: units, net_proceeds_gp after tax (of
    those with known gp) and unknown_units."""
    row = conn.execute(
        """
        SELECT coalesce(sum(qty), 0), coalesce(sum(gross_gp - tax_gp), 0),
               coalesce(sum(CASE WHEN gross_gp IS NULL THEN qty END), 0)
        FROM event_trips WHERE lot_id IS NULL AND sold_ts > ? AND sold_ts <= ?
        """,
        (start, end),
    ).fetchone()
    return {"units": row[0], "net_proceeds_gp": row[1], "unknown_units": row[2]}
