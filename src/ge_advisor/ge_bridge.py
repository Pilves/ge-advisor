"""A redacted GE Bridge observation, separate from the trade ledger."""

import contextlib
import json
import sqlite3

from ge_advisor import bank_snapshot, observed_buys, offer_ledger

STATES = {"EMPTY", "BUYING", "BOUGHT", "SELLING", "SOLD", "CANCELLED_BUY", "CANCELLED_SELL"}
MAX_AGE = 180
# The game PC's clock may run ahead of the server's: bench's ran 2 s ahead and drifting on
# 2026-11-19 (its time service stopped). Its times count as current up to this far ahead, else a
# snapshot streamed within a second of being written would read as not yet fresh.
CLOCK_AHEAD_S = 60
BANK_CASH_MAX_AGE = 3600
CASH_SERIES_RETENTION_S = 30 * 86400  # cash_series rows kept (r68 R3)
LAST_PURSE_KEY = "ge_bridge.last_loaded_purse"
INVENTORY_SLOTS = 28
MAX_ITEM_NAME = 100
MAX_STACK = 2**31 - 1  # the game's stack limit


def plausible_collections(
    state: str, price: int, qty: int, filled: int, spent: int, collected_qty: int, collected_gp: int
) -> bool:
    """Whether this slot could already have returned the reported units and coins.

    An active buy can return bought units and price improvements. Its unfilled escrow is
    available only after cancellation. A sell can return coins, and unsold units after cancellation.
    """
    if price <= 0 or (not filled and spent):
        return False
    if state in observed_buys.BUY_STATES:
        reserved = price * (qty if state == "CANCELLED_BUY" else filled)
        return (
            spent <= price * filled and collected_qty <= filled and collected_gp <= reserved - spent
        )
    returned = qty - filled if state == "CANCELLED_SELL" else 0
    return spent >= price * filled and collected_qty <= returned and collected_gp <= spent


def save(conn: sqlite3.Connection, payload: dict, now: int, *, cfg=None) -> None:
    """Accept one snapshot. `cfg` lets the offer ledger record new offers' liquidity tiers."""
    if type(now) is not int or not 0 <= now <= 2**63 - 1 - observed_buys.WINDOW:
        raise ValueError("invalid GE Bridge detection time")
    keys = {
        "saved_at",
        "logged_in",
        "bank_seen",
        "bank_loaded",
        "inventory_loaded",
        "ge_loaded",
        "bank_cash",
        "inventory_cash",
        "slots",
    }
    # `inventory` is optional so forwarders that send only cash keep working, and so is `bank`: the
    # banked items GE Bridge last saw, kept as the account's bank snapshot, not with the slots.
    if not isinstance(payload, dict) or set(payload) - {"inventory", "bank"} != keys:
        raise ValueError("invalid GE Bridge snapshot")
    bank = payload.get("bank")
    payload = {key: value for key, value in payload.items() if key != "bank"}
    if "inventory" in payload:
        _check_inventory(payload["inventory"])
    for key in ("logged_in", "bank_loaded", "inventory_loaded", "ge_loaded"):
        if type(payload[key]) is not bool:
            raise ValueError("invalid GE Bridge status")
    for key in ("saved_at", "bank_seen", "bank_cash", "inventory_cash"):
        if type(payload[key]) is not int or not 0 <= payload[key] <= 2**63 - 1:
            raise ValueError("invalid GE Bridge value")
    if payload["saved_at"] > now + CLOCK_AHEAD_S or payload["bank_seen"] > now + CLOCK_AHEAD_S:
        raise ValueError("future GE Bridge timestamp")
    if payload["saved_at"] > 2**63 - 1 - observed_buys.WINDOW:
        raise ValueError("invalid GE Bridge observation time")
    slots = payload["slots"]
    if not isinstance(slots, list) or len(slots) != 8:
        raise ValueError("expected eight GE slots")
    seen = set()
    for s in slots:
        if not isinstance(s, dict) or set(s) - {"collected_qty", "collected_gp"} != {
            "slot",
            "state",
            "item_id",
            "price",
            "qty",
            "filled",
            "spent",
            "seen",
        }:
            raise ValueError("invalid GE slot")
        if ("collected_qty" in s) != ("collected_gp" in s) or any(
            key in s and (type(s[key]) is not int or not 0 <= s[key] <= maximum)
            for key, maximum in (("collected_qty", MAX_STACK), ("collected_gp", 2**62))
        ):
            raise ValueError("invalid GE collection counters")
        if (
            type(s["seen"]) is not bool
            or not isinstance(s["state"], str)
            or s["state"] not in STATES
        ):
            raise ValueError("invalid GE slot state")
        for key in ("slot", "item_id", "price", "qty", "filled", "spent"):
            if type(s[key]) is not int or not 0 <= s[key] <= 2**63 - 1:
                raise ValueError("invalid GE slot value")
        # Game values are 32-bit; bounding them keeps every price x quantity product inside
        # SQLite's 64-bit integers, so an absurd payload is a 422 and never an overflow.
        if max(s["price"], s["qty"]) > 2**31 - 1 or s["spent"] > 2**62:
            raise ValueError("invalid GE slot value")
        if s["slot"] > 7 or s["slot"] in seen or s["filled"] > s["qty"]:
            raise ValueError("invalid GE slot quantity")
        if s["state"] != "EMPTY" and (not s["item_id"] or not s["qty"]):
            raise ValueError("missing GE offer")
        seen.add(s["slot"])
    # Slot ordering has no meaning; canonicalize it before checking same-second replays.
    data = payload | {"slots": sorted((dict(s) for s in slots), key=lambda slot: slot["slot"])}
    serialized = json.dumps(data, sort_keys=True)
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        prior = conn.execute("SELECT * FROM ge_bridge_snapshot WHERE id=1").fetchone()
        if prior:
            if payload["saved_at"] < prior["saved_at"]:
                raise ValueError("older GE Bridge snapshot; waiting for a newer observation")
            old = json.loads(prior["data_json"])
            old["slots"] = sorted(old["slots"], key=lambda slot: slot["slot"])
            if payload["saved_at"] == prior["saved_at"]:
                for before, current in zip(old["slots"], data["slots"], strict=True):
                    for key in ("collected_qty", "collected_gp"):
                        if key in current and key not in before:
                            before[key] = current[key]
                        elif key in before and key not in current:
                            current[key] = before[key]
                if old != data:
                    raise ValueError(
                        "conflicting same-second GE Bridge snapshot; wait for a newer one"
                    )
                serialized = json.dumps(data, sort_keys=True)
            if (
                old["logged_in"]
                and old["inventory_loaded"]
                and not (data["logged_in"] and data["inventory_loaded"])
            ):
                # cash_series records value changes. A confirmed, unchanged purse can be newer
                # than a purchase; retain its last actual sighting when the wallet goes offline.
                conn.execute(
                    "INSERT INTO settings(key,value_json) VALUES (?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                    (LAST_PURSE_KEY, str(prior["saved_at"])),
                )
            # Preserve a pre-upgrade positive observation before its first replacement becomes
            # EMPTY. Its original server detection time, not this request, starts its cooldown.
            if not conn.execute("SELECT 1 FROM ge_bridge_buy_slots LIMIT 1").fetchone():
                observed_buys.record(conn, old, detected_at=prior["checked_at"], max_gap=MAX_AGE)
        if prior is None or payload["saved_at"] > prior["saved_at"]:
            offer_ledger.process_snapshot(
                conn, data, current_ts=payload["saved_at"], received_at=now, cfg=cfg
            )
            observed_buys.record(conn, data, detected_at=now, max_gap=MAX_AGE)
            _record_cash(conn, payload)
        conn.execute(
            "INSERT INTO ge_bridge_snapshot VALUES (1, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET saved_at=excluded.saved_at, "
            "checked_at=excluded.checked_at, data_json=excluded.data_json "
            "WHERE excluded.saved_at >= ge_bridge_snapshot.saved_at",
            (payload["saved_at"], now, serialized),
        )
    if bank is not None and payload["bank_loaded"] and payload["bank_seen"]:
        # A bank list the bank snapshot rejects never holds back the slots saved above.
        with contextlib.suppress(ValueError):
            bank_snapshot.save(conn, {"saved_at": payload["bank_seen"], "items": bank}, now)


def _record_cash(conn: sqlite3.Connection, payload: dict) -> None:
    """The save's cash into cash_series (r68 R3, for the record only) when it differs from the
    newest row: coins carried (NULL while logged out or not loaded) and in the bank (NULL when the
    bank was not loaded). Rows over CASH_SERIES_RETENTION_S older than this save are pruned."""
    ts = payload["saved_at"]
    carried = (
        payload["inventory_cash"] if payload["logged_in"] and payload["inventory_loaded"] else None
    )
    banked = payload["bank_cash"] if payload["bank_loaded"] and payload["bank_seen"] else None
    last = conn.execute(
        "SELECT inventory_cash, bank_cash FROM cash_series ORDER BY ts DESC LIMIT 1"
    ).fetchone()
    if last is None or tuple(last) != (carried, banked):
        conn.execute("INSERT OR IGNORE INTO cash_series VALUES (?, ?, ?)", (ts, carried, banked))
    cutoff = ts - CASH_SERIES_RETENTION_S
    if conn.execute("SELECT 1 FROM cash_series WHERE ts < ? LIMIT 1", (cutoff,)).fetchone():
        conn.execute("DELETE FROM cash_series WHERE ts < ?", (cutoff,))


def _check_inventory(items: object) -> None:
    """Carried items: at most one entry per inventory slot, one per item id, positive stacks.

    `name` (the game's item name) is optional so older forwarders keep working; it is what lets a
    noted stack be matched to its item.
    """
    if not isinstance(items, list) or len(items) > INVENTORY_SLOTS:
        raise ValueError("invalid GE Bridge inventory")
    ids = set()
    for item in items:
        if not isinstance(item, dict) or set(item) - {"name"} != {"item_id", "qty"}:
            raise ValueError("invalid GE Bridge inventory item")
        if any(
            type(item[key]) is not int or not 0 < item[key] <= MAX_STACK
            for key in ("item_id", "qty")
        ):
            raise ValueError("invalid GE Bridge inventory value")
        name = item.get("name", "")
        if not isinstance(name, str) or len(name) > MAX_ITEM_NAME:
            raise ValueError("invalid GE Bridge inventory name")
        if item["item_id"] in ids:
            raise ValueError("duplicate GE Bridge inventory item")
        ids.add(item["item_id"])


def buy_observations(conn: sqlite3.Connection, now: int) -> list[dict]:
    """Persistent conservative usage, including after collection, disconnect or restart."""
    return observed_buys.active(conn, now)


def times_current(saved_at: int, checked_at: int, now: int) -> bool:
    return -CLOCK_AHEAD_S <= now - saved_at <= MAX_AGE and 0 <= now - checked_at <= MAX_AGE


def load(conn: sqlite3.Connection, now: int) -> dict | None:
    row = conn.execute("SELECT * FROM ge_bridge_snapshot WHERE id=1").fetchone()
    if row is None:
        return None
    data = json.loads(row["data_json"])
    data["checked_at"] = row["checked_at"]
    data["fresh"] = data["logged_in"] and times_current(data["saved_at"], row["checked_at"], now)
    data["slots_known"] = (
        data["fresh"] and data["ge_loaded"] and all(slot["seen"] for slot in data["slots"])
    )
    data["cash_known"] = data["fresh"] and data["inventory_loaded"]
    data["bank_cash_known"] = (
        data["bank_loaded"]
        and 0 < data["bank_seen"] <= now + CLOCK_AHEAD_S
        and now - data["bank_seen"] <= BANK_CASH_MAX_AGE
    )
    data["total_cash_known"] = data["cash_known"] and data["bank_cash_known"]
    # Carried items describe the account now only while the observation is fresh.
    data["inventory_known"] = bool(
        data["fresh"] and data["inventory_loaded"] and "inventory" in data
    )

    return data
