"""Conservative buy-limit usage from observed cumulative slot counters, never ledger trades.

The bridge has no stable offer identifier. A slot's local episode is an observation boundary,
not a claim that it matches a logged offer. Reconnects and counter regressions start uncertain
baselines and may count the same purchase again; unseen identical replacements remain unknown.
"""

import sqlite3

from ge_advisor import allowance_events

WINDOW = 4 * 3600
BUY_STATES = frozenset({"BUYING", "BOUGHT", "CANCELLED_BUY"})


def record(conn: sqlite3.Connection, payload: dict, *, detected_at: int, max_gap: int) -> None:
    """Advance trusted slots and append positive usage inside the caller's write transaction."""
    if not payload["logged_in"] or not payload["ge_loaded"]:
        return
    allowance_events.expire_witnesses(conn, detected_at)
    source_at = payload["saved_at"]
    expires_at = max(source_at, detected_at) + WINDOW
    for slot in payload["slots"]:
        if not slot["seen"]:
            continue
        previous = conn.execute(
            "SELECT * FROM ge_bridge_buy_slots WHERE slot = ?", (slot["slot"],)
        ).fetchone()
        episode = previous["episode"] if previous else 0
        delta = 0
        basis = "fill_increase"
        price = slot["price"]
        if (
            previous is not None
            and slot["state"] != "EMPTY"
            and previous["state"] != "EMPTY"
            and (slot["item_id"], slot["qty"]) == (previous["item_id"], previous["qty"])
        ):
            # An occupied slot can be reported without its limit price. That sighting is not a
            # different offer, so it must neither restart the episode nor erase the known price.
            price = price or previous["price"]
        if slot["state"] in BUY_STATES:
            if previous is None:
                basis = "first_observation"
            elif source_at - previous["source_at"] > max_gap:
                basis = "uncertain_baseline"
            elif (
                previous["state"] not in BUY_STATES
                or slot["item_id"] != previous["item_id"]
                or slot["qty"] != previous["qty"]
                or (price and previous["price"] and price != previous["price"])
            ):
                basis = "new_offer"
            elif slot["filled"] < previous["filled"] or slot["spent"] < previous["spent"]:
                basis = "uncertain_baseline"
            elif previous["state"] != "BUYING" and slot["state"] == "BUYING":
                basis = "new_offer"
            if basis != "fill_increase":
                episode += 1
                delta = slot["filled"]
            else:
                delta = slot["filled"] - previous["filled"]
        if delta > 0:
            spent_delta = (
                slot["spent"] - previous["spent"] if basis == "fill_increase" else slot["spent"]
            )
            # A buy executes at or below its limit, so spend outside (0, limit x qty] is not this
            # fill's cost. The limit price alone is only an upper bound: 0 records it as unknown.
            unit_cost = 0
            if spent_delta > 0 and (not price or spent_delta <= price * delta):
                whole, remainder = divmod(spent_delta, delta)
                unit_cost = max(1, whole + (remainder * 2 >= delta))
            saved = conn.execute(
                "INSERT INTO ge_bridge_buy_observations (slot, episode, item_id, qty, unit_cost, "
                "source_at, detected_at, expires_at, basis) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    slot["slot"],
                    episode,
                    slot["item_id"],
                    delta,
                    unit_cost,
                    source_at,
                    detected_at,
                    expires_at,
                    basis,
                ),
            )
            allowance_events.record_witness(
                conn,
                saved.lastrowid,
                slot,
                price,
                previous["source_at"] if basis == "new_offer" else None,
                previous["source_at"] if basis == "fill_increase" else None,
                expires_at,
            )
        conn.execute(
            "INSERT INTO ge_bridge_buy_slots "
            "(slot, episode, state, item_id, price, qty, filled, spent, source_at, detected_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(slot) DO UPDATE SET episode=excluded.episode, state=excluded.state, "
            "item_id=excluded.item_id, price=excluded.price, qty=excluded.qty, "
            "filled=excluded.filled, spent=excluded.spent, source_at=excluded.source_at, "
            "detected_at=excluded.detected_at",
            (
                slot["slot"],
                episode,
                slot["state"],
                slot["item_id"],
                price,
                slot["qty"],
                slot["filled"],
                slot["spent"],
                source_at,
                detected_at,
            ),
        )


def active(conn: sqlite3.Connection, now: int) -> list[dict]:
    """Raw item usage for the caller to group once with recorded fills and commitments."""
    return [
        dict(row) | {"uncertain": row["basis"] in ("first_observation", "uncertain_baseline")}
        for row in conn.execute(
            "SELECT * FROM ge_bridge_buy_observations "
            "WHERE detected_at <= ? AND expires_at > ? ORDER BY expires_at, id",
            (now, now),
        )
    ]
