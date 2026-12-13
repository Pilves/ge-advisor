"""Quantity executed on a posted offer, bounded at an inclusive deadline."""

import sqlite3

from ml.stack_completion_labels import OFFER_FILL_VERSIONS, _fill_counters, _lifecycles, _reconciled

HORIZON = 1800


def unit_interval(events, fills, deadline, cursor):
    """Return integer lower and upper bounds, using only confirmed observed counters."""
    total = events[0]["total"]
    lower, upper = 0, total
    previous = None
    cancelled = False
    cancelled_in_time = False
    for event in events:
        when = event["t_ms"]
        if when > cursor:
            break
        if event["unobserved"]:
            continue
        done = event["done"]
        if event["type"] == "cancelled":
            cancelled = True
            cancelled_in_time |= when <= deadline
        if when <= deadline:
            lower = done
            if event["type"] in ("cancelled", "completed", "cleared"):
                upper = done
        else:
            # All increments after a counter at or beyond the cutoff belong to the later
            # interval. A mixed fill can contain an exact increment and a separate counter gap.
            _, _, exact, offline, _ = fills.get(event["event_id"], (0, 0, 0, 0, True))
            after = exact
            if offline and event["since"] is not None and event["since"] >= deadline:
                after += offline
            if previous is not None and previous["t_ms"] >= deadline:
                after = done - previous["done"]
            upper = min(upper, done - after)
        previous = event
    if not 0 <= lower <= upper <= total:
        raise ValueError("Inconsistent reconciled quantity bounds")
    return lower, upper, cancelled, cancelled_in_time


def offers(conn, *, as_of=None, horizon_seconds=HORIZON):
    """Yield the existing sell observations without any account identifiers."""
    for _, row in bounded_offers(conn, side="sell", as_of=as_of, horizon_seconds=horizon_seconds):
        yield row


def bounded_offers(conn, *, side, as_of=None, horizon_seconds=HORIZON):
    """Yield a local join key and quantity bounds from a physically frozen owner copy."""
    if side not in ("buy", "sell"):
        raise ValueError("Expected buy or sell")
    if type(horizon_seconds) is not int or horizon_seconds <= 0:
        raise ValueError("Expected a positive horizon in seconds")
    raw_id, received = conn.execute(
        "SELECT max(event_id),max(received_at) FROM ge_bridge_events"
    ).fetchone()
    cursor = conn.execute(
        "SELECT covered_to,skipped_lines,updated_at FROM ge_bridge_event_cursor WHERE id=1"
    ).fetchone()
    state = conn.execute(
        "SELECT version,last_event_id FROM event_ledger_state WHERE id=1"
    ).fetchone()
    if as_of is not None and max(received or 0, cursor[2] if cursor else 0) > as_of:
        raise ValueError("Later owner receipts require an earlier physical training copy")
    through = cursor[0] if cursor else None
    if as_of is not None and through is not None:
        through = min(as_of, through)
    cutoff = through * 1000 if through is not None else None
    c = conn.cursor()
    c.row_factory = sqlite3.Row
    ledgers = {
        r["offer_id"]: r
        for r in c.execute(
            "SELECT offer_id,slot,side,item_id,price,total,placed_ts,opening,done,spent,"
            "ended,ended_ts,cleared_ts,unobserved FROM event_offers WHERE side=?",
            (side,),
        )
    }
    fills = _fill_counters(conn, side=side)
    for oid, events in _lifecycles(conn, side=side).items():
        p = events[0]
        lower, upper = 0, p["total"]
        deadline = p["t_ms"] + 1000 * horizon_seconds
        timing_known = not (p["offline"] or p["unobserved"])
        cancelled = cancelled_in_time = None
        if (
            cutoff is None
            or state is None
            or state[0] not in OFFER_FILL_VERSIONS
            or state[1] != raw_id
        ):
            reason = "coverage_unknown"
        elif cursor[1]:
            reason = "skipped_feed"
        elif not timing_known:
            reason = "placement_time_unknown"
        elif not _reconciled(events, ledgers.get(oid), fills[oid]):
            reason = "unreconciled_counter"
        else:
            lower, upper, cancelled, cancelled_in_time = unit_interval(
                events, fills[oid], deadline, cutoff
            )
            if lower == upper:
                reason = "resolved"
            elif deadline > cutoff:
                reason = "immature_cursor"
            elif ledgers[oid]["unobserved"]:
                reason = "unobserved_offer"
            else:
                reason = "execution_time_unknown"
        observation = {
            "item_id": p["item_id"],
            "price": p["price"],
            "total": p["total"],
            "placed_ms": p["t_ms"],
            "placement_time_known": timing_known,
            "lower": lower,
            "upper": upper,
            "reason": reason,
            "cancelled": cancelled,
            "cancelled_in_time": cancelled_in_time,
            "horizon_elapsed": cutoff is not None and deadline <= cutoff,
        }
        yield oid, observation
