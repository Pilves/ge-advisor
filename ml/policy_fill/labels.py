"""First-fill labels for placed buy or sell offers on one frozen GE Bridge archive.

The outcome is any traded unit in [placement, placement + horizon] under the owner's actual
cancellation policy. A reconciled fill interval ending inside the horizon proves a positive
even when the exact timestamp is unavailable. Cancellation without a fill can prove a negative.
These are label inputs only. Never give outcome reason, receipt time or later offer state to
the prediction model. Placement times are seconds for the market join; label boundaries use
the underlying millisecond event clock.
"""

from collections import defaultdict

from ge_advisor.profit import logged_in


def offers(conn, horizon=300, *, as_of=None, side="buy"):
    """Yield placement fields and a 1, 0 or None label. Pass Unix seconds for a training cutoff.

    Use a physically frozen archive at/before that cutoff. The fold and singleton cursor do not
    retain historical revisions. A later database cannot reproduce an earlier training snapshot.
    available_at is a conservative server-time upper bound for when the whole archive was known.
    The capture clock and server clock can differ slightly; maturity uses the earlier of the
    confirmed event-clock cursor and supplied as_of (if any).
    """
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("horizon must be a positive number of seconds")
    if side not in {"buy", "sell"}:
        raise ValueError("side must be buy or sell")
    raw_id, received = conn.execute(
        "SELECT max(event_id), max(received_at) FROM ge_bridge_events"
    ).fetchone()
    cursor = conn.execute(
        "SELECT covered_to, skipped_lines, updated_at FROM ge_bridge_event_cursor WHERE id=1"
    ).fetchone()
    folded = conn.execute("SELECT last_event_id FROM event_ledger_state WHERE id=1").fetchone()
    available = max(received or 0, cursor[2] if cursor else 0)
    if as_of is not None and available > as_of:
        raise ValueError(
            "archive contains information received after as_of; use an earlier snapshot"
        )
    through = None if cursor is None else cursor[0]
    if through is not None and as_of is not None:
        through = min(through, as_of)
    cutoff_ms = None if through is None else through * 1000
    skipped = bool(cursor and cursor[1])

    # Use projected fields only. Repeated terminal markers never create another observation.
    placements = conn.execute(
        "SELECT o.offer_id, o.item_id, o.price, o.total, p.t_ms, p.received_at, "
        "o.ended, o.ended_ts, o.done, o.unobserved, o.cleared_ts FROM event_offers o "
        "JOIN ge_bridge_events p ON p.event_id=o.offer_id WHERE o.side=? "
        "AND o.placed_ts IS NOT NULL AND o.opening=0 ORDER BY p.t_ms, o.offer_id",
        (side,),
    ).fetchall()
    intervals = defaultdict(list)
    if cutoff_ms is not None:
        for oid, qty, basis, low_s, high, since, previous in conn.execute(
            """
            SELECT f.offer_id, f.qty, f.basis, f.low_ts, e.t_ms,
                   json_extract(e.body,'$.since'),
                   CASE WHEN f.basis='gap' AND f.low_ts IS NOT NULL THEN (
                     SELECT p.t_ms FROM ge_bridge_events p WHERE p.slot=e.slot
                     AND (p.t_ms,p.event_id)<(e.t_ms,e.event_id)
                     AND p.t_ms BETWEEN f.low_ts*1000 AND f.low_ts*1000+999
                     ORDER BY p.t_ms DESC,p.event_id DESC LIMIT 1) END
            FROM event_fills f JOIN ge_bridge_events e ON e.event_id=f.event_id
            WHERE f.side=? AND e.t_ms<=? ORDER BY f.offer_id,e.t_ms,f.fill_id
            """,
            (side, cutoff_ms),
        ):
            low = since if basis == "offline" else previous
            if low is None and low_s is not None:
                low = low_s * 1000
            intervals[oid].append((qty, basis, low, high))

    sessions = []
    if cutoff_ms is not None:
        marks = conn.execute(
            "SELECT e.t_ms,e.type,(SELECT max(p.t_ms) FROM ge_bridge_events p WHERE p.t_ms<e.t_ms) "
            "FROM ge_bridge_events e WHERE e.type IN ('start','login','logout') AND e.t_ms<=? "
            "ORDER BY e.t_ms,e.event_id",
            (cutoff_ms,),
        )
        sessions = logged_in(marks, cutoff_ms)
    for (
        oid,
        item,
        price,
        total,
        t,
        receipt,
        end,
        ended_s,
        done,
        lost,
        cleared_s,
    ) in placements:
        deadline = t + horizon * 1000
        rows = intervals[oid]
        label = None
        if cutoff_ms is None or folded is None or folded[0] != raw_id:
            reason = "coverage_unknown"
        elif deadline > cutoff_ms:
            reason = "immature"
        elif any(high <= deadline for _, _, _, high in rows):
            label = 1
            reason = (
                "exact_fill"
                if any(basis == "exact" and high <= deadline for _, basis, _, high in rows)
                else "bounded_fill"
            )
        elif skipped:
            reason = "skipped_feed"
        elif any(basis != "exact" and (low is None or low < deadline) for _, basis, low, _ in rows):
            # The upper bound is later than the horizon; the lower bound could precede it.
            reason = "straddling_fill"
        elif lost:
            reason = "unobserved_offer"
        elif (
            end in ("cancelled", "completed")
            and ended_s is not None
            and (ended_s + 1) * 1000 <= cutoff_ms
        ):
            # A final cumulative counter can reconcile across a logout. A missing fill
            # would invalidate that proof even if the offer also had a cancellation.
            if sum(r[0] for r in rows) != done or (end == "completed" and done != total):
                reason = "unreconciled_counter"
            else:
                label = 0
                reason = (
                    "cancelled_unfilled" if end == "cancelled" and done == 0 else "terminal_counter"
                )
        elif any(start <= t and deadline <= stop for start, stop in sessions) and (
            cleared_s is None or cleared_s * 1000 >= deadline
        ):
            label = 0
            reason = "observed_window"
        else:
            reason = "observation_ended"
        yield {
            "offer_id": oid,
            "item_id": item,
            "placed_ts": t // 1000,
            "price": price,
            "total": total,
            "label": label,
            "reason": reason,
            "available_at": available,
            "placed_received_at": receipt,
            "skipped_feed": skipped,
        }
