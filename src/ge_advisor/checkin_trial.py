"""Measure the first ten saved one-GP bids against this account's GE Bridge ledger.

A saved row is an intention. Only a later, exact placement is evidence of an order.
Each placement can be matched once and each saved row can claim only one placement.
Nothing in the ordinary recommendation or trade ledger is changed here.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import NamedTuple

from ge_advisor import allowance_events, ge_events

KEY = "checkins.one-gp.v1"
LIMIT = 10
MAX_PLANS = 64
MAX_AGE = 180


@dataclass(frozen=True)
class Plan:
    saved: int
    expires: int
    deadline: int
    skipped: int
    terms: tuple[tuple[int, int, int], ...]


class Evidence(NamedTuple):
    status: str
    sold: int | None = None
    profit: int | None = None


def suggestions(picks):
    return tuple((p.ticket.item_id, p.ticket.bid, p.qty) for p in picks if p.ticket.net == 1)


def _plans(raw):
    data = json.loads(raw)
    if type(data) is not list or len(data) > MAX_PLANS:
        raise ValueError
    plans = []
    for saved, expires, deadline, skipped, terms in data:
        if (
            not all(type(v) is int for v in (saved, expires, deadline, skipped))
            or not 0 < saved < expires < deadline < saved + 3 * 86400
            or expires - saved > MAX_AGE
            or skipped < 0
            or not 1 <= len(terms) <= 8
            or not all(len(t) == 3 and all(type(v) is int and v > 0 for v in t) for t in terms)
        ):
            raise ValueError
        plans.append(Plan(saved, expires, deadline, skipped, tuple(map(tuple, terms))))
    return plans


def _current(conn):
    value = conn.execute("SELECT value_json FROM settings WHERE key=?", (KEY,)).fetchone()
    raw = value[0] if value else "[]"
    return raw, hashlib.sha256(raw.encode()).hexdigest()


def _cursor(conn):
    if not ge_events.active(conn):
        return None
    return conn.execute(
        """
        SELECT min(c.covered_to,json_extract(s.value_json,'$.read_ms')/1000) AS covered_to,
               c.skipped_lines, json_extract(s.value_json,'$.floor') AS floor
          FROM ge_bridge_event_cursor c JOIN settings s ON s.key=?
         WHERE c.id=1 AND json_extract(s.value_json,'$.live_eof')=1
           AND json_type(s.value_json,'$.floor')='integer'
        """,
        (allowance_events.CURSOR_KEY,),
    ).fetchone()


def _placements(conn, plans, now):
    """Match the actual placement event in seconds, conservatively excluding the save second."""
    pool = {}
    for plan in plans:
        for terms in plan.terms:
            pool.setdefault(terms, []).append(plan)
    bids = conn.execute(
        """
        SELECT o.*, i.name
          FROM event_offers o JOIN ge_bridge_events g ON g.event_id=o.offer_id
          LEFT JOIN items i ON i.item_id=o.item_id
         WHERE o.side='buy' AND g.type='placed' AND o.placed_ts>? AND o.placed_ts<?
           AND o.item_id IN (SELECT value FROM json_each(?))
         ORDER BY g.t_ms, o.offer_id
        """,
        (
            min(p.saved for p in plans),
            min(now + 1, max(p.expires for p in plans)),
            json.dumps(sorted({t[0] for t in pool})),
        ),
    )
    for bid in bids:
        options = pool.get((bid["item_id"], bid["price"], bid["total"]), ())
        for plan in options:
            if plan.saved < bid["placed_ts"] < plan.expires:
                options.remove(plan)
                yield bid, plan
                break


def _evidence(conn, bid, plan, cursor, now):
    """Credit only linked resales through the closing second. An offline range can straddle it."""
    if not cursor or now < plan.deadline or cursor["covered_to"] <= plan.deadline:
        return Evidence("Waiting for sync" if now >= plan.deadline else "Selling window open")
    if (
        cursor["floor"] > plan.saved
        or cursor["skipped_lines"] != plan.skipped
        or bid["unobserved"]
        or bid["opening"]
        or bid["done_before"]
        or bid["done"] > bid["total"]
    ):
        return Evidence("Incomplete history")
    if not bid["ended"] or bid["ended_ts"] is None or bid["ended_ts"] > now:
        return Evidence("Awaiting close")
    bought, gaps = conn.execute(
        """SELECT coalesce(sum(qty),0), sum(basis NOT IN ('exact','offline'))
           FROM event_fills WHERE offer_id=? AND item_id=? AND side='buy'""",
        (bid["offer_id"], bid["item_id"]),
    ).fetchone()
    if bought != bid["done"] or gaps:
        return Evidence("Incomplete purchases")
    sales = conn.execute(
        """
        SELECT t.qty, t.sold_ts, t.bought_ts, t.profit_gp, f.basis, f.low_ts,
               o.unobserved, o.opening, o.placed_ts
          FROM event_trips t
          LEFT JOIN event_fills f ON f.fill_id=t.sell_fill_id
              AND f.offer_id=t.sell_offer_id AND f.side='sell' AND f.item_id=t.item_id
          LEFT JOIN event_offers o ON o.offer_id=f.offer_id
         WHERE t.buy_offer_id=? AND t.item_id=?
        """,
        (bid["offer_id"], bid["item_id"]),
    )
    sold = 0
    profit = 0
    priced = True
    ambiguous = False
    for s in sales:
        if (
            s["basis"] not in ("exact", "offline")
            or s["unobserved"]
            or s["opening"]
            or s["bought_ts"] is None
            or not bid["placed_ts"] <= s["bought_ts"] <= s["sold_ts"] <= now
            or (s["placed_ts"] is not None and not s["bought_ts"] <= s["placed_ts"] <= s["sold_ts"])
        ):
            return Evidence("Incomplete resales")
        if s["sold_ts"] <= plan.deadline:
            sold += s["qty"]
            if s["profit_gp"] is None:
                priced = False
            else:
                profit += s["profit_gp"]
        elif s["basis"] == "offline":
            # The plugin's lower bound can precede the sell offer. Only a recorded
            # placement tightens it. First sighting of an existing listing cannot.
            earliest = max(s["low_ts"] or 0, s["placed_ts"] or 0)
            if earliest <= plan.deadline:
                ambiguous = True
    if sold > bought:
        return Evidence("Inconsistent history")
    if ambiguous:
        return Evidence("Sale time unclear")
    if sold < bought:
        # A browser can read a quiet log at EOF while the player is logged out. It takes
        # a later login or slot observation to establish that no more sales were reported.
        observed = conn.execute(
            """
            SELECT 1 FROM ge_bridge_events WHERE t_ms>=? AND t_ms<=?
                AND type IN ('login','placed','cancelled','completed','fill','cleared')
            UNION ALL
            SELECT 1 FROM ge_bridge_snapshot WHERE saved_at BETWEEN ? AND ?
                AND json_extract(data_json,'$.logged_in')=1
                AND json_extract(data_json,'$.ge_loaded')=1 LIMIT 1
            """,
            ((plan.deadline + 1) * 1000, now * 1000 + 999, plan.deadline + 1, now),
        ).fetchone()
        if not observed:
            return Evidence("Waiting for sync")
    return Evidence(bid["ended"].capitalize(), sold, profit if priced else None)


def fraction(sold, requested):
    """Show one decimal place with integer truncation. Use exact counts for the decision."""
    permille = sold * 1000 // requested
    return f"{permille // 10}.{permille % 10}%"


def view(conn, now):
    raw, version = _current(conn)
    cursor = _cursor(conn)
    try:
        plans = _plans(raw)
    except (TypeError, ValueError, RecursionError):
        return dict(version=version, invalid=True, can_save=False, step_down=False)
    rows = []
    count = requested = sold = 0
    profit = unclear = 0
    priced = True
    pending = False
    if plans:
        for bid, plan in _placements(conn, plans, now):
            status, closed, net = _evidence(conn, bid, plan, cursor, now)
            if closed is not None:
                count += 1
                requested += bid["total"]
                sold += closed
                if net is None:
                    priced = False
                else:
                    profit += net
            elif status == "Sale time unclear":
                unclear += 1
            elif status in ("Waiting for sync", "Selling window open", "Awaiting close"):
                pending = True
            rows.append(
                dict(
                    name=bid["name"] or f"Item {bid['item_id']}",
                    placed=bid["placed_ts"],
                    qty=bid["total"],
                    bought=bid["done"],
                    deadline=plan.deadline,
                    status=status,
                    sold=closed,
                    profit=net,
                    rate=fraction(closed, bid["total"]) if closed is not None else None,
                )
            )
            if count == LIMIT:
                break
    decided = count == LIMIT and not pending
    return dict(
        version=version,
        invalid=False,
        active={t: p.expires for p in plans if p.saved <= now < p.expires for t in p.terms},
        plans=len(plans),
        can_save=bool(cursor)
        and cursor["floor"] <= now
        and len(plans) < MAX_PLANS
        and count < LIMIT,
        full=len(plans) == MAX_PLANS,
        rows=rows,
        count=count,
        requested=requested,
        sold=sold,
        profit=profit if priced and count else None,
        unclear=unclear,
        rate=fraction(sold, requested) if requested else None,
        decided=decided,
        step_down=decided and 5 * sold < requested,
    )


def save(conn, now, expires, deadline, terms, version):
    """Explicit opt-in only. A stale page cannot put data back after the user cleared it."""
    if not terms or not now + 1 < expires <= now + MAX_AGE:
        return False
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        raw, current = _current(conn)
        if current != version:
            return False
        state = view(conn, now)
        if not state["can_save"]:
            return False
        new = [t for t in terms if t not in state["active"]]
        if not new:
            return True
        data = json.loads(raw)
        data.append([now, expires, deadline, _cursor(conn)["skipped_lines"], new])
        encoded = json.dumps(data, separators=(",", ":"))
        _plans(encoded)
        conn.execute(
            "INSERT INTO settings(key,value_json) VALUES(?,?) ON CONFLICT(key) DO UPDATE "
            "SET value_json=excluded.value_json",
            (KEY, encoded),
        )
        return True


def clear(conn, version):
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        if _current(conn)[1] != version:
            return False
        conn.execute("DELETE FROM settings WHERE key=?", (KEY,))
        return True
