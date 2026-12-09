"""Read-only views over the GE Bridge offer ledger: unsold bought units, what is held to sell,
realised flip profit, and how many slots the held items will need. No market pricing here; the
web layer adds sell advice from recent buckets.

Lots, round trips and liquidations come from the exact event-log ledger (ge_events) while it is
current, else from the snapshot-diff tables (offer_ledger); never from both."""

import math
import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime
from zoneinfo import ZoneInfo

from ge_advisor import bank_snapshot, ge_events, profit, reference_data
from ge_advisor.engine import filters
from ge_advisor.engine.tax import tax
from ge_advisor.offer_ledger import BUY_STATES, _share, average_price

# Items with no two-sided hourly trading in this long are not suggested for selling.
TRADEABLE_LOOKBACK_S = 24 * 3600
# The Profit page's longer window: the last 7 days, or since the event log began if later.
PROFIT_PERIOD_S = 7 * 86400
COINS = frozenset({995, 13204})  # coins and platinum tokens


@dataclass(frozen=True)
class Lot:
    """Units of one observed buy fill not yet sold, with their exact remaining cost (None when
    the fill's gp was not known)."""

    buy_event_id: int
    qty: int
    cost_gp: int | None
    bought_ts: int
    buy_offer_id: int | None = None  # the event ledger's buy offer (None from snapshot diffs)


def _part(lot: Lot, qty: int, *, front: bool) -> Lot:
    """`qty` units of a lot, from its front or back, with their share of its cost."""
    if lot.cost_gp is None:
        return replace(lot, qty=qty)
    front_cost = _share(lot.cost_gp, lot.qty, 0, qty if front else lot.qty - qty)
    return replace(lot, qty=qty, cost_gp=front_cost if front else lot.cost_gp - front_cost)


def take(lots: list[Lot], qty: int, *, newest: bool = False) -> tuple[list[Lot], list[Lot]]:
    """Split `qty` units off the oldest (or newest) lots: (taken, left), both oldest first."""
    order = list(reversed(lots)) if newest else list(lots)
    taken, left = [], []
    for lot in order:
        n = min(lot.qty, qty)
        qty -= n
        if n:
            taken.append(_part(lot, n, front=not newest))
        if lot.qty > n:
            left.append(_part(lot, lot.qty - n, front=newest))
    if newest:
        taken.reverse()
        left.reverse()
    return taken, left


def open_lots(conn: sqlite3.Connection) -> dict[int, list[Lot]]:
    """Unsold observed buy fills per item, oldest first. Sales consumed earlier units FIFO, so
    each fill's remaining cost is its gp minus the cumulative shares its pairs took."""
    exact = ge_events.open_lots(conn)
    if exact is not None:
        return {item_id: [Lot(*lot) for lot in lots] for item_id, lots in exact.items()}
    lots: dict[int, list[Lot]] = {}
    for row in conn.execute(
        """
        SELECT e.event_id, l.item_id, e.qty_delta, e.spent_delta, e.spend_known,
               e.interval_high_ts,
               coalesce((SELECT sum(quantity) FROM offer_fill_pairs p
                         WHERE p.buy_event_id = e.event_id), 0) AS paired
        FROM offer_fill_events e JOIN offer_lifecycles l USING (lifecycle_id)
        WHERE l.side = 'BUY'
        ORDER BY e.interval_high_ts, e.event_id
        """
    ):
        left = row["qty_delta"] - row["paired"]
        if left <= 0:
            continue
        cost = (
            row["spent_delta"] - _share(row["spent_delta"], row["qty_delta"], 0, row["paired"])
            if row["spend_known"]
            else None
        )
        lots.setdefault(row["item_id"], []).append(
            Lot(row["event_id"], left, cost, row["interval_high_ts"])
        )
    return lots


def listed_quantities(slots: list[dict]) -> dict[int, int]:
    """Units still for sale in SELLING slots, per item."""
    listed: dict[int, int] = {}
    for slot in slots:
        if slot["state"] == "SELLING":
            listed[slot["item_id"]] = listed.get(slot["item_id"], 0) + slot["qty"] - slot["filled"]
    return listed


def split_listed(lots: dict[int, list[Lot]], slots: list[dict]) -> dict[int, tuple]:
    """Per item: (lots backing its open sell offers, lots held, units listed). A sale consumes
    the oldest units, so the oldest back the listings and the newest are what is still held."""
    listed = listed_quantities(slots)
    out = {}
    for item_id in set(lots) | set(listed):
        backing, held = take(lots.get(item_id, []), listed.get(item_id, 0))
        out[item_id] = (backing, held, listed.get(item_id, 0))
    return out


def _tradeable(conn: sqlite3.Connection, item_ids: set[int], now: int) -> set[int]:
    """Known items with two-sided hourly trading in the last TRADEABLE_LOOKBACK_S."""
    if not item_ids:
        return set()
    marks = ",".join("?" * len(item_ids))
    return {
        row[0]
        for row in conn.execute(
            f"SELECT DISTINCT b.item_id FROM bucket_1h b JOIN items i USING (item_id) "
            f"WHERE b.ts >= ? AND b.item_id IN ({marks}) AND b.high_vol > 0 AND b.low_vol > 0",
            (now - TRADEABLE_LOOKBACK_S, *sorted(item_ids)),
        )
    }


def _dismissed(conn: sqlite3.Connection) -> dict[int, int]:
    return dict(conn.execute("SELECT item_id, quantity FROM holding_dismissals"))


def dismiss(conn: sqlite3.Connection, item_id: int, qty: int, now: int) -> None:
    """Keep `item_id` off the "to sell" list while its shown quantity stays `qty`."""
    if type(qty) is not int or qty <= 0:
        raise ValueError("quantity must be a whole number > 0")
    with conn:
        conn.execute(
            "INSERT INTO holding_dismissals (item_id, quantity, dismissed_at) VALUES (?, ?, ?) "
            "ON CONFLICT(item_id) DO UPDATE SET quantity = excluded.quantity, "
            "dismissed_at = excluded.dismissed_at",
            (item_id, qty, now),
        )


def restore(conn: sqlite3.Connection, item_id: int) -> bool:
    """Undo a dismissal: the item is back on the "to sell" list. False if it was not dismissed."""
    with conn:
        gone = conn.execute("DELETE FROM holding_dismissals WHERE item_id = ?", (item_id,))
    return gone.rowcount > 0


def holdings(
    conn: sqlite3.Connection, ge: dict | None, now: int, *, include: frozenset[int] = frozenset()
) -> dict:
    """What the owner holds to sell: the items of the latest inventory observation, also while
    logged out or stale (carried items do not change while logged out; `inventory_age_s` says how
    old it is), with exact costs where they are known.

    `ge` is ge_bridge.load(). Each carried item is matched to the newest unsold buys of the item
    (the oldest back any open sell offers), so units without a logged buy have unknown cost, and
    unsold buys beyond what is carried claim nothing. Units in GE slots belong to those slots'
    rows. Unsold buys that are neither carried, listed nor in a buy slot are not rows: banked if
    the last bank snapshot has the item, else gone; `gone` has their units per item (what
    ge_events.forget can drop), `gone_rows` the same with name and known cost (cost_gp, cost_qty)
    by name, and `not_carried` counts those items (None without an inventory observation, when
    there are no rows either). `forgotten` is ge_events.forgotten with names.

    Returns {"source": "inventory" | "none", "inventory_age_s", "rows", "unrecognised",
    "not_carried", "gone", "gone_rows", "forgotten"}. Each row: item_id, name, qty (carried),
    listed_qty (separate open sells), cost_qty (units of known cost), cost_gp (their total),
    cost_status ("full", "partial", "unknown"), bought_ts (oldest matched buy), buy_offer_ids
    (event-ledger buy offers of the units of known cost), in_buy_slot_qty and possibly_sold
    (always 0 and False: units outside the inventory are never rows). Items dismissed at their
    current quantity, coins, and items without recent two-sided trading are left out unless
    included for a personal watch. A noted stack counts as its item (see `_carried_item`); other
    unknown inventory ids appear in `unrecognised`.
    """
    slots = ge["slots"] if ge else []
    split = split_listed(open_lots(conn), slots)
    inventory = ge.get("inventory") if ge and ge["inventory_loaded"] else None
    if inventory is None:
        return {
            "source": "none",
            "inventory_age_s": None,
            "rows": [],
            "unrecognised": [],
            "not_carried": None,
            "gone": {},
            "gone_rows": [],
            "forgotten": _forgotten(conn, None),
        }
    names = dict(conn.execute("SELECT item_id, name FROM items"))
    carried: dict[int, int] = {}
    unrecognised = []
    for item in inventory:
        if item["item_id"] in COINS:
            continue
        item_id = _carried_item(item, names)
        if item_id is None:
            unrecognised.append({"item_id": item["item_id"], "qty": item["qty"]})
        else:
            # A noted and an unnoted stack of one item are the same stock.
            carried[item_id] = carried.get(item_id, 0) + item["qty"]
    rows = []
    for item_id, qty in carried.items():
        _, held, listed = split.get(item_id, ([], [], 0))
        # A GE bond purchase delivered an untradeable bond. A tradeable bond in the
        # inventory may be a different unit, and a paid conversion is not observed.
        matched, _ = take([] if filters.resale_supported(item_id) else held, qty, newest=True)
        rows.append(_row(item_id, qty, matched, listed))
    in_buy_slots: dict[int, int] = {}
    for slot in slots:
        if slot["state"] in BUY_STATES:
            in_buy_slots[slot["item_id"]] = in_buy_slots.get(slot["item_id"], 0) + slot["filled"]
    bank = bank_snapshot.load(conn)
    banked = {item["item_id"] for item in bank["items"]} if bank else set()
    # The purchase is logged under the GE ID. Its untradeable form still accounts for
    # the purchased stock, even though it cannot generate a sell row.
    if filters.UNTRADEABLE_BOND in banked:
        banked.add(filters.TRADEABLE_BOND)
    gone = {}
    for item_id, (_, held, _) in split.items():
        extra = (
            sum(lot.qty for lot in held) - carried.get(item_id, 0) - in_buy_slots.get(item_id, 0)
        )
        if item_id == filters.TRADEABLE_BOND:
            extra -= sum(i["qty"] for i in inventory if i["item_id"] == filters.UNTRADEABLE_BOND)
        if item_id not in banked and extra > 0:
            gone[item_id] = extra
    gone_rows = []
    for item_id, extra in gone.items():
        # The gone units are the oldest held ones: carried and in-slot units are the newest.
        taken, _ = take(split[item_id][1], extra)
        known = [lot for lot in taken if lot.cost_gp is not None]
        gone_rows.append(
            {
                "item_id": item_id,
                "name": names.get(item_id, f"Item {item_id}"),
                "qty": extra,
                "cost_gp": sum(lot.cost_gp for lot in known) if known else None,
                "cost_qty": sum(lot.qty for lot in known),
            }
        )
    gone_rows.sort(key=lambda row: row["name"].casefold())
    dismissed = _dismissed(conn)
    tradeable = _tradeable(conn, {row["item_id"] for row in rows}, now)
    rows = [
        row | {"name": names.get(row["item_id"], f"Item {row['item_id']}")}
        for row in rows
        if row["item_id"] in include
        or (row["item_id"] in tradeable and dismissed.get(row["item_id"]) != row["qty"])
    ]
    rows.sort(key=lambda row: row["name"].casefold())
    return {
        "source": "inventory",
        "inventory_age_s": now - ge["saved_at"],
        "rows": rows,
        "unrecognised": unrecognised,
        "not_carried": len(gone),
        "gone": gone,
        "gone_rows": gone_rows,
        "forgotten": _forgotten(conn, names),
    }


def _forgotten(conn: sqlite3.Connection, names: dict[int, str] | None) -> list[dict]:
    """ge_events.forgotten with each item's name."""
    rows = ge_events.forgotten(conn)
    if rows and names is None:
        names = dict(conn.execute("SELECT item_id, name FROM items"))
    return [r | {"name": names.get(r["item_id"], f"Item {r['item_id']}")} for r in rows]


def _carried_item(item: dict, names: dict[int, str]) -> int | None:
    """The GE item a carried stack belongs to, or None when it is not a known tradeable item.

    A noted stack has the item's id + 1 and is absent from the item list. The id alone could also
    be an unrelated untradeable item, so the stack must carry the item's own name (sent by current
    forwarders); without a name a stack with an unknown id stays unrecognised.
    """
    item_id = item["item_id"]
    if item_id == filters.UNTRADEABLE_BOND:
        return None
    if item_id in names:
        return item_id
    name = (item.get("name") or "").casefold()
    listed = names.get(item_id - 1, "").casefold()
    # The item list sometimes adds a suffix to the game's name ("Teleport to house (tablet)").
    if name and (listed == name or listed.startswith(name + " (")):
        return item_id - 1
    return None


def _row(item_id: int, qty: int, matched: list[Lot], listed: int) -> dict:
    known = [lot for lot in matched if lot.cost_gp is not None]
    cost_qty = sum(lot.qty for lot in known)
    return {
        "item_id": item_id,
        "qty": qty,
        "listed_qty": listed,
        "cost_qty": cost_qty,
        "cost_gp": sum(lot.cost_gp for lot in known) if known else None,
        "cost_status": "full" if cost_qty == qty else "partial" if cost_qty else "unknown",
        "bought_ts": min((lot.bought_ts for lot in matched), default=None),
        # Buy offers of the units of known cost, to find the ask each was planned at.
        "buy_offer_ids": sorted({lot.buy_offer_id for lot in known if lot.buy_offer_id}),
        "in_buy_slot_qty": 0,
        "possibly_sold": False,
    }


def flip_profit(conn: sqlite3.Connection, *, now: int, tz: str) -> dict:
    """Realised profit of FIFO-paired observed flips, after tax.

    Windows: "today" (since local midnight in `tz`) and "last_7_days", each with profit_gp,
    units, round_trips (buy offers with units sold in the window, as on the Profit page),
    unpriced_units (paired
    units whose cost or sale gp is unknown, left out of profit), elapsed_s (union of each round
    trip's tracked time, from the first observation of its buy offer to the observation of the
    sale, clipped to the window; overlapping flips count once) and gp_per_hour (None without
    elapsed time). Sales are placed in a window by the observation that saw them.
    "per_item" (last 7 days) and "liquidations" (last 7 days: sold units with no earlier
    observed buy, so no known cost: units, net_proceeds_gp after tax for those with known gp,
    unknown_units) complete it.
    """
    zone = ZoneInfo(tz)
    local = datetime.fromtimestamp(now, zone)
    today = int(local.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    week = now - 7 * 86400
    pairs = conn.execute(
        """
        SELECT p.item_id, p.quantity, p.buy_cost_gp, p.sell_gross_gp, p.sell_tax_gp,
               CASE WHEN p.item_id != ? THEN p.realised_profit_gp END AS realised_profit_gp,
               se.interval_high_ts AS sold_ts,
               se.lifecycle_id AS sell_lifecycle, be.lifecycle_id AS buy_lifecycle,
               bl.opened_max_ts AS buy_opened_ts
        FROM offer_fill_pairs p
        JOIN offer_fill_events se ON se.event_id = p.sell_event_id
        JOIN offer_fill_events be ON be.event_id = p.buy_event_id
        JOIN offer_lifecycles bl ON bl.lifecycle_id = be.lifecycle_id
        WHERE se.interval_high_ts > ? AND se.interval_high_ts <= ?
        """,
        (filters.TRADEABLE_BOND, min(today, week), now),
    ).fetchall()
    exact = ge_events.active(conn)
    if exact:
        pairs = ge_events.trip_rows(conn, min(today, week), now)
    names = dict(conn.execute("SELECT item_id, name FROM items"))

    def window(start: int) -> dict:
        chosen = [p for p in pairs if p["sold_ts"] > start]
        priced = [p for p in chosen if p["realised_profit_gp"] is not None]
        merged: list[list[int]] = []
        for begin, end in sorted((max(start, p["buy_opened_ts"]), p["sold_ts"]) for p in priced):
            if end <= begin:
                continue
            if merged and begin <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([begin, end])
        elapsed = sum(end - begin for begin, end in merged)
        profit = sum(p["realised_profit_gp"] for p in priced)
        return {
            "start_ts": start,
            "profit_gp": profit,
            "units": sum(p["quantity"] for p in priced),
            "round_trips": len({p["buy_lifecycle"] for p in priced}),
            "unpriced_units": sum(p["quantity"] for p in chosen if p["realised_profit_gp"] is None),
            "elapsed_s": elapsed,
            "gp_per_hour": profit * 3600 / elapsed if elapsed else None,
        }

    per_item: dict[int, dict] = {}
    for p in pairs:
        if p["sold_ts"] <= week or p["realised_profit_gp"] is None:
            continue
        item = per_item.setdefault(
            p["item_id"],
            {
                "item_id": p["item_id"],
                "name": names.get(p["item_id"], f"Item {p['item_id']}"),
                "profit_gp": 0,
                "units": 0,
                "gross_gp": 0,
                "tax_gp": 0,
                "cost_gp": 0,
                "trips": set(),
            },
        )
        item["profit_gp"] += p["realised_profit_gp"]
        item["units"] += p["quantity"]
        item["gross_gp"] += p["sell_gross_gp"]
        item["tax_gp"] += p["sell_tax_gp"]
        item["cost_gp"] += p["buy_cost_gp"]
        item["trips"].add((p["buy_lifecycle"], p["sell_lifecycle"]))
    items = [
        {k: v for k, v in item.items() if k != "trips"} | {"round_trips": len(item["trips"])}
        for item in per_item.values()
    ]
    items.sort(key=lambda item: -item["profit_gp"])
    return {
        "as_of": now,
        "today": window(today),
        "last_7_days": window(week),
        "per_item": items,
        "liquidations": (
            ge_events.liquidations(conn, week, now) if exact else _liquidations(conn, week, now)
        ),
    }


def _liquidations(conn: sqlite3.Connection, start: int, now: int) -> dict:
    exempt = reference_data.load_tax_exempt()
    units = unknown = net = 0
    for row in conn.execute(
        """
        SELECT l.item_id, e.qty_delta, e.spent_delta, e.spend_known,
               coalesce(sum(p.quantity), 0) AS paired,
               coalesce(sum(p.sell_gross_gp), 0) AS paired_gross
        FROM offer_fill_events e
        JOIN offer_lifecycles l USING (lifecycle_id)
        LEFT JOIN offer_fill_pairs p ON p.sell_event_id = e.event_id
        WHERE l.side = 'SELL' AND e.interval_high_ts > ? AND e.interval_high_ts <= ?
        GROUP BY e.event_id
        """,
        (start, now),
    ):
        left = row["qty_delta"] - row["paired"]
        if left <= 0:
            continue
        units += left
        if not row["spend_known"]:
            unknown += left
            continue
        gross = row["spent_delta"] - row["paired_gross"]
        unit_tax = tax(
            average_price(row["spent_delta"], row["qty_delta"]), row["item_id"] in exempt
        )
        net += gross - unit_tax * left
    return {"units": units, "net_proceeds_gp": net, "unknown_units": unknown}


# --- the Profit page ----------------------------------------------------------------------------

# Known-cost units entering (+) and leaving (-) the unsold lots: buy fills, sales of their units,
# decant moves and forgotten units (event_ledger._forget), as (ts, item_id, qty, cost).
_COST_FLOWS = """
    SELECT ts, item_id, qty, gp AS cost FROM event_fills WHERE side = 'buy' AND gp_known = 1
    UNION ALL
    SELECT sold_ts, item_id, -qty, -cost_gp FROM event_trips WHERE cost_gp IS NOT NULL
    UNION ALL
    SELECT ts, item_id, CASE kind WHEN 'created' THEN qty ELSE -qty END,
           CASE kind WHEN 'created' THEN cost_gp ELSE -cost_gp END
    FROM event_decant_lots WHERE cost_gp IS NOT NULL
    UNION ALL
    SELECT (f.value ->> 't') / 1000, f.value ->> 'item_id', -(f.value ->> 'qty'),
           -(f.value ->> 'cost')
    FROM event_ledger_state s, json_each(s.state_json, '$.forgotten') f
    WHERE f.value ->> 'cost' IS NOT NULL
"""


def profit_report(conn: sqlite3.Connection, *, now: int, tz: str, ge: dict | None) -> dict:
    """Everything the Profit page shows, from the exact event ledger only (never the manual
    ledger or snapshot diffs). `ge` is ge_bridge.load(): a logged-in snapshot extends an open
    session.

    Two windows, "today" (since local midnight in `tz`) and "period" (the last 7 days, or since
    the log began if later), each with realised profit, logged-in and slot time and their gp
    rates, the mark-to-market profit with unsold stock at the instant-sell price, round-trip
    statistics, drawdowns and sales with no known buy. Then the period's equity curve, unsold
    stock now, app picks against own picks and plan against outcome (buys placed in the period),
    per-item results and round trips. {"empty": True} before the first event batch is folded.
    """
    first, last = conn.execute("SELECT min(t_ms), max(t_ms) FROM ge_bridge_events").fetchone()
    lots = ge_events.held_lots(conn)
    if first is None or lots is None:
        return {"empty": True, "events": first is not None}
    log_start, last = first // 1000, last // 1000
    covered = conn.execute("SELECT covered_to FROM ge_bridge_event_cursor").fetchone()
    complete_to = min(now, max(last, covered[0] or 0 if covered else 0))
    seen_until = ge["saved_at"] if ge and ge["logged_in"] else 0
    period = min(now, max(log_start, now - PROFIT_PERIOD_S))
    zone = ZoneInfo(tz)
    today = int(datetime.fromtimestamp(now, zone).replace(hour=0, minute=0, second=0).timestamp())
    exempt = reference_data.load_tax_exempt()
    names = dict(conn.execute("SELECT item_id, name FROM items"))

    sessions = profit.logged_in(
        (
            (row[0] // 1000, row[1], None if row[2] is None else row[2] // 1000)
            for row in conn.execute(
                """
                SELECT t_ms, type,
                       (SELECT max(p.t_ms) FROM ge_bridge_events p WHERE p.t_ms < e.t_ms)
                FROM ge_bridge_events e WHERE type IN ('start', 'login', 'logout')
                ORDER BY t_ms, event_id
                """
            )
        ),
        min(now, max(last, seen_until)),
    )
    pieces = [
        dict(row)
        for row in conn.execute(
            """
            SELECT item_id, qty, lot_id, buy_offer_id, cost_gp, gross_gp, profit_gp, bought_ts,
                   buy_placed_ts, sold_ts
            FROM event_trips WHERE sold_ts > ? AND sold_ts <= ?
            ORDER BY sold_ts, sell_fill_id, seq
            """,
            (period, now),
        )
    ]
    priced = [p for p in pieces if p["profit_gp"] is not None]
    slots = [
        tuple(row)
        for row in conn.execute(
            "SELECT coalesce(placed_ts, first_ts), coalesce(cleared_ts, ?) FROM event_offers "
            "WHERE cleared_ts IS NULL OR cleared_ts > ?",
            (complete_to, period),
        )
    ]

    opening = {
        row[0]: (row[1], row[2])
        for row in conn.execute(
            f"SELECT item_id, sum(qty), sum(cost) FROM ({_COST_FLOWS}) WHERE ts < ? "
            "GROUP BY item_id HAVING sum(qty) > 0",
            (period,),
        )
    }
    flows = [
        tuple(row)
        for row in conn.execute(
            f"SELECT ts, item_id, qty, cost FROM ({_COST_FLOWS}) WHERE ts >= ? AND ts <= ? "
            "ORDER BY ts",
            (period, now),
        )
    ]
    marks = _instant_sell_marks(conn, period, now, opening, flows)
    families, variant_marks, two_sided = _family_marks(conn, period, now, set(marks))
    marks |= variant_marks
    curve = profit.equity_curve(
        period,
        now,
        opening,
        flows,
        [(p["sold_ts"], p["profit_gp"]) for p in priced],
        marks,
        exempt,
        families,
        two_sided,
    )

    def window(start: int) -> dict:
        chosen = [p for p in pieces if p["sold_ts"] > start]
        sold = [p for p in chosen if p["profit_gp"] is not None]
        realised = sum(p["profit_gp"] for p in sold)
        logged_s = profit.seconds_within(sessions, start, now)
        slot_s = profit.seconds_within(slots, start, now)
        part = profit.since(curve, start)
        marked = part["marked"][-1]
        by_offer = profit.trips(sold)
        return {
            "start_ts": max(start, log_start),
            "realised_gp": realised,
            "units": sum(p["qty"] for p in sold),
            "unpriced_units": sum(
                p["qty"] for p in chosen if p["lot_id"] is not None and p["profit_gp"] is None
            ),
            "logged_in_s": logged_s,
            "gp_per_hour": profit.per_hour(realised, logged_s),
            "marked_gp": marked,
            "gp_per_hour_marked": profit.per_hour(marked, logged_s),
            "slot_s": slot_s,
            "gp_per_slot_hour": profit.per_hour(realised, slot_s),
            "trips": profit.trip_summary(t["profit_gp"] for t in by_offer.values()),
            "drawdown_gp": profit.drawdown(part["realised"]),
            "drawdown_marked_gp": profit.drawdown(part["marked"]),
            "liquidations": ge_events.liquidations(conn, start, now),
        }

    bid = {item: profit.mark(prices, now) for item, prices in marks.items()}
    bid = {item: price for item, price in bid.items() if price is not None}
    held_items = {lot["item_id"] for lot in lots}
    values = {
        item: value
        for item in held_items
        if (value := profit.unit_value(item, now, marks, exempt, families, two_sided)) is not None
    }
    ask = _going_asks(conn, held_items, now)
    by_item_lots: dict[int, list[tuple]] = {}
    for lot in lots:
        by_item_lots.setdefault(lot["item_id"], []).append((lot["qty"], lot["cost_gp"]))
    unsold = profit.unsold(by_item_lots, bid, ask, exempt, values)

    held_by_offer: dict[int, int | None] = {}
    for lot in lots:
        if lot["buy_offer_id"] is None or lot["cost_gp"] is None:
            continue
        offer, unit = lot["buy_offer_id"], values.get(lot["item_id"])
        if unit is None:
            held_by_offer[offer] = None
        elif held_by_offer.get(offer, 0) is not None:
            held_by_offer[offer] = (
                held_by_offer.get(offer, 0) + math.floor(lot["qty"] * unit) - lot["cost_gp"]
            )
    buys = [
        dict(row) | {"held_gp": held_by_offer.get(row["offer_id"], 0)}
        for row in conn.execute(
            """
            SELECT o.offer_id, o.item_id, o.total, o.placed_ts,
                   coalesce(o.cleared_ts, ?) - o.placed_ts AS slot_s,
                   coalesce(l.status, 'unknown') AS status, l.rec_bid, l.rec_ask, l.rec_qty,
                   l.expected_sold_qty, l.forecast_json IS NOT NULL AS sampled_forecast,
                   coalesce(t.qty, 0) AS qty_sold, coalesce(t.cost, 0) AS cost_gp,
                   coalesce(t.profit, 0) AS profit_gp
            FROM event_offers o
            LEFT JOIN event_offer_links l USING (offer_id)
            LEFT JOIN (
                SELECT buy_offer_id, sum(qty) AS qty, sum(cost_gp) AS cost,
                       sum(profit_gp) AS profit
                FROM event_trips WHERE profit_gp IS NOT NULL AND sold_ts > ? AND sold_ts <= ?
                GROUP BY buy_offer_id
            ) t ON t.buy_offer_id = o.offer_id
            WHERE o.side = 'buy' AND o.placed_ts > ? AND o.placed_ts <= ?
            ORDER BY o.placed_ts, o.offer_id
            """,
            (complete_to, period, now, period, now),
        )
    ]
    planned = [b for b in buys if b["status"] == "app" and b["expected_sold_qty"] is not None]
    plan = profit.plan_outcome(
        b
        | {
            "day": datetime.fromtimestamp(b["placed_ts"], zone).date().isoformat(),
            "exempt": b["item_id"] in exempt,
        }
        for b in planned
    )
    plan["first_ts"] = min((b["placed_ts"] for b in planned), default=None)
    plan["legacy_by_day"] = {}
    for b in planned:
        if not b["sampled_forecast"]:
            day = datetime.fromtimestamp(b["placed_ts"], zone).date().isoformat()
            plan["legacy_by_day"][day] = plan["legacy_by_day"].get(day, 0) + 1
    plan["unforecast"] = sum(
        1 for b in buys if b["status"] == "app" and b["expected_sold_qty"] is None
    )

    held_units: dict[int, int] = {}
    for lot in lots:
        held_units[lot["item_id"]] = held_units.get(lot["item_id"], 0) + lot["qty"]
    items = profit.per_item(priced, held_units)
    sold_items = {row["item_id"] for row in items}
    bought_here = {lot["item_id"] for lot in lots if lot["bought_ts"] > period}
    for item_id in sorted(bought_here - sold_items):
        items.append(
            {
                "item_id": item_id,
                "profit_gp": 0,
                "units": 0,
                "cost_gp": 0,
                "round_trips": 0,
                "margin": None,
                "median_min": None,
                "held": held_units[item_id],
            }
        )
    items.sort(key=lambda row: (-row["profit_gp"], row["item_id"]))
    trips = profit.recent_trips(profit.trips(priced))

    def name(item_id: int) -> str:
        return names.get(item_id, f"Item {item_id}")

    return {
        "empty": False,
        "as_of": now,
        "log": {
            "start_ts": log_start,
            "complete_to": complete_to,
            "current": ge_events.active(conn),
        },
        "today": window(today),
        "period": window(period),
        "curve": curve,
        "unsold": unsold,
        "picks": profit.by_pick(buys),
        "plan": plan,
        "items": [row | {"name": name(row["item_id"])} for row in items],
        "trips": [row | {"name": name(row["item_id"])} for row in trips],
    }


def _instant_sell_marks(
    conn: sqlite3.Connection, start: int, end: int, opening: dict, flows: list[tuple]
) -> dict[int, list[tuple[int, int]]]:
    """Per item held at some point in [start, end]: its 5m instant-sell prices (floored to gp)
    from the newest bucket that can mark it at the first moment it is held, to the last."""
    first = {item: start for item in opening}
    last = {}
    qty = {item: position[0] for item, position in opening.items()}
    for ts, item, change, _ in flows:
        first.setdefault(item, ts)
        qty[item] = qty.get(item, 0) + change
        last[item] = ts
    marks = {}
    for item, begin in first.items():
        stop = end if qty.get(item, 0) > 0 else last.get(item, begin)
        prior = conn.execute(
            "SELECT ts, avg_low FROM bucket_5m WHERE item_id = ? AND avg_low IS NOT NULL "
            "AND ts <= ? AND ts > ? ORDER BY ts DESC LIMIT 1",
            (item, begin - profit.BUCKET_S, begin - profit.BUCKET_S - profit.MARK_MAX_AGE_S),
        ).fetchall()
        during = conn.execute(
            "SELECT ts, avg_low FROM bucket_5m WHERE item_id = ? AND avg_low IS NOT NULL "
            "AND ts > ? AND ts <= ? ORDER BY ts",
            (item, begin - profit.BUCKET_S, stop - profit.BUCKET_S),
        ).fetchall()
        marks[item] = [(ts, int(price)) for ts, price in prior + during]
    return marks


def _family_marks(
    conn: sqlite3.Connection, start: int, end: int, items: set[int]
) -> tuple[dict[int, dict[int, int]], dict[int, list[tuple[int, int]]], dict[int, list[int]]]:
    """For held items whose family converts freely both ways (reference_data.load_item_families):
    per family item its {variant: doses}, and per variant its 5m instant-sell prices (floored to
    gp) and the starts of its two-sided 5m buckets, over the whole period (profit.unit_value)."""
    families: dict[int, dict[int, int]] = {}
    for family in reference_data.load_item_families():
        doses = {member.item_id: member.doses for member in family.items}
        if family.reversible and items.intersection(doses):
            families.update(dict.fromkeys(doses, doses))
    marks, two_sided = {}, {}
    for variant in families:
        rows = conn.execute(
            "SELECT ts, avg_low, avg_high FROM bucket_5m WHERE item_id = ? AND ts > ? AND ts <= ? "
            "ORDER BY ts",
            (variant, start - profit.BUCKET_S - profit.MARK_MAX_AGE_S, end - profit.BUCKET_S),
        ).fetchall()
        marks[variant] = [(ts, int(low)) for ts, low, _ in rows if low is not None]
        two_sided[variant] = [ts for ts, low, high in rows if low is not None and high is not None]
    return families, marks, two_sided


def _going_asks(conn: sqlite3.Connection, item_ids: set[int], now: int) -> dict[int, int]:
    """1 gp under each item's newest closed 5m instant-buy average within the mark age: the
    price a sell listed now would go at."""
    asks = {}
    for item in item_ids:
        row = conn.execute(
            "SELECT avg_high FROM bucket_5m WHERE item_id = ? AND avg_high IS NOT NULL "
            "AND ts <= ? AND ts > ? ORDER BY ts DESC LIMIT 1",
            (item, now - profit.BUCKET_S, now - profit.BUCKET_S - profit.MARK_MAX_AGE_S),
        ).fetchone()
        if row is not None and int(row[0]) > 1:
            asks[item] = int(row[0]) - 1
    return asks


# The log's silent stretches (r68 U4): a missed logout counts only when the log was quiet at least
# this long, so a client restarting within seconds is not called a gap.
SILENT_MIN_S = 5 * 60
# Stretches ending this long ago or less are reported.
GAP_WINDOW_S = 24 * 3600


def log_gaps(conn: sqlite3.Connection, now: int) -> list[dict]:
    """Stretches in which GE Bridge's log may have missed trades, ending in the last GAP_WINDOW_S,
    newest first, as {"start", "end", "missed"} (unix seconds). Two signs:
    - a start or login while a session was open (the client stopped without a logout, as
      profit.logged_in reads it), quiet for at least SILENT_MIN_S: from the log's last event before
      it to it;
    - an offer whose slot moved on without the log showing why (event_offers.unobserved): the
      change happened while the log was not recording, so from the later of the log's last event
      before the start or login that revealed it and the slot's own last event, to then. `missed`
      marks a stretch with one of these.
    Overlapping stretches merge."""
    since_ms, now_ms = (now - GAP_WINDOW_S) * 1000, now * 1000

    def last_before(t_ms: int, kinds: tuple[str, ...] = (), slot: int | None = None) -> int | None:
        where = ["t_ms < ?"]
        args: list = [t_ms]
        if kinds:
            where.append(f"type IN ({', '.join('?' * len(kinds))})")
            args += kinds
        if slot is not None:
            where.append("slot = ?")
            args.append(slot)
        row = conn.execute(
            f"SELECT t_ms FROM ge_bridge_events WHERE {' AND '.join(where)} "
            "ORDER BY t_ms DESC, event_id DESC LIMIT 1",
            args,
        ).fetchone()
        return None if row is None else row[0]

    session = ("start", "login", "logout")
    found: list[tuple[int, int, bool]] = []
    opened = conn.execute(
        "SELECT type FROM ge_bridge_events WHERE t_ms < ? AND type IN (?, ?, ?) "
        "ORDER BY t_ms DESC, event_id DESC LIMIT 1",
        (since_ms, *session),
    ).fetchone()
    open_ = opened is not None and opened[0] != "logout"
    for t_ms, kind in conn.execute(
        "SELECT t_ms, type FROM ge_bridge_events WHERE t_ms BETWEEN ? AND ? "
        "AND type IN (?, ?, ?) ORDER BY t_ms, event_id",
        (since_ms, now_ms, *session),
    ):
        if kind == "logout":
            open_ = False
            continue
        before = last_before(t_ms) if open_ else None
        if before is not None and t_ms - before >= SILENT_MIN_S * 1000:
            found.append((before // 1000, t_ms // 1000, False))
        open_ = True
    for slot, cleared in conn.execute(
        "SELECT slot, cleared_ts FROM event_offers "
        "WHERE unobserved = 1 AND cleared_ts BETWEEN ? AND ?",
        (now - GAP_WINDOW_S, now),
    ):
        # The start or login that revealed it shares its second at most.
        revealed = last_before((cleared + 1) * 1000, ("start", "login"))
        quiet = None if revealed is None else last_before(revealed)
        slot_last = last_before(cleared * 1000, slot=slot)
        starts = [t for t in (quiet, slot_last) if t is not None]
        found.append((max(starts) // 1000 if starts else cleared, cleared, True))
    merged: list[list] = []
    for start, end, missed in sorted(found):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2] = merged[-1][2] or missed
        else:
            merged.append([start, end, missed])
    return [{"start": s, "end": e, "missed": m} for s, e, m in reversed(merged)]
