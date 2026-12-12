"""One private snapshot for a visit. Never count future proceeds as spendable cash."""

from collections import Counter
from dataclasses import dataclass

from ge_advisor import (
    bridge_views,
    ge_bridge,
    ge_events,
    holding_watch,
    ignore_list,
    market,
    membership,
    offer_ledger,
    screener,
    settings,
)
from ge_advisor.engine import visit_rank, visit_sizes
from ge_advisor.engine.checkins import HOUR
from ge_advisor.engine.filters import TRADEABLE_BOND, UNTRADEABLE_BOND
from ge_advisor.engine.tax import TAX_RATE_PERCENT, break_even_ask, net_proceeds

BONDS = frozenset((TRADEABLE_BOND, UNTRADEABLE_BOND))
# The optional price filter uses the first nonzero tax step for ordinary items.
PRICE_STEP = (100 + TAX_RATE_PERCENT - 1) // TAX_RATE_PERCENT


@dataclass(frozen=True)
class Account:
    snapshot: int | None
    expires: int | None
    reason: str | None
    cash: int
    bank: int | None
    capital: int
    free: int
    reserved: int
    tasks: list[dict]
    excluded: set[int]
    used: dict[int, int]
    preview: int


def standing_history(conn, now):
    """Recent observed orders, without inferring which strategy inspired a placement.

    Keep cancelled and zero-fill bids. Attribute a sale to its recorded purchase only.
    All price and quantity comparisons are against today's known buying limit.
    """
    return conn.execute(
        """
        WITH bids AS (
            SELECT o.offer_id, o.item_id, i.name, i.buy_limit, o.price, o.total, o.done,
                   o.placed_ts, o.ended, o.unobserved
              FROM event_offers o JOIN items i USING (item_id)
             WHERE o.side='buy' AND o.opening=0 AND o.placed_ts>? AND o.placed_ts<=?
               AND o.item_id NOT IN (?,?) AND i.buy_limit>0 AND o.total>i.buy_limit
             ORDER BY o.placed_ts DESC, o.offer_id DESC LIMIT 8
        ), sales AS (
            SELECT buy_offer_id, item_id, sum(qty) AS sold,
                   CASE WHEN count(*)=count(profit_gp) THEN sum(profit_gp) END AS profit
              FROM event_trips
             WHERE sold_ts>? AND sold_ts<=? AND buy_offer_id IN (SELECT offer_id FROM bids)
             GROUP BY buy_offer_id, item_id
        )
        SELECT b.*, s.sold, s.profit FROM bids b LEFT JOIN sales s
            ON b.offer_id=s.buy_offer_id AND b.item_id=s.item_id
        ORDER BY b.placed_ts DESC, b.offer_id DESC
        """,
        (now - 14 * 86400, now, TRADEABLE_BOND, UNTRADEABLE_BOND, now - 14 * 86400, now),
    ).fetchall()


def benchmark(conn, now, visits):
    """Known realized profit across all strategies. Unknown costs stay unknown."""
    row = conn.execute(
        "SELECT high,high_time FROM latest WHERE item_id=? AND high>0 "
        "AND high_time BETWEEN ? AND ?",
        (TRADEABLE_BOND, now - market.PRICE_MAX_AGE_S, now),
    ).fetchone()
    price, seen = tuple(row) if row else (None, None)
    count, known, net = conn.execute(
        "SELECT count(*), count(profit_gp), sum(profit_gp) FROM event_trips "
        "WHERE item_id NOT IN (?,?) AND sold_ts>? AND sold_ts<=?",
        (TRADEABLE_BOND, UNTRADEABLE_BOND, now - 14 * 86400, now),
    ).fetchone()
    plan = membership.load(conn)
    renewal = membership.view(conn, plan, now) if plan else None
    days = renewal["days"] if renewal else 14
    bonds = plan["bonds"] if plan else 1
    total = price * bonds if price else None
    return dict(
        days=days,
        bonds=bonds,
        price=price,
        seen=seen,
        daily=(total + days - 1) // days if total else None,
        per_visit=(total + visits * days - 1) // (days * visits) if total else None,
        net=net,
        unknown=count - known,
        renewal=renewal,
        recent=standing_history(conn, now),
        event_log_current=ge_events.active(conn),
    )


def pause_reason(conn, ge, now):
    if not ge or not ge["fresh"]:
        return "Log in and open the GE to refresh your offers and cash."
    if not ge["slots_known"] or not ge["inventory_known"] or not ge["cash_known"]:
        return "Waiting for GE Bridge to confirm all eight slots, your inventory and cash."
    changes = ge_events.unconfirmed_buys(conn, ge, now)
    if changes.waiting or changes.slots:
        return "A new buy is ahead of the saved board. Refresh after GE Bridge catches up."
    return None


def last_cash(conn, now):
    row = conn.execute(
        "SELECT inventory_cash FROM cash_series WHERE inventory_cash IS NOT NULL AND ts<=? "
        "ORDER BY ts DESC LIMIT 1",
        (now,),
    ).fetchone()
    return row[0] if row and row[0] else settings.DEFAULT_OPENING_LIQUID


def slot_age(life, slot, now):
    """Never infer an old bid from the age of an earlier offer in the same slot."""
    if life is None or (
        life["item_id"],
        life["limit_price"],
        life["total_quantity"],
        life["side"],
    ) != (
        slot["item_id"],
        slot["price"],
        slot["qty"],
        "BUY" if slot["state"] in offer_ledger.BUY_STATES else "SELL",
    ):
        return None
    return now - life["opened_max_ts"]


def listing_cost(split, item, qty):
    lots, _, listed = split.get(item, ([], [], 0))
    if (
        qty <= 0
        or qty != listed
        or sum(lot.qty for lot in lots) != listed
        or any(lot.cost_gp is None for lot in lots)
    ):
        return None
    return sum(lot.cost_gp for lot in lots)


def sale(chart, recipe, item, qty, cost):
    """When the market would realize a loss show the alternative break-even ask too."""
    product = chart.items.get(item)
    quote = chart.asks.get(item, {}).get(recipe)
    if item in BONDS or not product or not quote or qty < 1:
        return dict(ask=None, floor=None, profit=None)
    if not cost:
        return dict(ask=quote, floor=None, profit=None)
    floor = break_even_ask((cost + qty - 1) // qty, product.exempt)
    return dict(ask=quote, floor=floor, profit=qty * net_proceeds(quote, product.exempt) - cost)


def account(conn, now, chart, recipe, *, deadline=None):
    ge = ge_bridge.load(conn, now)
    reason = pause_reason(conn, ge, now)
    stamp = ge["saved_at"] if ge else None
    preview = last_cash(conn, now)
    excluded = set(ignore_list.ids(conn)) | holding_watch.watched_ids(conn) | BONDS
    if reason:
        return Account(stamp, None, reason, 0, None, 0, 0, 0, [], excluded, {}, preview)
    bank = ge["bank_cash"] if ge["total_cash_known"] else None
    cash = ge["inventory_cash"] + (bank or 0)
    expires = min(stamp, ge["checked_at"]) + ge_bridge.MAX_AGE
    if bank:
        expires = min(expires, ge["bank_seen"] + ge_bridge.BANK_CASH_MAX_AGE)
    capital = cash
    params = settings.load_params()
    slots = [slot for slot in ge["slots"] if slot["state"] != "EMPTY"]
    free = screener.free_slots(conn, params, now)
    reserved = 0
    tasks = []
    lives = {
        life["slot_index"]: life
        for life in conn.execute("SELECT * FROM offer_lifecycles WHERE state='OPEN'")
    }
    split = bridge_views.split_listed(bridge_views.open_lots(conn), slots)
    listings = Counter(s["item_id"] for s in slots if s["state"] == "SELLING")
    for slot in slots:
        item, state, number = slot["item_id"], slot["state"], slot["slot"]
        remaining = slot["qty"] - slot["filled"]
        age = slot_age(lives.get(number), slot, now)
        due = deadline(now - age) if age is not None and deadline else None
        young = now < due if due else age is not None and age < 4 * HOUR
        task = dict(
            slot=number + 1,
            item=item,
            state=state,
            price=slot["price"],
            age=age,
            due=due,
            qty=slot["qty"],
            filled=slot["filled"],
            ask=None,
            floor=None,
            profit=None,
        )
        if item in excluded:
            task["action"] = "Review separately"
        elif not remaining or state not in ("BUYING", "SELLING"):
            task["action"] = "Collect and refresh"
        elif state == "BUYING":
            capital += remaining * slot["price"]
            task["action"] = (
                "Check bid age"
                if age is None
                else "Leave bid"
                if young
                else "Cancel rest and collect"
            )
        elif listings[item] > 1:
            task["action"] = "Check multiple listings"
        else:
            cost = listing_cost(split, item, remaining)
            capital += cost or 0
            task.update(sale(chart, recipe, item, remaining, cost))
            task["action"] = (
                "Check cost"
                if not cost
                else "Check market"
                if not task["ask"]
                else "Leave listed"
                if young or task["ask"] == slot["price"]
                else "Review loss"
                if task["profit"] < 0
                else "Update ask"
            )
        tasks.append(task)
    carried = bridge_views.holdings(conn, ge, now)["rows"]
    for row in carried:
        item = row["item_id"]
        if item in excluded or row["bought_ts"] is None:
            continue
        reserved += 1
        qty = row["qty"]
        cost = row["cost_gp"] if row["cost_status"] == "full" else None
        capital += cost or 0
        quote = sale(chart, recipe, item, qty, cost)
        action = (
            "Check cost"
            if not cost
            else "Check market"
            if not quote["ask"]
            else "Review loss"
            if quote["profit"] < 0
            else "List for sale"
        )
        tasks.append(
            dict(
                slot=None,
                state="INVENTORY",
                item=item,
                age=now - row["bought_ts"],
                price=None,
                qty=qty,
                action=action,
                **quote,
            )
        )
    excluded.update(slot["item_id"] for slot in slots)
    excluded.update(row["item_id"] for row in carried)
    excluded.update(screener.active_buy_items(conn, now))
    excluded.update(screener.held_item_ids(conn, now))
    used = screener.load_limit_used(conn, now)
    return Account(
        stamp,
        expires,
        None,
        cash,
        bank,
        capital,
        max(0, free - reserved),
        reserved,
        tasks,
        excluded,
        used,
        preview,
    )


def buy_plan(
    chart,
    account,
    method,
    model,
    preview=None,
    *,
    sizing="single",
    seconds=4 * HOUR,
    skip_cheap=False,
):
    """A hypothetical wallet can never quietly substitute for a live snapshot."""
    params = settings.load_params()
    if preview is None:
        if account.reason:
            return []
        cash, capital, free = account.cash, account.capital, account.free
        used, excluded = account.used, account.excluded
    else:
        cash = capital = preview
        free = min(params.slots, 8 if params.members else 3)
        used, excluded = {}, BONDS
    if not cash or not free:
        return []
    forbidden = {chart.items[i].family for i in excluded if i in chart.items}
    allowances = {
        i: max(0, (v.limit or 0) - used.get(i, 0))
        for i, v in chart.items.items()
        if params.members or not v.members
    }
    orders = visit_rank.tickets(chart.menus, capital)
    if skip_cheap:
        orders = (ticket for ticket in orders if ticket.bid >= PRICE_STEP)
    ranking = visit_rank.ranked(orders, method, model)
    bounds = visit_sizes.capacities(chart.menus, capital, seconds, sizing)
    return visit_sizes.allocate(ranking, cash, free, forbidden, allowances, bounds, sizing)
