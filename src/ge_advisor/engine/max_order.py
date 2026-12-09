"""Flip now: one slot-sized offer per free GE slot, ranked by expected sales this session with
unsold stock left resting (R4), plus the volume-flip list."""

import math
from collections.abc import Sequence
from dataclasses import replace

from ge_advisor.engine.features import BUCKET_5M, HOUR
from ge_advisor.engine.model import Candidate, Context, ItemData, Params

# R2 (341 decision times, 20M over 8 slots, 2 h sessions; REPORT.md "Recommended quote rule,
# scoring rule and filters"). Full-week fits of the bucket-level fill model; the half-week fits
# were 0.769/0.761 and 0.555/0.535. Refit them on real fills when R1 has data.
BETA = 0.765  # realised / forecast units bought
ALPHA = 0.545  # realised / forecast units sold, of min(bought, forecast sell flow)
# Ranking always assumes this capture of crossing volume: R4 selected the rule with it.
# Profit levels, not the ranking, depend on the true fill rate.
RANK_CAPTURE = 0.1
# A pick must expect to sell at least one whole unit and 5% of its order this session.
# R7: the rank's crossing volume can count on prints a fresh bid will not reach (one dumped print
# set a 90% "margin"); this floor removed every such #1 pick and beat a one-unit floor on TRAIN.
MAX_ORDER_PER_SOLD_UNIT = 20
VOLUME_FLIP_ROWS = 10


def selection_key(candidate: Candidate) -> tuple[str, int]:
    """A verified allowance family or an independent item, in separate key namespaces."""
    if candidate.buy_limit_group is not None:
        return "group", candidate.buy_limit_group
    return "item", candidate.item_id


def plan_slots(params: Params, ctx: Context) -> int:
    slots = params.slots if ctx.slots is None else ctx.slots
    return max(0, slots if params.members else min(slots, 3))


def slot_cash(params: Params, ctx: Context) -> int:
    """One slot's even share of the cash budget."""
    return max(0, ctx.liquid) // max(1, plan_slots(params, ctx))


def slot_numbers(item: ItemData, bid: int, params: Params, ctx: Context) -> dict:
    """q_slot: one slot's share of cash, capped by the known remaining allowance."""
    if item.buy_limit is None:
        raise ValueError("maximum order requires a known buy limit")
    cash = slot_cash(params, ctx)
    cash_qty = cash // bid
    remaining = max(0, item.buy_limit - item.limit_used)
    return {
        "max_order": 1,
        "cash_per_slot": cash,
        "cash_qty_cap": cash_qty,
        "buy_limit": item.buy_limit,
        "limit_remaining": remaining,
        "q_slot": min(cash_qty, remaining),
    }


def handoff(
    now: int, horizon_h: float, reaction_minutes: float, tz: str, bid_life_min: float = 0.0
) -> dict | None:
    """The handoff R2 replayed: the buy rests for half
    of the whole five-minute buckets after the decision, then is cancelled; after the reaction
    gap the ask rests until the session ends. The phases are the shares of the horizon that
    each leg's expected flow covers (11/24 each for 2 h and a 5 minute reaction). A positive
    `bid_life_min` (Params) rests the buy for that many minutes in whole buckets instead, at
    least one, leaving the sell at least one."""
    end = now + round(horizon_h * HOUR)
    first = (now // BUCKET_5M + 1) * BUCKET_5M
    stop = end // BUCKET_5M * BUCKET_5M
    delay = math.ceil(reaction_minutes * 60)
    gap = math.ceil(delay / BUCKET_5M)
    usable = (stop - first) // BUCKET_5M - gap
    buy_n = usable // 2
    if bid_life_min > 0:
        buy_n = min(usable - 1, max(1, math.floor(bid_life_min * 60 / BUCKET_5M)))
    sell_n = usable - buy_n
    if buy_n < 1 or sell_n < 1:
        return None
    buy_end = first + buy_n * BUCKET_5M
    buckets = horizon_h * HOUR / BUCKET_5M
    return {
        "buy_end_at": buy_end,
        "sell_start_at": buy_end + delay,
        "sell_end_at": end,
        "schedule_tz": tz,
        "hold_h": (end - now) / HOUR,
        "buy_window_h": buy_n * BUCKET_5M / HOUR,
        "exit_window_h": sell_n * BUCKET_5M / HOUR,
        "buy_phase": buy_n / buckets,
        "sell_phase": sell_n / buckets,
    }


def ep2(qty: float, unit_profit: int, e_buy: float, e_sell: float) -> dict:
    """Expected profit with unsold stock left resting at the ask: B = min(q, beta E_buy) bought,
    C = alpha min(B, E_sell) sold this session, EP = unit profit x C. Units still unsold cost
    nothing here because the owner rests the sell rather than dumping it; R2's dump charge got
    the owner's real trades wrong in sign (R4 §4)."""
    bought = min(qty, BETA * e_buy)
    sold = ALPHA * min(bought, e_sell)
    return {"B": bought, "C": sold, "EP": unit_profit * sold}


def leg_time_h(qty: float, rate: float) -> float:
    """Hours for `qty` units to fill at `rate` units per hour. Single offers fill lumpily; this
    is the average pace."""
    if qty <= 0:
        return 0.0
    if rate <= 0:
        return math.inf
    return qty / rate


def size_numbers(c: Candidate, qty: int, params: Params) -> dict:
    """Everything that depends on the offered quantity, at the touch curve. The lead number,
    session_profit, is unit profit x whole units expected sold this session: integer gp. Both
    legs fill at beta x the curve's pace: in R7 the simulator realised 0.71 (buy) and 0.79 (sell)
    of the curve's forecast, and these expected units sold came to 1.08x the simulated ones."""
    n = c.numbers
    shown = ep2(qty, c.unit_profit, n["E_buy"], n["E_sell"])
    sold = math.floor(shown["C"])
    session_profit = c.unit_profit * sold
    buy_h = leg_time_h(qty, BETA * n["touch_rate_buy"])
    sell_h = leg_time_h(qty, BETA * n["touch_rate_sell"])
    if params.bid_life_min > 0:
        # The bid is cancelled at the end of its life, so it holds the slot at most that long;
        # then the units it is expected to have bought sell.
        buy_h = min(buy_h, params.bid_life_min / 60)
        sell_h = leg_time_h(shown["B"], BETA * n["touch_rate_sell"])
    numbers = {
        "offer_qty": qty,
        "capital_tied": c.bid * qty,
        "profit_if_filled": qty * c.unit_profit,
        "expected_bought_qty": shown["B"],
        "expected_completed_qty": shown["C"],
        "expected_sold_units": sold,
        "credited_qty": shown["C"],
        "expected_unsold_qty": shown["B"] - shown["C"],
        "expected_unsold_cost": (shown["B"] - shown["C"]) * c.bid,
        "session_profit": session_profit,
        "ep": session_profit,
        "gross": session_profit,
        "buy_time_h": buy_h,
        "sell_time_h": sell_h,
        "cycle_h": buy_h + params.reaction_minutes / 60 + sell_h,
    }
    if type(n.get("exit_loss_per_unit")) is int:
        numbers["exit_loss"] = qty * n["exit_loss_per_unit"]
    return numbers


def resize(c: Candidate, qty: int, bound: str, params: Params) -> Candidate:
    numbers = {**c.numbers, **size_numbers(c, qty, params), "quantity_bound": bound}
    capital = c.bid * qty
    return replace(
        c,
        qty=qty,
        capital_tied=capital,
        ep=numbers["ep"],
        ep_per_capital=numbers["ep"] / capital if capital else 0.0,
        t_roundtrip_h=numbers["cycle_h"],
        numbers=numbers,
    )


def rank_ep(c: Candidate) -> float:
    value = c.numbers.get("rank_ep", c.ep)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return -math.inf
    return value


def rank_key(c: Candidate) -> tuple[float, int]:
    """By rank_ep, or by rank_ep per hour in the slot when Params.rank_hold_floor_h set it."""
    per_hour = c.numbers.get("rank_per_hold_h")
    return -(rank_ep(c) if per_hour is None else per_hour), c.item_id


def session_qty_cap(order: Candidate) -> int:
    """The largest order consistent with the 5% floor at the maximum forecast sales volume."""
    n = order.numbers
    limit = n.get("limit_remaining", order.qty)
    sold = ep2(limit, order.unit_profit, n["E_buy"], n["E_sell"])["C"]
    return math.floor(sold) * MAX_ORDER_PER_SOLD_UNIT


def water_fill(orders: Sequence[Candidate], pool: int) -> list[int]:
    """Split cash evenly, handing back any excess at the buy limit or session sales floor."""
    caps = [min(o.numbers.get("limit_remaining", o.qty), session_qty_cap(o)) for o in orders]
    qty = [0] * len(orders)
    open_, left = list(range(len(orders))), pool
    while open_:
        share = left // len(open_)
        capped = [i for i in open_ if caps[i] * orders[i].bid <= share]
        if not capped:
            for i in open_:
                qty[i] = share // orders[i].bid
            break
        for i in capped:
            qty[i] = caps[i]
            left -= caps[i] * orders[i].bid
            open_.remove(i)
    return qty


def top_offers(cands: Sequence[Candidate], n: int) -> list[Candidate]:
    """The first `n` passed offers by ranking EP2 (ties to the lower item id) with a quantity and
    a positive score, at most one per item or shared buy-limit family."""
    chosen: list[Candidate] = []
    taken = set()
    for c in sorted((c for c in cands if c.passed), key=rank_key):
        if len(chosen) >= n:
            break
        if c.qty <= 0 or rank_ep(c) <= 0 or selection_key(c) in taken:
            continue
        chosen.append(c)
        taken.add(selection_key(c))
    return chosen


def plan(
    cands: Sequence[Candidate], params: Params, ctx: Context, slots: int
) -> tuple[list[Candidate], dict]:
    """The top_offers for `slots` free slots. Each selected offer starts at one slot's share of
    cash; cash the buy limit or session sales floor leaves unused moves to other selected offers.
    Cash of slots left empty stays unallocated. Unselected offers keep their one-slot sizing."""
    slots = max(0, slots)
    passed = sorted((c for c in cands if c.passed), key=rank_key)
    chosen = top_offers(passed, slots)
    sized = water_fill(chosen, slot_cash(params, ctx) * len(chosen))
    picked = {}
    for c, qty in zip(chosen, sized, strict=True):
        bound = (
            "buy limit"
            if qty == c.numbers.get("limit_remaining")
            else "expected session sales"
            if qty == session_qty_cap(c)
            else "plan cash"
            if qty > c.qty
            else "cash"
        )
        picked[c.item_id] = replace(resize(c, qty, bound, params), selected=True)
    ranked = [picked.get(c.item_id, replace(c, selected=False)) for c in passed]
    selected = [c for c in ranked if c.selected]
    budget = max(0, ctx.liquid)
    capital = sum(c.capital_tied for c in selected)
    meta = {
        "plan_min_ep": 0.0,
        "plan_ep_before_minimum": math.fsum(c.ep for c in selected),
        "plan_below_minimum": False,
        "plan_budget": budget,
        "plan_slots": slots,
        "plan_selected": len(selected),
        "plan_capital": capital,
        "plan_profit_if_filled": sum(c.qty * (c.unit_profit or 0) for c in selected),
        "plan_ep": math.fsum(c.ep for c in selected),
        "plan_rank_ep": math.fsum(rank_ep(c) for c in selected),
        "plan_budget_used": capital / budget if budget else 0.0,
    }
    return ranked + [c for c in cands if not c.passed], meta


def volume_flips(
    cands: Sequence[Candidate], params: Params, ctx: Context, rows: int = VOLUME_FLIP_ROWS
) -> list[dict]:
    """High-volume items to buy at the full remaining limit (or what all cash affords) and sell
    quickly. Each side must recently trade `volume_flip_turnover` times the order per hour, so the
    fill is quick largely whatever the capture, and the thinner side at least
    `volume_flip_min_units_h` units per hour, so a tiny order of a thinly traded item does not
    qualify through its size alone. Same filters as the plan except its margin floor; rows under
    `volume_flip_min_margin` after tax are hidden, since those lost money for real (R4 §1, §6).
    Independent of the plan: planned items may appear too."""
    budget = max(0, ctx.liquid)
    out = []
    for c in cands:
        n = c.numbers
        if not n.get("volume_flip_ok") or not c.bid or n.get("limit_remaining") is None:
            continue
        max_buy = min(n["limit_remaining"], budget // c.bid)
        need = max(params.volume_flip_turnover * max_buy, params.volume_flip_min_units_h)
        if max_buy < 1 or min(n["hourly_buy_vol"], n["hourly_sell_vol"]) < need:
            continue
        if c.unit_profit < params.volume_flip_min_margin * c.bid:
            continue
        sized = size_numbers(c, max_buy, params)
        if sized["session_profit"] <= 0:
            continue  # no whole unit expected to sell this session
        out.append(
            {
                "item_id": c.item_id,
                "name": c.name,
                "bid": c.bid,
                "ask": c.ask,
                "unit_profit": c.unit_profit,
                "max_buy": max_buy,
                "quantity_bound": "buy limit" if max_buy == n["limit_remaining"] else "cash",
                "cost": c.bid * max_buy,
                "quick_profit": max_buy * c.unit_profit,
                "session_profit": sized["session_profit"],
                "sold": sized["expected_sold_units"],
                "ep": sized["session_profit"],
                "roi": c.unit_profit / c.bid,
                "buy_time_h": sized["buy_time_h"],
                "sell_time_h": sized["sell_time_h"],
                "cycle_h": sized["cycle_h"],
                "hourly_buy_vol": n["hourly_buy_vol"],
                "hourly_sell_vol": n["hourly_sell_vol"],
                "buy_limit": n["buy_limit"],
                "limit_remaining": n["limit_remaining"],
                "flags": c.flags,
                "in_plan": c.selected,
                "quote_join": n.get("quote_join", 0),
            }
        )
    out.sort(key=lambda r: (-r["quick_profit"], r["item_id"]))
    return out[:rows]
