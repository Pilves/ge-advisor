"""Python record and argument adapters for ge_core::max_order."""

from collections.abc import Sequence

from ge_advisor.engine._bridge import call, candidate
from ge_advisor.engine._bridge import rank as _rank

from ge_advisor.engine.model import Candidate, Context, ItemData, Params

BETA = 0.765

ALPHA = 0.545

RANK_CAPTURE = 0.1

MAX_ORDER_PER_SOLD_UNIT = 20

VOLUME_FLIP_ROWS = 10


def selection_key(candidate: Candidate) -> tuple[str, int]:
    return call("max_order.selection_key", candidate)


def plan_slots(params: Params, ctx: Context) -> int:
    return call("max_order.plan_slots", params, ctx)


def slot_cash(params: Params, ctx: Context) -> int:
    return call("max_order.slot_cash", params, ctx)


def slot_numbers(item: ItemData, bid: int, params: Params, ctx: Context) -> dict:
    return call("max_order.slot_numbers", item, bid, params, ctx)


def handoff(
    now: int, horizon_h: float, reaction_minutes: float, tz: str, bid_life_min: float = 0.0
) -> dict | None:
    return call("max_order.handoff", now, horizon_h, reaction_minutes, tz, bid_life_min)


def ep2(qty: float, unit_profit: int, e_buy: float, e_sell: float) -> dict:
    return call("max_order.ep2", qty, unit_profit, e_buy, e_sell)


def leg_time_h(qty: float, rate: float) -> float:
    return call("max_order.leg_time_h", qty, rate)


def size_numbers(c: Candidate, qty: int, params: Params) -> dict:
    return call("max_order.size_numbers", c, qty, params)


def resize(c: Candidate, qty: int, bound: str, params: Params) -> Candidate:
    return candidate(call("max_order.resize", c, qty, bound, params))


def rank_ep(c: Candidate) -> float:
    return call("max_order.rank_ep", c)


def rank_key(c: Candidate) -> tuple[float, int]:
    return call("max_order.rank_key", c)


def session_qty_cap(order: Candidate) -> int:
    return call("max_order.session_qty_cap", order)


def water_fill(orders: Sequence[Candidate], pool: int) -> list[int]:
    return call("max_order.water_fill", orders, pool)


def top_offers(cands: Sequence[Candidate], n: int) -> list[Candidate]:
    by_id = {c.item_id: c for c in cands}
    return [by_id[c["item_id"]] for c in call("max_order.top_offers", cands, n)]


def plan(
    cands: Sequence[Candidate], params: Params, ctx: Context, slots: int
) -> tuple[list[Candidate], dict]:
    return _rank("max_order.plan", cands, params, ctx, slots)


def volume_flips(
    cands: Sequence[Candidate], params: Params, ctx: Context, rows: int = VOLUME_FLIP_ROWS
) -> list[dict]:
    flips = call("max_order.volume_flips", cands, params, ctx, rows)
    for flip in flips:
        flip["flags"] = tuple(flip["flags"])
    return flips
