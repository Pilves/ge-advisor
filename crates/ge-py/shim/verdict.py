"""Argument and record conversions for ge_core::verdict."""

from collections.abc import Sequence
from dataclasses import dataclass

from ge_advisor.engine._bridge import call as _native

from ge_advisor.engine.model import Bucket, Params

BUCKET_S = 300

FILLING_S = 600

RECENT_S = 900

LOOKBACK_S = 1800

DEAD_BUY_S = 900

DEAD_SELL_S = 1800

SELL_PATIENCE_S = 2 * 3600

RELIST_REST_S = 1800

RELIST_WINDOW_S = 1800

FINISHED = ("BOUGHT", "SOLD", "CANCELLED_BUY", "CANCELLED_SELL")

Latest = tuple[int | None, int | None, int | None, int | None]


@dataclass(frozen=True)
class Trade:
    at: int
    price: float


@dataclass(frozen=True)
class Call:
    """verdict: filling | at_market | behind | hold | cut | no_margin | no_trades | dead |
    window_over | life_over | bank | stale | no_price | personal_buy (active offers),
    buy_complete | sell_complete (finished slots), list | hold | cut | no_trades | stale
    (held items), banked (relist_call: units off the GE that stay off). action: None |
    "reprice" (move the offer to `price`) | "cancel" (free the slot) | "list" (sell `qty` at
    `price`) | "collect"."""

    verdict: str
    action: str | None = None
    price: int | None = None
    qty: int | None = None
    unit_profit: int | None = None
    total_gp: int | None = None
    break_even: int | None = None
    collect_gp: int | None = None
    collect_qty: int | None = None
    market: int | None = None
    market_age_s: int | None = None
    exit_price: int | None = None
    idle_s: int | None = None
    reasons: tuple[str, ...] = ()
    note: str | None = None
    basis: str | None = None
    collect_minimum: bool = False


def fund_bid_raise(call: Call, bid: int, escrow: int, cash: int) -> tuple[Call, int]:
    r, amount = _native("verdict.fund_bid_raise", call, bid, escrow, cash)
    return _result(r), amount


def trades(
    buckets: Sequence[Bucket], latest: Latest | None, *, fills: str, now: int
) -> list[Trade]:
    return [Trade(**d) for d in _native("verdict.trades", buckets, latest, fills, now)]


def is_finished(state: str, qty: int, filled: int) -> bool:
    return _native("verdict.is_finished", state, qty, filled)


def list_price(buckets: Sequence[Bucket], latest: Latest | None, now: int) -> Trade | None:
    r = _native("verdict.list_price", buckets, latest, now)
    return None if r is None else Trade(r["at"], int(r["price"]))


@dataclass(frozen=True)
class Exit:
    price: int
    basis: str
    at: int | None = None


def buy_exit(
    buckets: Sequence[Bucket], latest: Latest | None, quoted_ask: int | None, now: int
) -> Exit | None:
    r = _native("verdict.buy_exit", buckets, latest, quoted_ask, now)
    return None if r is None else Exit(**r)


def floor_gp(bid: int, params: Params) -> int:
    return _native("verdict.floor_gp", bid, params)


def slot_call(
    *,
    side: str,
    state: str,
    price: int,
    qty: int,
    filled: int,
    spent: int,
    placed_at: int,
    last_fill_at: int | None,
    now: int,
    buckets: Sequence[Bucket],
    latest: Latest | None,
    stale: bool,
    unit_cost: int | None,
    held_since: int | None,
    exempt: bool,
    params: Params,
    collected_qty: int | None = 0,
    collected_gp: int | None = 0,
    history: Sequence[Bucket] = (),
    placed_known: bool = True,
    quoted_ask: int | None = None,
    test_until: int | None = None,
    window_end: int | None = None,
    item_id: int | None = None,
    relist: bool = False,
) -> Call:
    exempt = bool(exempt)
    return _result(_native("verdict.slot_call", locals()))


def hold_step(params: Params, held_since: int | None, now: int) -> str | None:
    return _native("verdict.hold_step", params, held_since, now)


def life_ends_at(
    placed_at: int,
    params: Params,
    *,
    placed_known: bool = True,
    test_until: int | None = None,
    window_end: int | None = None,
) -> int | None:
    return _native("verdict.life_ends_at", placed_at, params, placed_known, test_until, window_end)


def held_call(
    *,
    qty: int,
    unit_cost: int | None,
    now: int,
    buckets: Sequence[Bucket],
    stale: bool,
    exempt: bool,
    held_since: int | None,
    params: Params,
    quoted_ask: int | None = None,
) -> Call:
    return _result(
        _native(
            "verdict.held_call",
            qty,
            unit_cost,
            now,
            buckets,
            stale,
            bool(exempt),
            held_since,
            params,
            quoted_ask,
        )
    )


def relist_call(
    *,
    qty: int,
    ask: int,
    unit_cost: int,
    banked_at: int,
    now: int,
    buckets: Sequence[Bucket],
    stale: bool,
    exempt: bool,
) -> tuple[Call, int]:
    r, score = _native(
        "verdict.relist_call", qty, ask, unit_cost, banked_at, now, buckets, stale, bool(exempt)
    )
    return _result(r), score


def last_reach(
    price: int, placed_at: int, now: int, buckets: Sequence[Bucket], latest: Latest | None
) -> int | None:
    return _native("verdict.last_reach", price, placed_at, now, buckets, latest)


def _sale_tax_bounds(limit: int, n: int, gross: int, exempt: bool) -> tuple[int, int]:
    return _native("verdict.sale_tax_bounds", limit, n, gross, bool(exempt))


def _result(data):
    data["reasons"] = tuple(data["reasons"])
    return Call(**data)
