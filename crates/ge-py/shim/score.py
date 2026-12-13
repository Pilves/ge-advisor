"""Python record and argument adapters for ge_core::score."""

from collections.abc import Sequence
from datetime import datetime as datetime

from ge_advisor.engine._bridge import call, candidate, numbers
from ge_advisor.engine._bridge import rank as _rank

from ge_advisor.engine import filters
from ge_advisor.engine.fill import touch_volume as touch_volume
from ge_advisor.engine.model import Bucket, Candidate, Context, ItemData, Params, UpdateWindow
from ge_advisor.engine.tax import off_round_ask

Numbers = dict[str, float | int | str | None]

DAY = 86400


def session_quotes(recent: Sequence[Bucket]) -> tuple[float, float, int, int] | None:
    return call("score.session_quotes", recent)


def in_update_window(now: int, hold_h: float, window: UpdateWindow) -> bool:
    return call("score.in_update_window", now, hold_h, window)


def _recent_stage(
    item: ItemData,
    params: Params,
    nums: Numbers,
    flags: list[str] | None = None,
    *,
    now: int | None = None,
) -> tuple[list[str], int | None, int | None, int | None]:
    res, updates, extra = call("score.recent_stage", item, params, now)
    nums.update(numbers(updates))
    if flags is not None:
        flags.extend(extra)
    return res


STALE_SPREAD_SHARE = 0.1


def fresh_quote(
    item: ItemData, med_low: float, med_high: float, bid: int, ask: int, *, now: int | None = None
) -> tuple[int, int, Numbers]:
    return call("score.fresh_quote", item, med_low, med_high, bid, ask, now)


def supported_exit(median_high: float | None, observations: int, joined: bool) -> int | None:
    return call("score.supported_exit", median_high, observations, joined)


JOIN_TICK_BP = 10

JOIN_MIN_UNIT_PROFIT = 1

PINNED_SHARE = (9, 10)

PINNED_MIN_BUCKETS = 6


def pinned(recent: Sequence[Bucket]) -> bool:
    return call("score.pinned", recent)


def join_quote(
    item: ItemData, params: Params, fresh: Numbers, bid: int, profit: int
) -> tuple[int, int] | None:
    return call("score.join_quote", item, params, fresh, bid, profit)


def prefilter(item: ItemData, params: Params, now: int | None = None) -> bool:
    return call("score.prefilter", item, params, now)


def baseline_stage(
    item: ItemData, params: Params, ctx: Context, nums: Numbers, flags: list[str] | None = None
) -> tuple[list[str], float]:
    res, updates, extra = call("score.baseline_stage", item, params, ctx)
    nums.update(numbers(updates))
    if flags is not None:
        flags.extend(extra)
    return res


_policy = (filters.sellers_dominated, filters.edge_under_move, off_round_ask)


def evaluate(item: ItemData, params: Params, ctx: Context) -> Candidate:
    if (filters.sellers_dominated, filters.edge_under_move, off_round_ask) == _policy:
        result = candidate(call("score.evaluate", item, params, ctx))
    else:
        _, bid, ask, profit = _recent_stage(item, params, {}, now=ctx.now)
        options = {}
        if bid is not None and ask is not None:
            options["shown_ask"] = off_round_ask(ask, item.exempt)
            options["seller_flags"] = list(filter(None, [filters.sellers_dominated(item.recent)]))
            options["edge_flags"] = list(
                filter(None, [filters.edge_under_move(item.recent, bid, profit)])
            )
        result = candidate(call("score.evaluate_with_options", item, params, ctx, options))
    # Research replays may supply fractional volumes. Keep their float JSON
    # type even when a sum happens to be a whole number.
    for key, field in (("xvol_buy", "low_vol"), ("xvol_sell", "high_vol")):
        if type(result.numbers.get(key)) is int and any(
            type(getattr(b, field)) is float for b in item.recent
        ):
            result.numbers[key] = float(result.numbers[key])
    return result


def rank_plan(
    cands: Sequence[Candidate],
    params: Params,
    ctx: Context,
    free_slots: int | None = None,
    mode: str = "session",
) -> tuple[list[Candidate], dict]:
    if free_slots is None and mode == "session":
        return _rank("score.rank_at_capacity", cands, params, ctx)
    return _rank("score.rank_plan", cands, params, ctx, free_slots, mode)
