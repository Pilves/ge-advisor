"""Python record and argument adapters for ge_core::overnight_rule."""

from collections.abc import Mapping, Sequence
from functools import lru_cache

from ge_advisor.engine._bridge import call, candidate
from ge_advisor.engine._bridge import rank as _rank

from ge_advisor.engine.features import HOUR
from ge_advisor.engine.model import Bucket, Candidate, Context, ItemData, Params

UNITS_PER_CAPTURE = 5

SCORE_CAPTURE = 1 / UNITS_PER_CAPTURE

LIMIT_WINDOW = 4 * HOUR

EVENING_HOURS = 4

TRAIL_DAYS = 7

MIN_TURNOVER_SHARE = 0.5

MIN_TWO_SIDED = 0.5

MIN_KNOWN_HOURS = 24

MAX_Z = 3.0

MAX_VOLUME_SPIKE = 3.0

MIN_NIGHTS = 7

EXIT_KNOWN_SHARE = 0.8

NO_EXIT_MARK = 0.05


def net(price: float, exempt: bool) -> int:
    return call("overnight_rule.net", price, exempt)


def horizon_limit_qty(
    limit: int, used: int, now: int, buy_end: int, reset_at: int | None = None
) -> int:
    return call("overnight_rule.horizon_limit_qty", limit, used, now, buy_end, reset_at)


def _night_bought(
    by_ts: Mapping[int, Bucket],
    buy_hours: Sequence[int],
    bid: int,
    qty: int,
    limit: int,
    used: int,
    reset_at: int,
) -> int:
    return call("overnight_rule.night_bought", by_ts, buy_hours, bid, qty, limit, used, reset_at)


def night_pnl(
    by_ts: Mapping[int, Bucket],
    exempt: bool,
    t: int,
    buy_hours: Sequence[int],
    exit_hours: Sequence[int],
    known: frozenset[int],
    depth: float,
    limit: int,
    qty: int,
    *,
    used: int = 0,
    reset_after: int = LIMIT_WINDOW,
) -> tuple[float, bool] | None:
    return call(
        "overnight_rule.night_pnl",
        by_ts,
        exempt,
        t,
        buy_hours,
        exit_hours,
        known,
        depth,
        limit,
        qty,
        used,
        reset_after,
    )


@lru_cache(maxsize=8)
def usable_nights(
    decision_at: int, params: Params, tz: str, known: frozenset[int]
) -> tuple[tuple[int, range, range], ...]:

    def hours(row):
        return range(row[0], row[-1] + HOUR, HOUR) if row else range(0, 0, HOUR)

    return tuple(
        (
            (t, hours(buy), hours(sell))
            for t, buy, sell in call("overnight_rule.usable_nights", decision_at, params, tz, known)
        )
    )


def evaluate(
    item: ItemData, params: Params, ctx: Context, standing_qty: int | None = None
) -> Candidate:
    return candidate(call("overnight_rule.evaluate", item, params, ctx, standing_qty))


def plan(
    cands: Sequence[Candidate], params: Params, ctx: Context, slots: int
) -> tuple[list[Candidate], dict]:
    return _rank("overnight_rule.plan", cands, params, ctx, slots)
