"""Python record and argument adapters for ge_core::positions."""

from collections.abc import Sequence
from dataclasses import dataclass

from ge_advisor.engine._bridge import call

from ge_advisor.engine.model import Bucket, Params

HOUR = 3600

BUCKET_S = 300

RECENT_S = 900

MIN_OBSERVATIONS = 2

COMEBACK = "buyers return to a price like this within 2 h about 3 times in 4"


@dataclass(frozen=True)
class PositionAdvice:
    break_even: int
    suggested_ask: int | None
    market: float | None
    verdict: str
    reasons: tuple[str, ...]
    numbers: dict[str, float | int | None]


@dataclass(frozen=True)
class CutCheck:
    loss: int
    loss_fraction: float
    age_h: float | None
    too_lossy: bool
    too_old: bool

    @property
    def cut(self) -> bool:
        return self.too_lossy or self.too_old


def cut_check(
    *, unit_cost: int, ask: int, exempt: bool, held_since: int | None, now: int, params: Params
) -> CutCheck:
    return CutCheck(**call("positions.cut_check", unit_cost, ask, exempt, held_since, now, params))


def market_ask(buckets: Sequence[Bucket], now: int) -> int | None:
    return call("positions.market_ask", buckets, now)


def recent_prices(buckets: Sequence[Bucket], side: str, now: int, since: int = 0) -> list[float]:
    return call("positions.recent_prices", buckets, side, now, since)


def advise_position(
    *,
    qty: int,
    avg_cost: int,
    held_since: int,
    now: int,
    buckets: Sequence[Bucket],
    params: Params,
    exempt: bool,
) -> PositionAdvice:
    result = call(
        "positions.advise_position", qty, avg_cost, held_since, now, buckets, params, exempt
    )
    result["reasons"] = tuple(result["reasons"])
    return PositionAdvice(**result)


def probable_fill(*, crossing: int | None, remaining: int, capture: float) -> str:
    return call("positions.probable_fill", crossing, remaining, capture)
