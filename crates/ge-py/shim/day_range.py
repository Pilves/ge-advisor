"""Python record and argument adapters for ge_core::day_range."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ge_advisor.engine._bridge import call

from ge_advisor.engine.model import Bucket

DAY_HOURS = 24

NEAR_HIGH = 0.1

MIN_HOURS = 6


@dataclass(frozen=True)
class DayRange:
    low: int
    high: int
    now: int

    @property
    def near_high(self) -> bool:
        return self.high > self.low and self.now >= self.high - NEAR_HIGH * (self.high - self.low)


def day_range(
    hourly: Mapping[int, Bucket], known: frozenset[int], recent: Sequence[Bucket], now: int
) -> DayRange | None:
    row = call("day_range.day_range", hourly, known, recent, now)
    return DayRange(**row) if row is not None else None
