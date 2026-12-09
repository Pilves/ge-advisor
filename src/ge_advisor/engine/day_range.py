"""Where stock the owner holds, has just bought or has listed sits in its day's range (R26): the
instant-buy side, since that is what a sell fills against. Pure: buckets and `now` come in.

The day is the last 24 closed hourly buckets; the price now is the 15-min price's anchor (the
median instant-buy average of the 5m buckets that closed in the last 15 minutes, as
positions.market_ask, without its 1 gp). "Near the high" is the top NEAR_HIGH share of the day's
range: the fit period's choice of r26 s03 in 6 of its 8 near-high comparisons (0.1 / 0.2 / 0.3
tried).

Display only. R26 replayed what to do at such moments (49 days hourly with hold-out after 11-01,
and 9 days of 5m data; 2.5M positions): no action beat the shipped sell rule at every price of a
slot-hour (0 / 6.5K / 13K). Selling at the instant-sell price there lost 13-92K a position with
slot time free; raising the ask to the market won with slot time free and lost on dip positions
at 13K; lowering an ask that sat above the market tied or lost with slot time free and won from
6.5K on in the hourly replay.
"""

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ge_advisor.engine.features import HOUR
from ge_advisor.engine.model import Bucket
from ge_advisor.engine.positions import MIN_OBSERVATIONS, recent_prices

DAY_HOURS = 24
NEAR_HIGH = 0.1
MIN_HOURS = 6  # hours with instant-buys among the 24, as the dip scan's MIN_PRIOR


@dataclass(frozen=True)
class DayRange:
    low: int  # lowest hourly instant-buy average of the day, rounded
    high: int  # highest
    now: int  # the 15-min instant-buy price, rounded

    @property
    def near_high(self) -> bool:
        return self.high > self.low and self.now >= self.high - NEAR_HIGH * (self.high - self.low)


def day_range(
    hourly: Mapping[int, Bucket],
    known: frozenset[int],
    recent: Sequence[Bucket],
    now: int,
) -> DayRange | None:
    """The day's instant-buy range and the price now, or None without MIN_HOURS hours with
    instant-buys in the last 24 closed ones or without a 15-min price. `hourly` maps bucket start
    to bucket; only `known` (fetched, not suspect) hours count; `recent` are 5m buckets."""
    last = now // HOUR * HOUR - HOUR
    highs = [
        b.avg_high
        for g in range(last - (DAY_HOURS - 1) * HOUR, last + HOUR, HOUR)
        if g in known and (b := hourly.get(g)) is not None and b.avg_high is not None
    ]
    prices = recent_prices(recent, "sell", now)
    if len(highs) < MIN_HOURS or len(prices) < MIN_OBSERVATIONS:
        return None
    return DayRange(round(min(highs)), round(max(highs)), round(statistics.median(prices)))
