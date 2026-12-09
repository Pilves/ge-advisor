"""Overnight, beside the eight bids: items at a dip, and what to do with stock you hold when you
log off (R8 study). Both compare the last closed hour with the item's own prior 24 hours of
hourly averages. Every input is an hourly bucket that ends at or before the decision hour.

Dip: the last hourly instant-sell average sits at least DIP_DEPTH under its median over the 24
hours before, and the item's own earlier dips (the same test, one per day, in the RECORD_DAYS
before) number at least RECORD_MIN, of which at least RECORD_RATE reached the sell target within
a day. Bid at that instant-sell average; sell at the prior-24 h median instant-buy less 1 gp. The
record is what separates dips that came back from falling knives: R8 found it held out of sample,
while how far or how fast the price fell, the weekday and the update window did not.

Held stock: if the last hourly instant-buy average sits at least HOLD_DEPTH under its prior-24 h
median, list at that median less 1 gp and leave it; otherwise list now at the going instant-buy
less 1 gp and follow the market. Never list under break-even when the cost is known (R9 §1.4;
R8 found the floor helps stock that is under water now). R8: across items there is no hour of
the day worth waiting for, and holding for a better price lost to selling now except in a dip.

Far under last week (R20 §5.2): a dip whose last instant-sell average is FAR_UNDER_WEEK or more
under its lagged-week median is a slide, not a dip; it is listed after the others, never vetoed.
"""

import math
import statistics
from collections.abc import Mapping
from dataclasses import dataclass

from ge_advisor.engine.features import HOUR
from ge_advisor.engine.model import Bucket
from ge_advisor.engine.tax import break_even_ask, off_round_ask

DAY = 24 * HOUR
DIP_DEPTH = 0.03
RECORD_DAYS = 14
RECORD_MIN = 3
RECORD_RATE = 0.8
HOLD_DEPTH = 0.03
MIN_PRIOR = 6  # hours with trades on the side in question among the prior 24
# A dip position shown must earn this share of the bankroll at its sell target, and this share of
# the last day's instant-buys at that price must cover this share of its quantity: the
# pessimistic touch capture over a sale window of a day.
PROFIT_SHARE = 0.001
SELL_CAPTURE = 0.2
SELL_SHARE = 0.8
# Held items are not screened for liquidity first, so their prior day must be fuller.
HELD_MIN_PRIOR = 12
# The lagged week a dip is compared with: hours [h - 168 h, h - 24 h) before the last closed hour
# h, at least WEEK_MIN_PRINTS of them with instant-sells. A dip 35% or more under its median (log
# gap >= -log 0.65) earned 5.1K less than other record-qualified dips in R20's hold-out (S31, 13%
# flagged, still +1.9K on average, so it ranks last rather than disappears; the fit-period gap was
# -2.1K +- 1.6K, so it may be a November effect). Reproduced on the 11-19 snapshot (r26 s01).
WEEK_FROM_H = 168
WEEK_TO_H = 24
WEEK_MIN_PRINTS = 48
FAR_UNDER_WEEK = -math.log(0.65)


@dataclass(frozen=True)
class Dip:
    bid: int
    ask: int  # sell target
    depth: float  # last instant-sell average vs its prior-24 h median (negative)
    dips: int  # earlier dips on record
    recovered: int  # of those, how many reached their sell target within a day
    # Instant-buy units in the last 24 hours, in hours whose average reached the sell target:
    # what the sell side has absorbed at that price.
    at_ask_units: int = 0
    # log(lagged-week median instant-sell / last instant-sell): how far under last week's level;
    # None with too few prints that week.
    depth_wk: float | None = None
    # The day's range, over the last 24 closed hours (the last one included): the lowest
    # instant-sell average, floored as the bid is, and the highest instant-buy average, rounded.
    day_low: int | None = None
    day_high: int | None = None

    @property
    def far_under_week(self) -> bool:
        return self.depth_wk is not None and self.depth_wk >= FAR_UNDER_WEEK - 1e-12

    @property
    def under_week(self) -> float | None:
        """Share under the lagged-week median (0.38 = 38% under), for the chip."""
        return None if self.depth_wk is None else 1 - math.exp(-self.depth_wk)


@dataclass(frozen=True)
class HeldCall:
    # "hold" (list at the 24 h median), "sell" (list at the going price) or "break_even" (either
    # of those would be under break-even: list at break-even)
    verdict: str
    ask: int  # the price to list at now
    going: int  # last hourly instant-buy average less 1 gp
    usual: int  # prior-24 h median instant-buy less 1 gp
    depth: float  # last instant-buy average vs that median


def _prior(by_ts: Mapping[int, Bucket], known: frozenset[int], h: int) -> list[Bucket]:
    return [b for g in range(h - DAY, h, HOUR) if g in known and (b := by_ts.get(g)) is not None]


def dip_at(by_ts: Mapping[int, Bucket], known: frozenset[int], h: int) -> tuple[float, int] | None:
    """(instant-sell average, sell target) when hour h is a dip, else None. Without the record:
    a cheap first test before loading two weeks of history."""
    b = by_ts.get(h) if h in known else None
    if b is None or b.avg_low is None:
        return None
    prior = _prior(by_ts, known, h)
    lows = [x.avg_low for x in prior if x.avg_low is not None]
    if len(lows) < MIN_PRIOR or b.avg_low > (1 - DIP_DEPTH) * statistics.median(lows):
        return None
    highs = [x.avg_high for x in prior if x.avg_high is not None]
    if len(highs) < MIN_PRIOR:
        return None
    return b.avg_low, round(statistics.median(highs)) - 1


def dip(by_ts: Mapping[int, Bucket], known: frozenset[int], t0: int) -> Dip | None:
    """The dip at decision hour t0 (the hour bucket t0 - 1 h is the last closed one), or None.
    An earlier dip counts only once its whole next day is known before t0."""
    h = t0 - HOUR
    now = dip_at(by_ts, known, h)
    if now is None:
        return None
    low, ask = now
    n = k = 0
    last = None
    # Up to h - DAY itself: that dip's next day ends with the last closed hour. (R8's replay and
    # the first version stopped an hour earlier and left that settled outcome out.)
    for g in range(h - RECORD_DAYS * DAY, h - DAY + HOUR, HOUR):
        if last is not None and g - last < DAY:
            continue
        past = dip_at(by_ts, known, g)
        if past is None:
            continue
        last = g
        n += 1
        k += any(
            (x := by_ts.get(g + i * HOUR)) is not None
            and g + i * HOUR in known
            and x.avg_high is not None
            and x.avg_high >= past[1]
            for i in range(1, 25)
        )
    if n < RECORD_MIN or k < RECORD_RATE * n:
        return None
    lows = [x.avg_low for x in _prior(by_ts, known, h) if x.avg_low is not None]
    at_ask = sum(
        b.high_vol
        for g in range(h - DAY + HOUR, h + HOUR, HOUR)
        if g in known and (b := by_ts.get(g)) is not None and (b.avg_high or 0) >= ask
    )
    week = [
        b.avg_low
        for g in range(h - WEEK_FROM_H * HOUR, h - WEEK_TO_H * HOUR, HOUR)
        if g in known and (b := by_ts.get(g)) is not None and b.avg_low is not None
    ]
    depth_wk = (
        math.log(statistics.median(week)) - math.log(low) if len(week) >= WEEK_MIN_PRINTS else None
    )
    day = [
        b
        for g in range(h - DAY + HOUR, h + HOUR, HOUR)
        if g in known and (b := by_ts.get(g)) is not None
    ]
    day_lows = [b.avg_low for b in day if b.avg_low is not None]
    day_highs = [b.avg_high for b in day if b.avg_high is not None]
    return Dip(
        math.floor(low),
        ask,
        low / statistics.median(lows) - 1,
        n,
        k,
        at_ask,
        depth_wk,
        math.floor(min(day_lows)),
        round(max(day_highs)),  # dip_at needs 6+ of them in the prior day
    )


def worth_showing(qty: int, unit_profit: int, at_ask_units: int, bankroll: int) -> bool:
    """A dip position worth a slot at the owner's scale: its profit at the sell target is at least
    PROFIT_SHARE of the bankroll, and SELL_CAPTURE of the last day's instant-buys at that price
    would have covered SELL_SHARE of it (R8 s16-s18: without these, the list was led by
    positions earning a few thousand gp; larger positions that cannot sell lost money)."""
    return (
        qty * unit_profit >= PROFIT_SHARE * max(0, bankroll)
        and SELL_CAPTURE * at_ask_units >= SELL_SHARE * qty
    )


def held_call(
    by_ts: Mapping[int, Bucket],
    known: frozenset[int],
    t0: int,
    cost: int | None = None,
    exempt: bool = False,
) -> HeldCall | None:
    """Sell now or hold, for stock held at decision hour t0 at average `cost` (None if unknown);
    None without enough recent trades."""
    h = t0 - HOUR
    b = by_ts.get(h) if h in known else None
    if b is None or b.avg_high is None:
        return None
    highs = [x.avg_high for x in _prior(by_ts, known, h) if x.avg_high is not None]
    if len(highs) < HELD_MIN_PRIOR:
        return None
    usual = statistics.median(highs)
    going, target = round(b.avg_high) - 1, round(usual) - 1
    if going < 1:
        return None
    depth = b.avg_high / usual - 1
    verdict, ask = ("hold", target) if depth <= -HOLD_DEPTH and target > going else ("sell", going)
    if cost is not None and ask < (floor := break_even_ask(cost, exempt)):
        verdict, ask = "break_even", floor
    return HeldCall(verdict, off_round_ask(ask, exempt), going, target, depth)
