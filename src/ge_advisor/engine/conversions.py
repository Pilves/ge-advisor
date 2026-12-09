"""Conversions paying unusually well against their own normal (R27; DECISIONS #141: clicking
methods are shown only when one is unusually high, never as a standing list).

A reading is one conversion's after-tax margin per action at one closed hour's prices, in its leg
mode: a bought input rests at the newest instant-sell + 1 ("P") or crosses at the instant-buy
average ("X"); a sold output rests at the instant-buy - 1 or crosses at the instant-sell average.
Consumables (runes, vials, cheap secondary inputs) cost their last instant-buy within a day;
byproducts sell at their last instant-sell. Every quoted leg must have traded in that hour.

An hour fires when the reading is positive and at least 1% of the cost, above the 95th percentile
of the conversion's own readings over the 14 days before (>= 120 of them), at most 3x their median
(a bigger jump was mostly a bad print), every leg traded at least half its usual hourly volume in
that hour and the one before, and the extra over the median for one position is at least 3% of the
bankroll. The alert needs the newest closed hour and the one before it to fire. A position is what
R17's replay sized: the buy limit, 2 h of the buy legs' and 5 h of the sell legs' volume a resting
quote captures, 6 h of clicking and one slot's share of the bankroll.

Integer gp throughout; fractional quantities (Superglass Make's 28.8 glass a cast) and the trailing
statistics are exact fractions, never floats.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from ge_advisor.engine.model import Bucket
from ge_advisor.engine.tax import net_proceeds

HOUR = 3600
WINDOW_H = 336  # the conversion's normal: its readings over the 14 days before the hour
MIN_READINGS = 120
QUANTILE_PERCENT = 95
MIN_MARGIN_PERCENT = 1  # R17's entry rule: margin at least 1% of the cost per action
MAX_JUMP = 3  # a reading over 3x its median is treated as a bad print (R27 c05)
MIN_VOLUME_SHARE = Fraction(1, 2)  # each leg traded >= half its usual hourly volume
EXCESS_PERCENT = 3  # extra gp over normal for one position, as a share of the bankroll
POSITION_SLOTS = 8  # a position gets one slot's share of the bankroll
PRICE_FRESH_H = 24  # consumable and byproduct prices: their last trade within a day
VOLUME_TRAIL_H = 24
BUY_H, SELL_H, CLICK_H = 2, 5, 6  # R17's hourly protocol: buys rest 2 h, sells 5 h, 6 h of clicks
# Share of a side's hourly volume a quote at the touch captures (R8's hourly fill curve at 0 bp).
TOUCH_BUY, TOUCH_SELL = Fraction(415, 1000), Fraction(420, 1000)


Qty = int | Fraction


@dataclass(frozen=True)
class Leg:
    item_id: int
    name: str
    qty: Qty


@dataclass(frozen=True)
class Conversion:
    key: str
    name: str
    action: str
    legs: str  # buy mode then sell mode: "P" rests at the touch, "X" crosses
    inputs: tuple[Leg, ...]  # bought in the buy mode; their volume caps a position
    consumables: tuple[Leg, ...]  # bought at the instant-buy price as they are used
    outputs: tuple[Leg, ...]  # sold in the sell mode
    byproducts: tuple[Leg, ...]  # sold at the instant-sell price
    coins_out: int  # coins each action pays (high alchemy)
    actions_per_hour: int
    requirements: str
    source: str

    @property
    def items(self) -> frozenset[int]:
        legs = self.inputs + self.consumables + self.outputs + self.byproducts
        return frozenset(leg.item_id for leg in legs)


Series = Mapping[int, Mapping[int, Bucket]]  # item_id -> hour ts -> known, non-suspect bucket


@dataclass(frozen=True)
class Quote:
    """One action at one hour's prices: what each leg costs or pays, per unit."""

    buy: tuple[int, ...]  # per input
    consumables: tuple[int, ...]
    sell: tuple[int, ...]  # per output, before tax
    cost: Qty
    margin: Qty  # after tax


@dataclass(frozen=True)
class Reading:
    """One conversion at one closed hour, everything the alert needs but the bankroll."""

    ts: int
    quote: Quote
    readings: int  # readings in the trailing window
    median: Qty | None
    above_quantile: bool
    volume_ok: bool
    caps: Fraction | None  # actions a position takes before the cash cap; None = no cap


def _bucket(series: Series, item_id: int, ts: int) -> Bucket | None:
    return series.get(item_id, {}).get(ts)


def _last(series: Series, item_id: int, ts: int, side: str) -> float | None:
    """The side's average in the newest hour within PRICE_FRESH_H that traded."""
    rows = series.get(item_id, {})
    for h in range(ts, ts - (PRICE_FRESH_H + 1) * HOUR, -HOUR):
        b = rows.get(h)
        price = None if b is None else (b.avg_high if side == "high" else b.avg_low)
        if price is not None:
            return price
    return None


def quote(c: Conversion, series: Series, ts: int, exempt: frozenset[int]) -> Quote | None:
    """The action at the hour `ts` (a closed bucket), or None if a quoted leg did not trade."""
    buy = []
    for leg in c.inputs:
        b = _bucket(series, leg.item_id, ts)
        if c.legs[0] == "P":
            price = None if b is None or b.avg_low is None else round(b.avg_low) + 1
        else:
            price = None if b is None or b.avg_high is None else math.ceil(b.avg_high)
        if price is None or price <= 0:
            return None
        buy.append(price)
    sell = []
    for leg in c.outputs:
        b = _bucket(series, leg.item_id, ts)
        if c.legs[1] == "P":
            price = None if b is None or b.avg_high is None else round(b.avg_high) - 1
        else:
            price = None if b is None or b.avg_low is None else math.floor(b.avg_low)
        if price is None or price <= 0:
            return None
        sell.append(price)
    used = []
    for leg in c.consumables:
        price = _last(series, leg.item_id, ts, "high")
        if price is None or price <= 0:
            return None
        used.append(math.ceil(price))
    revenue: Qty = c.coins_out
    for leg in c.byproducts:
        price = _last(series, leg.item_id, ts, "low")
        if price is not None:
            revenue += net_proceeds(math.floor(price), leg.item_id in exempt) * leg.qty
    cost = sum(p * leg.qty for p, leg in zip(buy, c.inputs, strict=True))
    cost += sum(p * leg.qty for p, leg in zip(used, c.consumables, strict=True))
    for p, leg in zip(sell, c.outputs, strict=True):
        revenue += net_proceeds(p, leg.item_id in exempt) * leg.qty
    return Quote(tuple(buy), tuple(used), tuple(sell), cost, revenue - cost)


def median(values: Sequence[Qty]) -> Qty:
    xs = sorted(values)
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else Fraction(xs[mid - 1] + xs[mid], 2)


def percentile(values: Sequence[Qty], percent: int) -> Qty:
    """Linear interpolation between closest ranks (numpy's default), exactly."""
    xs = sorted(values)
    pos = Fraction(percent * (len(xs) - 1), 100)
    lo = math.floor(pos)
    if lo + 1 >= len(xs):
        return xs[-1]
    return xs[lo] + (xs[lo + 1] - xs[lo]) * (pos - lo)


def _volume(b: Bucket | None, side: str) -> int:
    return 0 if b is None else (b.low_vol if side == "low" else b.high_vol)


def _leg_sides(c: Conversion) -> list[tuple[int, str]]:
    """Each bought or sold leg with the side of the market its quote waits on or takes."""
    buy = "low" if c.legs[0] == "P" else "high"
    sell = "high" if c.legs[1:2] == "P" else "low"
    return [(leg.item_id, buy) for leg in c.inputs] + [(leg.item_id, sell) for leg in c.outputs]


def _volume_share(series: Series, item_id: int, side: str, ts: int) -> Fraction | None:
    """The hour's volume over the median of the WINDOW_H hours before it that traded."""
    rows = series.get(item_id, {})
    past = [_volume(rows.get(ts - k * HOUR), side) for k in range(1, WINDOW_H + 1)]
    traded = [v for v in past if v > 0]
    if not traded:
        return None
    return Fraction(_volume(rows.get(ts), side)) / median(traded)


def volume_ok(c: Conversion, series: Series, ts: int) -> bool:
    """Every leg traded at least MIN_VOLUME_SHARE of its usual volume this hour and the last."""
    for item_id, side in _leg_sides(c):
        for h in (ts, ts - HOUR):
            share = _volume_share(series, item_id, side, h)
            if share is None or share < MIN_VOLUME_SHARE:
                return False
    return True


def caps(c: Conversion, series: Series, ts: int, limits: Mapping[int, int]) -> Fraction | None:
    """Actions one position can take before the cash cap: the buy limit per 4 h, 2 h of what a
    resting bid (or crossing) captures on each input, 5 h of what a resting ask (or crossing)
    captures on each output, from the last day's volumes, and 6 h of clicking."""
    out: list[Fraction] = [Fraction(c.actions_per_hour * CLICK_H)]
    for leg in c.inputs + c.consumables:
        if limits.get(leg.item_id):
            out.append(Fraction(limits[leg.item_id]) / leg.qty)

    def per_hour(item_id: int, side: str) -> Fraction:
        rows = series.get(item_id, {})
        total = sum(_volume(rows.get(ts - k * HOUR), side) for k in range(VOLUME_TRAIL_H))
        return Fraction(total, VOLUME_TRAIL_H)

    for leg in c.inputs:
        if c.legs[0] == "P":
            out.append(BUY_H * TOUCH_BUY * per_hour(leg.item_id, "low") / leg.qty)
        else:
            out.append(BUY_H * per_hour(leg.item_id, "high") / leg.qty)
    for leg in c.outputs:
        if c.legs[1] == "P":
            out.append(SELL_H * TOUCH_SELL * per_hour(leg.item_id, "high") / leg.qty)
        else:
            out.append(SELL_H * per_hour(leg.item_id, "low") / leg.qty)
    return min(out)


def readings(
    c: Conversion, series: Series, ts: int, limits: Mapping[int, int], exempt: frozenset[int]
) -> tuple[Reading | None, Reading | None]:
    """The conversion at the closed hour `ts` and at the hour before it, each against its own
    previous WINDOW_H hours."""
    span = range(ts - (WINDOW_H + 1) * HOUR, ts + 1, HOUR)
    quotes = {h: quote(c, series, h, exempt) for h in span}
    return (
        _reading(c, series, ts, quotes, limits),
        _reading(c, series, ts - HOUR, quotes, limits),
    )


def _reading(
    c: Conversion,
    series: Series,
    ts: int,
    quotes: Mapping[int, Quote | None],
    limits: Mapping[int, int],
) -> Reading | None:
    q = quotes[ts]
    if q is None:
        return None
    past = [p.margin for k in range(1, WINDOW_H + 1) if (p := quotes[ts - k * HOUR]) is not None]
    usable = len(past) >= MIN_READINGS
    return Reading(
        ts=ts,
        quote=q,
        readings=len(past),
        median=median(past) if usable else None,
        above_quantile=usable and q.margin > percentile(past, QUANTILE_PERCENT),
        volume_ok=volume_ok(c, series, ts),
        caps=caps(c, series, ts, limits),
    )


def can_reach_floor(q: Quote | None) -> bool:
    """Necessary, bankroll-independent condition for a quote to fire.

    The jump guard requires median >= margin / MAX_JUMP. At most bankroll / POSITION_SLOTS
    is invested, so even with unlimited liquidity the extra cannot exceed that investment
    times (margin - margin / MAX_JUMP) / cost. Equality must advance to the full scan.
    """
    return q is not None and (
        100 * q.margin * (MAX_JUMP - 1) >= EXCESS_PERCENT * POSITION_SLOTS * MAX_JUMP * q.cost
    )


def position_actions(r: Reading, bankroll: int) -> int:
    """Actions in the position the threshold is judged on: `caps`, and one slot's share of the
    bankroll."""
    cash = Fraction(max(0, bankroll) // POSITION_SLOTS) / r.quote.cost
    return math.floor(min(cash, r.caps) if r.caps is not None else cash)


def fires(r: Reading | None, bankroll: int) -> bool:
    if r is None or r.median is None or r.median <= 0:
        return False
    m = r.quote.margin
    return (
        m > 0
        and 100 * m >= MIN_MARGIN_PERCENT * r.quote.cost
        and r.above_quantile
        and m <= MAX_JUMP * r.median
        and r.volume_ok
        and (n := position_actions(r, bankroll)) >= 1  # no bankroll known: nothing to size
        and 100 * (m - r.median) * n >= EXCESS_PERCENT * bankroll
    )


def unusual(now_reading: Reading | None, before: Reading | None, bankroll: int) -> bool:
    """The alert: the newest closed hour and the hour before it both fire."""
    return (
        now_reading is not None
        and before is not None
        and before.ts == now_reading.ts - HOUR
        and fires(now_reading, bankroll)
        and fires(before, bankroll)
    )


def actions_allowed(c: Conversion, cost: Qty, coins: int, limit_left: Mapping[int, int]) -> int:
    """How many actions the coins and what is left of each bought leg's buy limit allow."""
    out = Fraction(max(0, coins)) / cost
    for leg in c.inputs + c.consumables:
        if leg.item_id in limit_left:
            out = min(out, Fraction(max(0, limit_left[leg.item_id])) / leg.qty)
    return math.floor(out)


def affordable_batch(c: Conversion, q: Quote, n: int, coins: int) -> int:
    """Buy whole input units even when each action uses a fraction of a consumable."""
    legs = tuple(zip(c.inputs + c.consumables, q.buy + q.consumables, strict=True))

    def cost(actions: int) -> int:
        return sum(price * math.ceil(actions * leg.qty) for leg, price in legs)

    if cost(n) <= coins:
        return n
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cost(mid) <= coins:
            lo = mid
        else:
            hi = mid - 1
    return lo
