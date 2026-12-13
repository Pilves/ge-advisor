"""Python records and exact Fraction adapters for ge_core::conversions."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from ge_advisor.engine._bridge import call

from ge_advisor.engine.model import Bucket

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


def _as_qty(value):
    return Fraction(value) if isinstance(value, str) else value


def _as_quote(row):
    if row is None:
        return None
    return Quote(
        tuple(row["buy"]),
        tuple(row["consumables"]),
        tuple(row["sell"]),
        _as_qty(row["cost"]),
        _as_qty(row["margin"]),
    )


def _as_reading(row):
    if row is None:
        return None
    return Reading(
        row["ts"],
        _as_quote(row["quote"]),
        row["readings"],
        _as_qty(row["median"]),
        row["above_quantile"],
        row["volume_ok"],
        None if row["caps"] is None else Fraction(row["caps"]),
    )


def quote(c: Conversion, series: Series, ts: int, exempt: frozenset[int]) -> Quote | None:
    return _as_quote(call("conversions.quote", c, series, ts, exempt))


def median(values: Sequence[Qty]) -> Qty:
    return _as_qty(call("conversions.median", values))


def percentile(values: Sequence[Qty], percent: int) -> Qty:
    return _as_qty(call("conversions.percentile", values, percent))


def volume_ok(c: Conversion, series: Series, ts: int) -> bool:
    return call("conversions.volume_ok", c, series, ts)


def caps(c: Conversion, series: Series, ts: int, limits: Mapping[int, int]) -> Fraction | None:
    value = call("conversions.caps", c, series, ts, limits)
    return Fraction(value) if value is not None else None


def readings(
    c: Conversion, series: Series, ts: int, limits: Mapping[int, int], exempt: frozenset[int]
) -> tuple[Reading | None, Reading | None]:
    now, before = call("conversions.readings", c, series, ts, limits, exempt)
    return _as_reading(now), _as_reading(before)


def can_reach_floor(q: Quote | None) -> bool:
    return call("conversions.can_reach_floor", q)


def position_actions(r: Reading, bankroll: int) -> int:
    return call("conversions.position_actions", r, bankroll)


def fires(r: Reading | None, bankroll: int) -> bool:
    return call("conversions.fires", r, bankroll)


def unusual(now_reading: Reading | None, before: Reading | None, bankroll: int) -> bool:
    return call("conversions.unusual", now_reading, before, bankroll)


def actions_allowed(c: Conversion, cost: Qty, coins: int, limit_left: Mapping[int, int]) -> int:
    return call("conversions.actions_allowed", c, cost, coins, limit_left)


def affordable_batch(c: Conversion, q: Quote, n: int, coins: int) -> int:
    return call("conversions.affordable_batch", c, q, n, coins)
