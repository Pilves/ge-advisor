"""Argument and record conversions for ge_core::overnight_signals."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from ge_advisor.engine._bridge import call as _native

from ge_advisor.engine.features import HOUR
from ge_advisor.engine.model import Bucket

DAY = 24 * HOUR

DIP_DEPTH = 0.03

RECORD_DAYS = 14

RECORD_MIN = 3

RECORD_RATE = 0.8

HOLD_DEPTH = 0.03

MIN_PRIOR = 6

PROFIT_SHARE = 0.001

SELL_CAPTURE = 0.2

SELL_SHARE = 0.8

HELD_MIN_PRIOR = 12

WEEK_FROM_H = 168

WEEK_TO_H = 24

WEEK_MIN_PRINTS = 48

FAR_UNDER_WEEK = -math.log(0.65)


@dataclass(frozen=True)
class Dip:
    bid: int
    ask: int
    depth: float
    dips: int
    recovered: int
    at_ask_units: int = 0
    depth_wk: float | None = None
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
    verdict: str
    ask: int
    going: int
    usual: int
    depth: float


def dip_at(by_ts: Mapping[int, Bucket], known: frozenset[int], h: int) -> tuple[float, int] | None:
    return _native("overnight_signals.dip_at", by_ts, known, h)


def dip(by_ts: Mapping[int, Bucket], known: frozenset[int], t0: int) -> Dip | None:
    r = _native("overnight_signals.dip", by_ts, known, t0)
    return None if r is None else Dip(**r)


def worth_showing(qty: int, unit_profit: int, at_ask_units: int, bankroll: int) -> bool:
    return _native("overnight_signals.worth_showing", qty, unit_profit, at_ask_units, bankroll)


def held_call(
    by_ts: Mapping[int, Bucket],
    known: frozenset[int],
    t0: int,
    cost: int | None = None,
    exempt: bool = False,
) -> HeldCall | None:
    r = _native("overnight_signals.held_call", by_ts, known, t0, cost, bool(exempt))
    return None if r is None else HeldCall(**r)
