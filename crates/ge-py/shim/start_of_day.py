"""Argument and record conversions for ge_core::start_of_day."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ge_advisor.engine._bridge import call as _native

NIGHT_GAP_S = 4 * 3600


@dataclass(frozen=True)
class Night:
    start: int
    end: int | None


def last_night(events: Iterable[tuple[int, str]], now: int) -> Night | None:
    r = _native("start_of_day.last_night", list(events), now)
    return None if r is None else Night(**r)


def due(night: Night | None, left: int, picks_shown: bool, placed_since: bool) -> bool:
    return _native("start_of_day.due", night, left, picks_shown, placed_since)


@dataclass(frozen=True)
class BidCall:
    action: str
    why: str
    frees: int
    until: int | None


def open_bid_call(
    price: int,
    qty: int,
    spent: int,
    window_end: int | None,
    now: int,
    *,
    filled: int = 0,
    collected_gp: int | None = 0,
) -> BidCall:
    return BidCall(
        **_native(
            "start_of_day.open_bid_call", price, qty, spent, window_end, now, filled, collected_gp
        )
    )


@dataclass(frozen=True)
class NightResult:
    bids: int
    picks: int
    filled: int
    units: int
    paid: int
    worth: int
    priced_paid: int
    unpriced: int
    idle: int
    day_bids: int
    day_gp: int
    picks_shown: bool


def night_result(bids: Iterable[Mapping], picks_shown: bool) -> NightResult:
    return NightResult(**_native("start_of_day.night_result", list(bids), picks_shown))
