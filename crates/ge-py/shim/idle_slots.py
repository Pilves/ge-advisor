"""Argument and record conversions for ge_core::idle_slots."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ge_advisor.engine._bridge import call as _native

EMPTY_SLOT_S = 600


@dataclass(frozen=True)
class IdleLine:
    slots: int
    empty_s: int
    cash: int


def empty_for(
    events: Iterable[tuple[int, str, int | None]], empty: Iterable[int], now: int
) -> dict[int, int]:
    return _native("idle_slots.empty_for", list(events), list(empty), now)


def idle_line(
    empty: Mapping[int, int], buy_slots: int, cash: int, cheapest: int | None
) -> IdleLine | None:
    r = _native("idle_slots.idle_line", empty, buy_slots, cash, cheapest)
    return None if r is None else IdleLine(**r)
