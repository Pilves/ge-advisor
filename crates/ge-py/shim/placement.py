"""Argument and record conversions for ge_core::placement."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from ge_advisor.engine._bridge import call as _native
from ge_advisor.engine._bridge import candidate

from ge_advisor.engine.model import Candidate

ARMS = ("plus1", "join", "deep")

DEEP_BP = 25

SALT = "ge-advisor bid placement 2026-11"

LIQUID_UNITS_H = 1000.0

HORIZON_S = 15 * 60


@dataclass(frozen=True)
class Arm:
    name: str
    bid: int
    ref: float
    control: int


def arm_bids(ref: float) -> dict[str, int] | None:
    return _native("placement.arm_bids", ref)


def arm_for(item_id: int, now: int) -> str:
    return _native("placement.arm_for", item_id, now)


def liquid(numbers: Mapping) -> bool:
    return _native("placement.liquid", numbers)


_arm_for = arm_for


def choose(
    item_id: int, bid: int, numbers: Mapping, now: int, passes: Callable[[int], bool]
) -> Arm | None:
    a = _native("placement.choose", item_id, bid, numbers, now, passes)
    if a is None:
        return None
    if arm_for is not _arm_for:
        name = arm_for(item_id, now)
        a.update(name=name, bid=arm_bids(a["ref"])[name])
    return Arm(**a)


def quote_passes(ask: int, exempt: bool, min_unit_profit: int, min_margin: float):
    return lambda bid: _native(
        "placement.quote_passes", ask, bool(exempt), min_unit_profit, min_margin, bid
    )


def with_arm(c: Candidate, arm: Arm, exempt: bool) -> Candidate:
    return candidate(_native("placement.with_arm", c, arm, bool(exempt)))


def flip_with_arm(f: dict, arm: Arm, exempt: bool) -> dict:
    r = _native("placement.flip_with_arm", f, arm, bool(exempt))
    if "flags" in r:
        r["flags"] = tuple(r["flags"])
    return r
