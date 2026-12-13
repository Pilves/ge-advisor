"""Argument and record conversions for ge_core::indicators."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ge_advisor.engine._bridge import call as _native

from ge_advisor.engine.model import Bucket

WINDOW_H = 168

MIN_HOURS = 84

FFILL_H = 6

THRESHOLD = 2.0

MAX_AGE_H = 3

HALF_LIFE_H = 5

TAG_PREFIXES = ("cheap vs ", "dear vs ")


@dataclass(frozen=True)
class Pair:
    a: int
    b: int
    doses_a: int = 1
    doses_b: int = 1


@dataclass(frozen=True)
class Spread:
    """One pair over the window: hour starts (oldest first), the spread per hour (None: no
    two-sided mid within FFILL_H hours on either leg), its mean and sd, and A's z (negative: A is
    cheap against B). z is None with fewer than MIN_HOURS spreads, a zero sd, or a leg that did not
    trade on both sides in the newest hour."""

    pair: Pair
    hours: tuple[int, ...]
    values: tuple[float | None, ...]
    mean: float | None
    sd: float | None
    z: float | None


@dataclass(frozen=True)
class RelativeValue:
    """An item's most extreme pair: z is this item's (negative: cheap against `partner`)."""

    item_id: int
    partner: int
    z: float
    spread: Spread


def newest_hour(now: int, known: frozenset[int] | None) -> int | None:
    return _native("indicators.newest_hour", now, known)


def _mids(buckets: Sequence[Bucket], known: frozenset[int] | None) -> dict[int, float]:
    return _native("indicators.mids", buckets, known)


def _carried(mids: Mapping[int, float], hours: Sequence[int]) -> list[float | None]:
    return _native("indicators.carried", mids, hours)


def spreads(
    baselines: Mapping[int, Sequence[Bucket]],
    pairs: Sequence[Pair],
    now: int,
    known: frozenset[int] | None = None,
) -> list[Spread]:
    return [_spread(s) for s in _native("indicators.spreads", baselines, pairs, now, known)]


def relative_z(
    baselines: Mapping[int, Sequence[Bucket]],
    pairs: Sequence[Pair],
    now: int,
    known: frozenset[int] | None = None,
) -> dict[int, RelativeValue]:
    return _values(_native("indicators.relative_z", baselines, pairs, now, known))


def most_extreme(window: Sequence[Spread]) -> dict[int, RelativeValue]:
    return _values(_native("indicators.most_extreme", window))


def tag(value: RelativeValue, partner_name: str, partner_variant: str) -> str | None:
    return _native("indicators.tag", value, partner_name, partner_variant)


def _spread(row):
    row["pair"] = Pair(**row["pair"])
    row["hours"] = tuple(row["hours"])
    row["values"] = tuple(row["values"])
    return Spread(**row)


def _values(data):
    for item, row in data.items():
        row["spread"] = _spread(row["spread"])
        data[item] = RelativeValue(**row)
    return data
