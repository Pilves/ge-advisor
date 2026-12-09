"""Relative value of items tied by a cheap conversion (research r10 §8, §10.1).

For a pair (leg A, partner B) the spread is log(A's price per dose) - log(B's price per dose) on
hourly two-sided mids, each leg's mid carried forward at most FFILL_H hours. Its z is the newest
spread against the spread's trailing WINDOW_H-hour mean and sd (beta = 1: nothing is fitted). R10
found these spreads mean-revert with a half-life of about 5 h, and on the live engine's quotes the
cheap leg (z <= -2) earned 1.7K-4.3K more per order than a neutral one. It did not improve the
plan as a ranking or filter, so it is context only: nothing here changes a ranking, filter or pick.

Pure: hourly buckets in, `now` passed in. Unknown (suspect or unfetched) hours are not evidence;
in a known hour a missing row means the item did not trade.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ge_advisor.engine.features import HOUR
from ge_advisor.engine.model import Bucket

WINDOW_H = 168  # the spread's trailing mean and sd, the newest hour included
MIN_HOURS = 84  # hours with a spread needed in that window
FFILL_H = 6  # a leg's last two-sided mid stands in for at most this many hours
THRESHOLD = 2.0  # |z| at which a tag shows
MAX_AGE_H = 3  # no z when the newest known hour ended longer ago than this
HALF_LIFE_H = 5  # R10's hold-out half-life of these spreads, for the wording
TAG_PREFIXES = ("cheap vs ", "dear vs ")


@dataclass(frozen=True)
class Pair:
    a: int  # the leg
    b: int  # its partner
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
    """The newest hour closed by `now` (known, when coverage is given), or None when it ended more
    than MAX_AGE_H hours before `now`."""
    last = now // HOUR * HOUR - HOUR
    if known is not None:
        last = max((h for h in known if h <= now - HOUR), default=None)
    if last is None or now - (last + HOUR) > MAX_AGE_H * HOUR:
        return None
    return last


def _mids(buckets: Sequence[Bucket], known: frozenset[int] | None) -> dict[int, float]:
    return {
        b.ts: math.log((b.avg_low + b.avg_high) / 2)
        for b in buckets
        if b.avg_low is not None
        and b.avg_high is not None
        and b.avg_low + b.avg_high > 0
        and (known is None or b.ts in known)
    }


def _carried(mids: Mapping[int, float], hours: Sequence[int]) -> list[float | None]:
    """The mid per hour, or the newest one at most FFILL_H hours earlier."""
    out: list[float | None] = []
    last, age = None, 0
    for h in hours:
        if h in mids:
            last, age = mids[h], 0
        else:
            age += 1
        out.append(last if last is not None and age <= FFILL_H else None)
    return out


def spreads(
    baselines: Mapping[int, Sequence[Bucket]],
    pairs: Sequence[Pair],
    now: int,
    known: frozenset[int] | None = None,
) -> list[Spread]:
    """Each pair's spread over the WINDOW_H hours ending at the newest hour; empty when the
    newest hour is too old. `baselines`: hourly buckets per item (suspect hours left out);
    `known`: the known hours, or None to count every closed hour as known."""
    last = newest_hour(now, known)
    if last is None:
        return []
    grid = [last - k * HOUR for k in range(WINDOW_H + FFILL_H - 1, -1, -1)]
    items = {i for p in pairs for i in (p.a, p.b)}
    mids = {i: _mids(baselines.get(i, ()), known) for i in items}
    carried = {i: _carried(mids[i], grid) for i in items}
    out = []
    for p in pairs:
        shift = math.log(p.doses_b) - math.log(p.doses_a)
        values = tuple(
            None if a is None or b is None else a - b + shift
            for a, b in zip(carried[p.a][FFILL_H:], carried[p.b][FFILL_H:], strict=True)
        )
        finite = [v for v in values if v is not None]
        mean = sd = z = None
        if len(finite) >= MIN_HOURS:
            mean = math.fsum(finite) / len(finite)
            sd = math.sqrt(math.fsum((v - mean) ** 2 for v in finite) / (len(finite) - 1))
            if sd > 0 and last in mids[p.a] and last in mids[p.b]:
                z = (values[-1] - mean) / sd
            elif sd <= 0:
                sd = None
        out.append(Spread(p, tuple(grid[FFILL_H:]), values, mean, sd, z))
    return out


def relative_z(
    baselines: Mapping[int, Sequence[Bucket]],
    pairs: Sequence[Pair],
    now: int,
    known: frozenset[int] | None = None,
) -> dict[int, RelativeValue]:
    """Per leg item, the pair with the most extreme z (a partner leg takes the pair's -z); items
    without a pair that has a z are left out. Ties go to the earlier pair."""
    return most_extreme(spreads(baselines, pairs, now, known))


def most_extreme(window: Sequence[Spread]) -> dict[int, RelativeValue]:
    """relative_z from spreads already computed."""
    best: dict[int, RelativeValue] = {}
    for s in window:
        if s.z is None:
            continue
        for item, partner, z in ((s.pair.a, s.pair.b, s.z), (s.pair.b, s.pair.a, -s.z)):
            if item not in best or abs(z) > abs(best[item].z):
                best[item] = RelativeValue(item, partner, z, s)
    return best


def tag(value: RelativeValue, partner_name: str, partner_variant: str) -> str | None:
    """The flag for |z| >= THRESHOLD: a chip label before the colon, a one-line reason after."""
    if abs(value.z) < THRESHOLD:
        return None
    pair = value.spread.pair
    what = "price" if pair.doses_a == pair.doses_b == 1 else "price per dose"
    side, where = ("cheap", "under") if value.z < 0 else ("dear", "over")
    return (
        f"{side} vs {partner_variant}: its {what} is {abs(value.z):.1f} sd {where} its usual ratio"
        f" to {partner_name}; such gaps have usually halved within about {HALF_LIFE_H} h"
    )
