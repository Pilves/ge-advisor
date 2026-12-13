"""Python record and argument adapters for ge_core::features."""

from collections.abc import Sequence
from datetime import datetime as datetime
from functools import lru_cache

from ge_advisor.engine._bridge import call

from ge_advisor.engine.model import Bucket

MAD_SCALE = 1.4826

HOUR = 3600

BUCKET_5M = 300

BUCKETS_PER_HOUR = 12


def mad_sigma(values: Sequence[float]) -> float:
    return call("features.mad_sigma", values)


def two_sided(b: Bucket) -> bool:
    return call("features.two_sided", b)


def lows(buckets: Sequence[Bucket]) -> list[float]:
    return call("features.lows", buckets)


def highs(buckets: Sequence[Bucket]) -> list[float]:
    return call("features.highs", buckets)


def mids(buckets: Sequence[Bucket]) -> list[float]:
    return call("features.mids", buckets)


def spreads(buckets: Sequence[Bucket]) -> list[float]:
    return call("features.spreads", buckets)


def persistent_count(recent_ts: Sequence[int], recent: Sequence[Bucket], exempt: bool) -> int:
    return call("features.persistent_count", recent_ts, recent, exempt)


def hourly_volume(recent: Sequence[Bucket], k: int) -> float:
    return call("features.hourly_volume", recent, k)


def side_hourly_volumes(recent: Sequence[Bucket], k: int) -> dict[str, float]:
    return call("features.side_hourly_volumes", recent, k)


def median_hourly_volume(
    baseline: Sequence[Bucket], available: frozenset[int] | None = None
) -> float:
    return call("features.median_hourly_volume", baseline, available)


def median_hourly_side_volumes(
    baseline: Sequence[Bucket], available: frozenset[int] | None = None
) -> tuple[float, float]:
    return call("features.median_hourly_side_volumes", baseline, available)


def vw_spread(recent: Sequence[Bucket]) -> float | None:
    return call("features.vw_spread", recent)


def log_returns(baseline: Sequence[Bucket]) -> tuple[list[float], list[float]]:
    return call("features.log_returns", baseline)


@lru_cache(maxsize=16384)
def local_hour(ts: int, tz: str) -> int:
    return call("features.local_hour", ts, tz)


def tod_profile(
    baseline: Sequence[Bucket], tz: str, flat: bool = False, available: frozenset[int] | None = None
) -> list[float]:
    return list(call("features.tod_profile", baseline, tz, flat, available))
