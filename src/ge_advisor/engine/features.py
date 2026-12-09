"""Per-item features from bucket arrays (PLAN §5.2): medians, robust sigmas, volumes, and the
time-of-day profile. Pure functions of their arguments."""

import math
import statistics
from collections.abc import Sequence
from datetime import datetime
from functools import lru_cache
from itertools import pairwise
from zoneinfo import ZoneInfo

from ge_advisor.engine.model import Bucket
from ge_advisor.engine.tax import unit_profit

# 1.4826 x MAD estimates the standard deviation of a normal sample, but one outlier print can't
# move it the way it moves a plain std dev.
MAD_SCALE = 1.4826
HOUR = 3600
BUCKET_5M = 300
BUCKETS_PER_HOUR = 12


def mad_sigma(values: Sequence[float]) -> float:
    med = statistics.median(values)
    return MAD_SCALE * statistics.median([abs(v - med) for v in values])


def two_sided(b: Bucket) -> bool:
    return b.avg_low is not None and b.avg_high is not None


def lows(buckets: Sequence[Bucket]) -> list[float]:
    return [b.avg_low for b in buckets if b.avg_low is not None]


def highs(buckets: Sequence[Bucket]) -> list[float]:
    return [b.avg_high for b in buckets if b.avg_high is not None]


def mids(buckets: Sequence[Bucket]) -> list[float]:
    return [(b.avg_low + b.avg_high) / 2 for b in buckets if two_sided(b)]


def spreads(buckets: Sequence[Bucket]) -> list[float]:
    return [b.avg_high - b.avg_low for b in buckets if two_sided(b)]


def persistent_count(recent_ts: Sequence[int], recent: Sequence[Bucket], exempt: bool) -> int:
    """Recent buckets that are two-sided with a positive after-tax spread at their own averages.
    A ts without a row counts as a failure: the item didn't trade, so there was no spread."""
    by_ts = {b.ts: b for b in recent}
    n = 0
    for ts in recent_ts:
        b = by_ts.get(ts)
        if b is None or not two_sided(b):
            continue
        if unit_profit(round(b.avg_low), round(b.avg_high), exempt) > 0:
            n += 1
    return n


def hourly_volume(recent: Sequence[Bucket], k: int) -> float:
    """Units/hour over the K-bucket window. Absent buckets still count as elapsed time."""
    return sum(b.low_vol + b.high_vol for b in recent) / (k / BUCKETS_PER_HOUR)


def side_hourly_volumes(recent: Sequence[Bucket], k: int) -> dict[str, float]:
    """Market units/hour per side over the K-bucket window: instant-sells (which fill bids) and
    instant-buys (which fill asks)."""
    hours = k / BUCKETS_PER_HOUR
    return {
        "hourly_buy_vol": sum(b.low_vol for b in recent) / hours if k else 0.0,
        "hourly_sell_vol": sum(b.high_vol for b in recent) / hours if k else 0.0,
    }


def median_hourly_volume(
    baseline: Sequence[Bucket], available: frozenset[int] | None = None
) -> float:
    """Median hourly volume; only confirmed good buckets can count as zero trades.

    `available` is already bounded to the closed baseline window by the caller. Include its
    quiet hours after the item's last trade, otherwise a dormant item's liquidity is overstated.
    """
    if not baseline:
        return 0.0
    if available is None:
        n_hours = (baseline[-1].ts - baseline[0].ts) // HOUR + 1
        vols = [b.low_vol + b.high_vol for b in baseline]
    else:
        known = {t for t in available if baseline[0].ts <= t}
        n_hours = len(known)
        vols = [b.low_vol + b.high_vol for b in baseline if b.ts in known]
        if not n_hours:
            return 0.0
    vols.extend([0] * (n_hours - len(vols)))
    return statistics.median(vols)


def median_hourly_side_volumes(
    baseline: Sequence[Bucket], available: frozenset[int] | None = None
) -> tuple[float, float]:
    """(instant-sell, instant-buy) median hourly units: median_hourly_volume per side, known quiet
    hours counted as zero."""
    if not baseline:
        return 0.0, 0.0
    if available is None:
        n_hours = (baseline[-1].ts - baseline[0].ts) // HOUR + 1
        rows = list(baseline)
    else:
        known = {t for t in available if baseline[0].ts <= t}
        n_hours = len(known)
        rows = [b for b in baseline if b.ts in known]
        if not n_hours:
            return 0.0, 0.0
    quiet = [0] * (n_hours - len(rows))
    return (
        statistics.median([b.low_vol for b in rows] + quiet),
        statistics.median([b.high_vol for b in rows] + quiet),
    )


def vw_spread(recent: Sequence[Bucket]) -> float | None:
    """The window's spread as if it were one bucket: volume-weighted avg_high minus avg_low.
    A 1h bucket's averages are formed the same way, so this compares like for like with baseline
    1h spreads. Raw 5m spreads are naturally wider and would flag almost everything."""
    high_vol = sum(b.high_vol for b in recent if b.avg_high is not None)
    low_vol = sum(b.low_vol for b in recent if b.avg_low is not None)
    if high_vol == 0 or low_vol == 0:
        return None
    vw_high = sum(b.avg_high * b.high_vol for b in recent if b.avg_high is not None) / high_vol
    vw_low = sum(b.avg_low * b.low_vol for b in recent if b.avg_low is not None) / low_vol
    return vw_high - vw_low


def log_returns(baseline: Sequence[Bucket]) -> tuple[list[float], list[float]]:
    """Hour-on-hour log returns per side (low, high), only between adjacent hours where that side
    traded. Per side, because a mid mixes bid/ask composition bounce into sigma (DECISIONS #21)."""
    low: list[float] = []
    high: list[float] = []
    for a, b in pairwise(baseline):
        if b.ts - a.ts != HOUR:
            continue
        if a.avg_low is not None and b.avg_low is not None:
            low.append(math.log(b.avg_low / a.avg_low))
        if a.avg_high is not None and b.avg_high is not None:
            high.append(math.log(b.avg_high / a.avg_high))
    return low, high


@lru_cache(maxsize=16384)
def local_hour(ts: int, tz: str) -> int:
    # Cached because every item shares the same bucket timestamps and the tz conversion would
    # otherwise dominate a screener pass.
    return datetime.fromtimestamp(ts, ZoneInfo(tz)).hour


def tod_profile(
    baseline: Sequence[Bucket],
    tz: str,
    flat: bool = False,
    available: frozenset[int] | None = None,
) -> list[float]:
    """Relative volume rates by local clock hour, normalized to sum to one.

    `available` contains confirmed observations in the caller's closed baseline window. A
    missing item row in one of those hours means zero trades; an unfetched hour is unknown.
    Without coverage metadata only actual rows establish exposure. Unsupported clock hours
    use the pooled observed rate, rather than inventing quiet seasonality that can inflate
    the future/recent ratio. Light smoothing adds 1/24 of that rate to every clock hour.
    """
    if flat or not baseline:
        return [1 / 24] * 24
    known = {b.ts for b in baseline} if available is None else available
    observed = [0] * 24
    vol = [0] * 24
    for ts in known:
        observed[local_hour(ts, tz)] += 1
    for b in baseline:
        if b.ts in known:
            vol[local_hour(b.ts, tz)] += b.low_vol + b.high_vol
    total = sum(vol)
    if total == 0 or not known:
        return [1 / 24] * 24
    average = total / len(known)
    rates = [v / n if n else average for v, n in zip(vol, observed, strict=True)]
    smoothing = average / 24
    denominator = sum(rates) + 24 * smoothing
    return [(rate + smoothing) / denominator for rate in rates]
