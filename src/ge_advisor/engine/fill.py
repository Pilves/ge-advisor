"""Session fill models (PLAN §5.4): recent volume reaching a quote x time-of-day ratio. Crossing
volume feeds the ranking; the touch curve feeds the expected fills and times the page shows."""

import math
from bisect import bisect_right
from collections.abc import Sequence
from functools import lru_cache

from ge_advisor.engine.features import BUCKETS_PER_HOUR, local_hour
from ge_advisor.engine.model import Bucket

# R4 §4: the share of a side's 5m volume a resting limit took, by how far the limit sat on the
# favourable side of that bucket's average, in bp: 0.5 from -10 bp up, 0.35 from -50, 0.05 from
# -100, 0.01 below. Deliberately under the curve fitted on the owner's fills (0.68 / 0.48 / 0.12 /
# 0.03); R2's crossing model at 0.2 predicted 3-5x too few units out of sample.
TOUCH_EDGES_BP = (-100.0, -50.0, -10.0)
TOUCH_CAPTURE = (0.01, 0.05, 0.35, 0.5)


def touch_capture(pos_bp: float) -> float:
    """Share of one bucket's side volume a limit `pos_bp` on the favourable side of the bucket's
    average captures. A band's lower edge belongs to it (R4's simulator)."""
    return TOUCH_CAPTURE[bisect_right(TOUCH_EDGES_BP, pos_bp)]


def touch_volume(recent: Sequence[Bucket], bid: int, ask: int) -> tuple[float, float]:
    """(units a bid at `bid`, units an ask at `ask`) would have taken from these buckets under the
    touch curve: instant-sells fill bids, instant-buys fill asks."""
    buy = math.fsum(
        touch_capture((bid - b.avg_low) / bid * 1e4) * b.low_vol
        for b in recent
        if b.avg_low is not None
    )
    sell = math.fsum(
        touch_capture((b.avg_high - ask) / ask * 1e4) * b.high_vol
        for b in recent
        if b.avg_high is not None
    )
    return buy, sell


def crossing_volume(recent: Sequence[Bucket], bid: int, ask: int) -> tuple[int, int]:
    """(instant-sell volume in buckets whose avg_low <= bid, instant-buy volume in buckets whose
    avg_high >= ask): the flow that would have reached a resting quote. Crediting the whole bucket
    overstates fills for quotes near its average, but capture is calibrated against this same
    quantity, so most of that bias cancels (§5.4)."""
    buy = sum(b.low_vol for b in recent if b.avg_low is not None and b.avg_low <= bid)
    sell = sum(b.high_vol for b in recent if b.avg_high is not None and b.avg_high >= ask)
    return buy, sell


def window_weight(ts_list: Sequence[int], w: Sequence[float], tz: str) -> float:
    """Profile weight covered by these 5m buckets (each is 1/12 of its hour's weight)."""
    return math.fsum(w[local_hour(ts, tz)] for ts in ts_list) / BUCKETS_PER_HOUR


@lru_cache(maxsize=128)
def _future_hours(now: int, horizon_h: float, tz: str) -> tuple[float, ...]:
    """Actual elapsed hours in each clock-hour bin, shared across all items in a screen.

    UTC minute boundaries cover model-era local hour boundaries and timezone transitions,
    including fractional offsets, repeated hours and skipped hours. The first and last
    pieces keep their exact duration rather than crediting an entire five-minute step.
    """
    if not math.isfinite(horizon_h) or horizon_h < 0:
        raise ValueError("horizon must be finite and nonnegative")
    cursor, stop = now, now + horizon_h * 3600
    seconds = [0] * 24
    while cursor < stop:
        end = min(stop, (cursor // 60 + 1) * 60)
        seconds[local_hour(cursor, tz)] += end - cursor
        cursor = end
    return tuple(value / 3600 for value in seconds)


def future_weight(now: int, horizon_h: float, w: Sequence[float], tz: str) -> float:
    """Profile weight of [now, now + horizon), preserving exact clock-hour exposure."""
    return math.fsum(
        hours * weight for hours, weight in zip(_future_hours(now, horizon_h, tz), w, strict=True)
    )


def tod_ratio(
    recent_ts: Sequence[int], now: int, horizon_h: float, w: Sequence[float], tz: str
) -> float:
    """Expected flow over the horizon relative to the recent window's flow, so a busy recent hour
    isn't extrapolated into a quiet night, and vice versa."""
    return future_weight(now, horizon_h, w, tz) / window_weight(recent_ts, w, tz)


def flow_blend(trail: float, base: float, weight: float) -> float:
    """The factor that moves one side's expected session units from the trailing hour's pace,
    `trail` (its units x tod_ratio), to exp(weight log1p(trail) + (1 - weight) log1p(base)) - 1,
    a log blend with the item's usual pace `base` (median hourly units x 24 x the session's
    profile weight). R20 §4.1: the trailing hour over-reads a briefly busy hour and under-reads a
    quiet one; the blend forecast the next hour's units better on both sides out of sample. A side
    with no trailing flow keeps it (factor 1)."""
    if trail <= 0:
        return 1.0
    return (math.exp(weight * math.log1p(trail) + (1 - weight) * math.log1p(base)) - 1) / trail
