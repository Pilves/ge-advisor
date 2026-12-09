"""Real-spread filters and risk flags (PLAN §5.3). Each check returns a human-readable failure
reason, or None when it passes."""

import math
from collections.abc import Sequence
from itertools import pairwise

from ge_advisor.engine.features import BUCKET_5M
from ge_advisor.engine.model import Bucket, Params

FLAG_LIMIT_UNKNOWN = "buy limit unknown"
FLAG_UPDATE_WINDOW = "weekly update window"
FLAG_MARKET_MOVED = "market moved"
FLAG_SELLERS = "sellers dominated the last hour"
FLAG_EDGE_UNDER_MOVE = "margin under one 15-minute price move"
# R9 s04: fills kept less of the spread when instant-sells outweighed instant-buys over the last
# hour (order-flow imbalance in its bottom fifth, TRAIN cut -0.17) or when the margin was smaller
# than one 15-minute move of the instant-sell price. Weak but consistent: flags, never gates.
SELLERS_OFI = -0.17
EDGE_MOVES = 1.0

NO_QUOTES = "one side did not trade in the recent window"
NO_BASELINE_MIDS = "no two-sided baseline hours"

MIN_RETURNS = 24  # a day of hourly returns per side; fewer makes MAD-sigma meaningless
MIN_BASELINE_COVERAGE = 0.8  # data completeness guard, not a measured trading edge
MAX_BASELINE_AGE_H = 3
TRADEABLE_BOND = 13190
UNTRADEABLE_BOND = 13192


def resale_supported(item_id: int) -> str | None:
    # GE-bought bonds require conversion before resale. Ordinary tax/spread accounting does
    # not include that extra cost; widening risk tolerance cannot make it disappear.
    return "bond resale conversion cost is not modeled" if item_id == TRADEABLE_BOND else None


def baseline_coverage(observed: int, expected: int, newest_age_h: float) -> str | None:
    if newest_age_h > MAX_BASELINE_AGE_H:
        return f"hourly baseline is stale ({newest_age_h:.1f} hours old)"
    if not expected or observed / expected < MIN_BASELINE_COVERAGE:
        return f"hourly baseline has gaps ({observed}/{expected} hours; need 80% coverage)"
    return None


def persistence(n_ok: int, k: int, params: Params) -> str | None:
    # n_ok == 0 also fails when two_sided_share is configured to 0: there is no spread to quote.
    # Compare shares, not n_ok vs share*k: 0.07 * 100 is 7.000000000000001 in floats.
    if n_ok == 0 or n_ok / k < params.two_sided_share:
        return f"spread not persistent ({n_ok}/{k} buckets)"
    return None


def persistence_gate(n_ok: int, k: int, params: Params) -> str | None:
    """An intermittent spread is only flagged, but one observed real spread is required."""
    return None if n_ok > 0 else persistence(n_ok, k, params)


def recent_coverage(timestamps: tuple[int, ...] | list[int]) -> str | None:
    """Avoid treating a few scattered market updates as a persistent spread."""
    if not timestamps:
        return None  # persistence already explains an empty window
    newest = max(timestamps)
    recent = sum(newest - 3600 < ts <= newest for ts in timestamps)
    if recent < 6 or newest - min(timestamps) > 7200:
        return "too few recent market updates (need 6 within an hour; window at most 2 hours)"
    return None


def unit_profit_floor(profit: int, min_profit: int) -> str | None:
    # Never below 1 gp, whatever the setting: a quote that makes nothing after tax isn't a flip.
    floor = max(1, min_profit)
    if profit < floor:
        return f"unit profit below minimum ({profit:,} < {floor:,} gp)"
    return None


def quotes(bid: int, ask: int, profit: int, min_profit: int) -> str | None:
    if ask <= bid:
        return f"no room inside the spread (ask {ask:,} <= bid {bid:,})"
    return unit_profit_floor(profit, min_profit)


def history(days: float, params: Params) -> str | None:
    if days < params.min_history_days:
        return f"short history ({days:.2f} of {params.min_history_days:g} days)"
    return None


def price_anomaly(z: float, params: Params) -> str | None:
    if z > params.z_max:
        return f"price anomaly (z = {z:.1f} > {params.z_max:g})"
    return None


def volume_spike(ratio: float | None, params: Params) -> str | None:
    if ratio is None:
        return "no baseline volume"
    if ratio > params.vol_spike_max:
        return f"volume spike ({ratio:.1f}x baseline > {params.vol_spike_max:g}x)"
    return None


def spread_spike(ratio: float, params: Params) -> str | None:
    if ratio > params.spread_spike_max:
        return f"spread spike ({ratio:.1f}x baseline > {params.spread_spike_max:g}x)"
    return None


def returns_count(n_low: int, n_high: int) -> str | None:
    if min(n_low, n_high) < MIN_RETURNS:
        return f"too few baseline returns (low {n_low}, high {n_high}; need {MIN_RETURNS})"
    return None


def sellers_dominated(recent: Sequence[Bucket]) -> str | None:
    """(instant-buy - instant-sell units) / both over the recent window at or under SELLERS_OFI."""
    buys = sum(b.high_vol for b in recent)
    sells = sum(b.low_vol for b in recent)
    if buys + sells == 0 or (buys - sells) / (buys + sells) > SELLERS_OFI:
        return None
    return f"{FLAG_SELLERS} ({sells / (buys + sells):.0%} of units traded were instant-sells)"


def _five_minute_variance(recent: Sequence[Bucket]) -> float | None:
    """Estimate log-price variance per five minutes from observed 5-, 10- and 15-minute returns.

    For k five-minute periods, model the mean log return as k * drift and the variance as
    k * variance. Fitting the common drift costs one degree of freedom. Each observed interval
    contributes one residual, regardless of how many buckets it spans. Longer gaps give no
    observation inside the chip's 15-minute horizon.
    """
    prices = sorted((b.ts, b.avg_low) for b in recent if b.avg_low is not None and b.avg_low > 0)
    intervals = []
    for (start, first), (end, last) in pairwise(prices):
        periods, remainder = divmod(end - start, BUCKET_5M)
        if 1 <= periods <= 3 and remainder == 0:
            intervals.append((periods, math.log(last / first)))
    if len(intervals) < 2:
        return None
    drift = math.fsum(change for _, change in intervals) / sum(k for k, _ in intervals)
    return math.fsum((change - k * drift) ** 2 / k for k, change in intervals) / (
        len(intervals) - 1
    )


def edge_under_move(recent: Sequence[Bucket], bid: int, unit_profit: int) -> str | None:
    """Flag a margin below EDGE_MOVES times the estimated 15-minute log-price SD, using the
    recent instant-sell averages and square-root-of-time scaling (R9 §2-D)."""
    if unit_profit <= 0:
        return None
    variance = _five_minute_variance(recent)
    if variance is None:
        return None
    move = math.sqrt(3 * variance)
    edge = unit_profit / bid
    if edge >= EDGE_MOVES * move:
        return None
    return f"{FLAG_EDGE_UNDER_MOVE} ({edge:.1%} margin, {move:.1%} estimated move)"


def market_moved(
    latest: tuple[int | None, int | None, int | None, int | None] | None,
    bid: int,
    ask: int,
    since: int,
) -> bool:
    """A /latest print beyond our quotes after the recent window ended: the touch may have moved
    and the bucket medians not caught up yet. It's a flag, not a filter: one print is noise."""
    if latest is None:
        return False
    high, high_time, low, low_time = latest
    if low is not None and low_time is not None and low > ask and low_time >= since:
        return True
    return high is not None and high_time is not None and high < bid and high_time >= since
