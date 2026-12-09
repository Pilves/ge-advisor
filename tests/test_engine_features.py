import math
from datetime import UTC, datetime

import pytest

from ge_advisor.engine import features
from ge_advisor.engine.model import Bucket

T0 = int(datetime(2026, 11, 2, 0, 0, tzinfo=UTC).timestamp())  # Monday 00:00 UTC
H = 3600


def b(ts, high=None, low=None, high_vol=None, low_vol=None):
    """Bucket whose volume defaults to 10 when that side traded and 0 when it didn't."""
    hv = high_vol if high_vol is not None else (10 if high is not None else 0)
    lv = low_vol if low_vol is not None else (10 if low is not None else 0)
    return Bucket(ts=ts, avg_high=high, high_vol=hv, avg_low=low, low_vol=lv)


def test_mad_sigma_is_robust_to_one_outlier():
    # median 3, |deviations| = 2,1,0,1,97, median 1
    assert features.mad_sigma([1, 2, 3, 4, 100]) == pytest.approx(1.4826)


def test_persistent_count_absent_buckets_count_against():
    ts = [T0 + 300 * i for i in range(12)]
    rows = [b(t, high=1100.0, low=1000.0) for t in ts[:8]]  # 4 buckets have no row
    assert features.persistent_count(ts, rows, exempt=False) == 8


def test_persistent_count_needs_two_sides_and_positive_after_tax_spread():
    ts = [T0 + 300 * i for i in range(5)]
    rows = [
        b(ts[0], high=1100.0, low=1000.0),  # ok
        b(ts[1], high=1100.0),  # one-sided
        b(ts[2], high=1020.0, low=1000.0),  # 1020 - 20 tax - 1000 = 0: not positive
        b(ts[3], high=1020.6, low=1000.4),  # rounds to 1021 / 1000: 1021 - 20 - 1000 = 1
        b(ts[4], high=1021.0, low=1000.6),  # rounds to 1021 / 1001: 0
    ]
    assert features.persistent_count(ts, rows, exempt=False) == 2


def test_persistent_count_exempt_items_pay_no_tax():
    rows = [b(T0, high=1001.0, low=1000.0)]
    assert features.persistent_count([T0], rows, exempt=False) == 0
    assert features.persistent_count([T0], rows, exempt=True) == 1


def test_hourly_volume_counts_absent_buckets_as_time():
    rows = [b(T0 + 300 * i, high=1.0, low=1.0, high_vol=30, low_vol=30) for i in range(6)]
    # 360 units over 12 buckets = 1 h, even though only 6 have rows
    assert features.hourly_volume(rows, 12) == 360.0


def test_median_hourly_volume_counts_missing_hours_as_zero():
    rows = [
        b(T0, high=1.0, low=1.0, high_vol=5, low_vol=5),
        b(T0 + H, high=1.0, low=1.0, high_vol=10, low_vol=10),
        b(T0 + 4 * H, high=1.0, low=1.0, high_vol=15, low_vol=15),
    ]
    # hours 0..4 -> [10, 20, 0, 0, 30]; ignoring the gaps would give 20
    assert features.median_hourly_volume(rows) == 10
    assert features.median_hourly_volume([]) == 0.0


def test_median_hourly_volume_ignores_unknown_hours():
    rows = [Bucket(0, 120, 5, 100, 5), Bucket(3 * H, 120, 5, 100, 5)]
    assert features.median_hourly_volume(rows, frozenset({0, 3 * H})) == 10
    assert features.median_hourly_volume(rows, frozenset({0, H, 3 * H})) == 10


def test_vw_spread_is_like_for_like_with_1h_buckets():
    rows = [
        b(T0, high=110.0, low=100.0, high_vol=100, low_vol=100),
        b(T0 + 300, high=200.0, low=90.0, high_vol=1, low_vol=1),  # one wide, thin print pair
        b(T0 + 600, low=95.0, low_vol=99),  # a one-sided bucket still feeds its own side
    ]
    vw_high = (110 * 100 + 200 * 1) / 101
    vw_low = (100 * 100 + 90 * 1 + 95 * 99) / 200
    assert features.vw_spread(rows) == pytest.approx(vw_high - vw_low)
    # The raw median of the two two-sided 5m spreads would be (10 + 110) / 2 = 60.
    assert features.vw_spread(rows) < 15


def test_vw_spread_none_without_both_sides():
    assert features.vw_spread([b(T0, high=10.0)]) is None


def test_log_returns_only_across_adjacent_hours_with_that_side():
    rows = [
        b(T0, high=100.0, low=50.0),
        b(T0 + H, high=110.0, low=None),  # low side absent
        b(T0 + 2 * H, high=121.0, low=60.0),
        b(T0 + 4 * H, high=99.0, low=70.0),  # 2 h gap: no return for either side
        b(T0 + 5 * H, high=99.0, low=77.0),
    ]
    low, high = features.log_returns(rows)
    assert low == pytest.approx([math.log(77 / 70)])
    assert high == pytest.approx([math.log(1.1), math.log(1.1), 0.0])


def test_mad_sigma_per_side():
    # Low side alternates 1000/1004; high side is steady except one 5% outlier hour.
    rows = []
    for i in range(49):
        high = 1210.0 if i == 20 else 1100.0
        rows.append(b(T0 + i * H, high=high, low=1000.0 if i % 2 == 0 else 1004.0))
    low, high = features.log_returns(rows)
    assert len(low) == len(high) == 48
    # 24 up and 24 down moves of log(1.004): median 0, every deviation log(1.004)
    assert features.mad_sigma(low) == pytest.approx(1.4826 * math.log(1.004))
    # 46 zero returns: the outlier hour's two returns can't move the robust sigma
    assert features.mad_sigma(high) == 0.0


def test_tod_profile_normalised_and_never_zero():
    tz = "Europe/Tallinn"
    rows = [
        b(T0 + 10 * H, high=1.0, low=1.0, high_vol=500, low_vol=500),
        b(T0 + 34 * H, high=1.0, low=1.0, high_vol=200, low_vol=300),
    ]
    available = frozenset(range(T0, T0 + 48 * H, H))
    w = features.tod_profile(rows, tz, available=available)
    assert sum(w) == pytest.approx(1.0)
    assert min(w) > 0
    # All 48 hours were observed; the other clock hours are confirmed quiet.
    # Two observations per clock hour preserve the normalized seasonal shape.
    m = 1500 / 576
    assert w[12] == pytest.approx((1500 + m) / (1500 + 24 * m))
    assert w[0] == pytest.approx(m / (1500 + 24 * m))
    # Without coverage metadata the other clock hours are unknown, not confirmed quiet.
    assert features.tod_profile(rows, tz) == pytest.approx([1 / 24] * 24)


def test_tod_profile_missing_observations_cannot_invent_quiet_seasonality():
    available = frozenset(range(T0, T0 + 14 * 24 * H, H))
    observed = frozenset(t for t in available if features.local_hour(t, "UTC") != 11)
    rows = [b(t, high=2, low=1, high_vol=100, low_vol=100) for t in sorted(observed)]
    unknown_hour = features.tod_profile(rows, "UTC", available=observed)
    quiet_hour = features.tod_profile(rows, "UTC", available=available)
    assert unknown_hour == pytest.approx([1 / 24] * 24)
    assert quiet_hour[11] < quiet_hour[12] / 20


def test_tod_profile_rates_preserve_seasonality_under_unequal_observation_counts():
    all_hours = frozenset(range(T0, T0 + 14 * 24 * H, H))
    # The busy hour has half as many observed days. Its per-hour rate still exceeds the rest.
    available = frozenset(
        t for t in all_hours if t % (2 * 24 * H) < 24 * H or features.local_hour(t, "UTC") != 12
    )
    rows = [
        b(t, high=2, low=1, high_vol=200 if features.local_hour(t, "UTC") == 12 else 100, low_vol=0)
        for t in sorted(available)
    ]
    w = features.tod_profile(rows, "UTC", available=available)
    assert w[12] / w[11] > 1.9
    assert sum(w) == pytest.approx(1)


def test_tod_profile_counts_repeated_dst_hour_as_extra_exposure():
    start = int(datetime(2026, 10, 24, tzinfo=UTC).timestamp())
    available = frozenset(range(start, start + 3 * 24 * H, H))
    rows = [b(t, high=2, low=1, high_vol=100, low_vol=100) for t in sorted(available)]
    assert features.tod_profile(rows, "Europe/Tallinn", available=available) == pytest.approx(
        [1 / 24] * 24
    )


def test_tod_profile_flat_fallbacks():
    assert features.tod_profile([], "Europe/Tallinn") == [1 / 24] * 24
    rows = [b(T0, high=1.0, low=1.0, high_vol=99, low_vol=99)]
    assert features.tod_profile(rows, "Europe/Tallinn", flat=True) == [1 / 24] * 24


def test_local_hour_follows_tallinn_dst():
    summer = int(datetime(2026, 7, 1, 10, 0, tzinfo=UTC).timestamp())
    winter = int(datetime(2026, 12, 1, 10, 0, tzinfo=UTC).timestamp())
    assert features.local_hour(summer, "Europe/Tallinn") == 13  # EEST, UTC+3
    assert features.local_hour(winter, "Europe/Tallinn") == 12  # EET, UTC+2


def test_median_hourly_volume_includes_confirmed_quiet_hours_after_last_trade():
    rows = [Bucket(0, 120, 500, 100, 500), Bucket(H, 120, 500, 100, 500)]
    assert features.median_hourly_volume(rows, frozenset({0, H})) == 1000
    assert features.median_hourly_volume(rows, frozenset({0, H, 2 * H, 3 * H, 4 * H})) == 0


def test_median_hourly_side_volumes_count_known_quiet_hours_per_side():
    rows = [Bucket(0, 120, 7, 100, 50), Bucket(H, None, 0, 100, 40), Bucket(3 * H, 120, 9, 100, 30)]
    # Hours 0..3 known: sells 50, 40, 0, 30 -> 35; buys 7, 0, 0, 9 -> 3.5. Hour 2 unknown: 40, 7.
    assert features.median_hourly_side_volumes(rows, frozenset({0, H, 2 * H, 3 * H})) == (35, 3.5)
    assert features.median_hourly_side_volumes(rows, frozenset({0, H, 3 * H})) == (40, 7)
    assert features.median_hourly_side_volumes(rows) == (35, 3.5)  # no metadata: the span
    assert features.median_hourly_side_volumes([]) == (0.0, 0.0)
    assert features.median_hourly_side_volumes(rows, frozenset({-H})) == (0.0, 0.0)
