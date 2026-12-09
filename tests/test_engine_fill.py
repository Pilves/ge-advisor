from datetime import UTC, datetime

import pytest

from ge_advisor.engine import fill
from ge_advisor.engine.model import Bucket

TZ = "Europe/Tallinn"
NOW = int(datetime(2026, 11, 17, 12, 0, tzinfo=UTC).timestamp())  # 14:00 in Tallinn
FLAT = [1 / 24] * 24


def recent_ts(k=12):
    return [NOW - 300 * (k - j) for j in range(k)]


def test_crossing_volume_counts_only_crossing_buckets():
    ts = recent_ts(5)
    rows = [
        Bucket(ts[0], avg_high=1100.0, high_vol=7, avg_low=1000.0, low_vol=11),  # both cross
        Bucket(ts[1], avg_high=1099.0, high_vol=13, avg_low=1003.0, low_vol=17),  # at the quotes
        Bucket(ts[2], avg_high=1098.9, high_vol=19, avg_low=1003.1, low_vol=23),  # just inside
        Bucket(ts[3], avg_high=None, high_vol=0, avg_low=None, low_vol=0),
        Bucket(ts[4], avg_high=1200.0, high_vol=29, avg_low=None, low_vol=0),
    ]
    assert fill.crossing_volume(rows, bid=1003, ask=1099) == (11 + 17, 7 + 13 + 29)


@pytest.mark.parametrize(
    ("pos_bp", "capture"),
    [
        (500.0, 0.5),
        (0.0, 0.5),
        (-10.0, 0.5),  # a band's lower edge belongs to it, as in R4's simulator
        (-10.0001, 0.35),
        (-50.0, 0.35),
        (-50.0001, 0.05),
        (-100.0, 0.05),
        (-100.0001, 0.01),
        (-5000.0, 0.01),
    ],
)
def test_touch_capture_bands_and_boundaries(pos_bp, capture):
    assert fill.touch_capture(pos_bp) == capture


def test_touch_volume_weights_each_bucket_by_where_the_quote_sits():
    ts = recent_ts(4)
    rows = [
        # Bid 1000: lows 990 (+100 bp), 1001 (-10 bp), 1004 (-40 bp), 1006 (-60 bp).
        # Ask 2000: highs 2010 (+50 bp), 1998 (-10 bp), 1990 (-50 bp), 1970 (-150 bp).
        Bucket(ts[0], avg_high=2010.0, high_vol=100, avg_low=990.0, low_vol=100),
        Bucket(ts[1], avg_high=1998.0, high_vol=100, avg_low=1001.0, low_vol=100),
        Bucket(ts[2], avg_high=1990.0, high_vol=100, avg_low=1004.0, low_vol=100),
        Bucket(ts[3], avg_high=1970.0, high_vol=100, avg_low=1006.0, low_vol=100),
    ]
    buy, sell = fill.touch_volume(rows, bid=1000, ask=2000)
    assert buy == pytest.approx(50 + 50 + 35 + 5)
    assert sell == pytest.approx(50 + 50 + 35 + 1)
    # A side that did not trade in a bucket contributes nothing.
    empty = [Bucket(ts[0], avg_high=None, high_vol=0, avg_low=None, low_vol=0)]
    assert fill.touch_volume(empty, bid=1000, ask=2000) == (0, 0)


def test_tod_ratio_flat_profile_is_horizon_over_window():
    # Flat profile: the ratio is just elapsed time, H / (K x 5 min) = 12 H / K.
    assert fill.tod_ratio(recent_ts(12), NOW, 2.0, FLAT, TZ) == pytest.approx(2.0)
    assert fill.tod_ratio(recent_ts(6), NOW, 1.0, FLAT, TZ) == pytest.approx(2.0)


def test_future_weight_partial_step():
    # 1.1 h = 13.2 steps of 5 min; with a flat profile that's 1.1 h worth of weight.
    assert fill.future_weight(NOW, 1.1, FLAT, TZ) == pytest.approx(1.1 / 24)


def test_tod_ratio_scales_by_profile_hours():
    # Recent window 11:00-11:55 UTC = 13:00 Tallinn; next 2 h = 14:00 and 15:00 Tallinn.
    w = [0.0] * 24
    w[13], w[14], w[15] = 0.1, 0.05, 0.15
    w[0] = 1 - sum(w)
    assert fill.window_weight(recent_ts(12), w, TZ) == pytest.approx(0.1)
    assert fill.future_weight(NOW, 2.0, w, TZ) == pytest.approx(0.05 + 0.15)
    assert fill.tod_ratio(recent_ts(12), NOW, 2.0, w, TZ) == pytest.approx(2.0)
    # A quiet upcoming period shrinks the expectation even with the same recent flow.
    w[14], w[15] = 0.01, 0.01
    assert fill.tod_ratio(recent_ts(12), NOW, 2.0, w, TZ) == pytest.approx(0.2)


@pytest.mark.parametrize("horizon", [float("inf"), float("nan"), -1])
def test_future_weight_rejects_invalid_horizon(horizon):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        fill.future_weight(NOW, horizon, [1 / 24] * 24, TZ)


@pytest.mark.parametrize("horizon", [0.25, 2.0])
def test_future_weight_near_hour_boundary_credits_only_actual_seconds(horizon):
    now = int(datetime(2026, 11, 17, 12, 59, 59, tzinfo=UTC).timestamp())
    w = [0.1 / 23] * 24
    w[12] = 0.9
    expected = (w[12] + (horizon * 3600 - 1) * w[13]) / 3600
    assert fill.future_weight(now, horizon, w, "UTC") == pytest.approx(expected)


@pytest.mark.parametrize(
    "date, expected",
    [
        ((2026, 3, 29, 0, 30), {2: 0.5, 4: 1, 5: 0.5}),
        ((2026, 10, 25, 0, 30), {3: 1.5, 4: 0.5}),
    ],
)
def test_future_weight_integrates_real_elapsed_time_across_dst(date, expected):
    now = int(datetime(*date, tzinfo=UTC).timestamp())
    for hour in range(24):
        w = [0.0] * 24
        w[hour] = 1
        assert fill.future_weight(now, 2, w, TZ) == pytest.approx(expected.get(hour, 0))


def test_future_weight_handles_fractional_offset_dst_transition_inside_clock_hour():
    # Chatham returns from 03:45 to 02:45; jumping directly to the next wall-clock hour
    # would miss the quarter-hour spent in hour2 between two pieces of hour3.
    now = int(datetime(2026, 4, 4, 13, 30, tzinfo=UTC).timestamp())
    w = [0.0] * 24
    w[2], w[3] = 0.2, 0.8
    assert fill.future_weight(now, 1, w, "Pacific/Chatham") == pytest.approx(
        0.25 * 0.2 + 0.75 * 0.8
    )


@pytest.mark.parametrize(
    ("trail", "base", "weight", "factor"),
    [
        (99.0, 9_999.0, 0.5, 999 / 99),  # sqrt(100 x 10,000) - 1 = 999 units
        (99.0, 9_999.0, 0.0, 9_999 / 99),  # the usual pace alone
        (24_000.0, 20_000.0, 0.0, 20_000 / 24_000),
        (99.0, 9_999.0, 1.0, 1.0),  # the trailing hour alone
        (0.0, 9_999.0, 0.25, 1.0),  # no trailing flow on the side: left as it is
    ],
)
def test_flow_blend_is_a_log_blend_of_the_trailing_and_usual_pace(trail, base, weight, factor):
    assert fill.flow_blend(trail, base, weight) == pytest.approx(factor)
