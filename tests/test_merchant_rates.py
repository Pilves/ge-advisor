"""Ratio-of-sums checks for slot-hour evidence."""

import pytest

pytest.importorskip("numpy")

from ml.merchant_rates import STEP, comparison, dated  # noqa: E402


def test_pooled_hours_are_not_an_average_across_dates():
    actual = {i * STEP: (100, 3600) if i < 8 else (0, 3 * 3600) for i in range(16)}
    original = {t: (20, 3600) for t in actual}
    out = comparison(actual, original)
    assert out["delta_gp_per_occupied"] == 5
    assert out["daily_wins"] == 1
    assert out["day_low"] == -20 and out["day_high"] == 80
    assert out["block_low"] == out["block_high"] == 5
    assert comparison(actual, actual)["day_high"] == 0


def test_keep_zero_starts_and_reject_incomplete_or_unmatched_dates():
    data = {t * STEP: (10, 3600) for t in range(16)}
    data[0] = 0, 0
    assert dated(data)[0].tolist() == [70, 25200]
    with pytest.raises(ValueError):
        dated({**data, 0: (1, 0)})
    missing = {t: v for t, v in data.items() if t != STEP}
    with pytest.raises(ValueError, match="complete"):
        dated(missing)
    with pytest.raises(ValueError, match="Unmatched"):
        comparison(missing, data)
