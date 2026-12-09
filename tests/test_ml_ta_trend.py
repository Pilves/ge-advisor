"""Formula, coverage and input-window checks for the deterministic trend features."""

import pytest

np = pytest.importorskip("numpy")

from ml.ta_trend import features  # noqa: E402


def tape(prices):
    low = np.asarray(prices, dtype=float).reshape(12, -1)
    return low, np.ones_like(low), low + 5, np.ones_like(low)


def test_exact_log_rsi_average_spread_and_z():
    # Exactly four doublings, one halving and three zero returns in the last eight steps.
    price = [5, 6, 7, 10, 20, 20, 40, 20, 20, 40, 80, 80]
    out = features(*tape(price))
    tail = np.array(price[-8:])
    assert out["ta_rsi8"][0] == pytest.approx(80)
    assert out["ta_sma3_8"][0] == pytest.approx(tail[-3:].mean() / tail.mean() - 1)
    assert out["ta_z8"][0] == pytest.approx((tail[-1] - tail.mean()) / tail.std())
    assert not out["ta_missing9"][0] and not out["ta_missing8"][0]


def test_rising_falling_and_flat_columns_preserve_order_and_price_scale():
    columns = np.column_stack((np.arange(12, 0, -1), [100.15] * 12, np.arange(1, 13)))
    first = features(*tape(columns))
    scaled = features(*tape(columns * [1024, 1000, 7]))
    for name in first:
        np.testing.assert_allclose(first[name], scaled[name], atol=1e-13)
    np.testing.assert_allclose(first["ta_rsi8"], [0, 50, 100])
    assert first["ta_sma3_8"][0] < 0 < first["ta_sma3_8"][2]
    assert first["ta_z8"][0] < 0 < first["ta_z8"][2]
    assert first["ta_z8"][1] == first["ta_sma3_8"][1] == 0


@pytest.mark.parametrize(
    "bad_price,bad_volume", [(np.nan, 1), (0, 1), (-10, 1), (10, 0), (10, np.inf)]
)
def test_gap_marks_only_the_affected_window_even_with_prices_on_either_side(bad_price, bad_volume):
    low, sell, high, buy = tape(np.arange(1, 13))
    full = features(low, sell, high, buy)
    low[-9, 0] = bad_price
    sell[-9, 0] = bad_volume
    gap = features(low, sell, high, buy)
    assert gap["ta_rsi8"][0] == 50 and gap["ta_missing9"][0]
    assert not gap["ta_missing8"][0]
    for key in ("ta_sma3_8", "ta_z8"):
        np.testing.assert_array_equal(gap[key], full[key])
    low[-5, 0] = bad_price
    sell[-5, 0] = bad_volume
    gap = features(low, sell, high, buy)
    assert gap["ta_sma3_8"][0] == gap["ta_z8"][0] == 0
    assert gap["ta_missing9"][0] and gap["ta_missing8"][0]


def test_unneeded_older_hours_and_buyer_side_cannot_change_trend():
    low, sell, high, buy = tape(np.arange(1, 13))
    baseline = features(low, sell, high, buy)
    low[:3] = np.nan
    sell[:3] = 0
    high[:] = 1_000_000
    buy[:] = 25_000
    changed = features(low, sell, high, buy)
    for name in baseline:
        np.testing.assert_array_equal(changed[name], baseline[name])
    with pytest.raises(ValueError, match="12 chronological"):
        features(low[1:], sell[1:], high[1:], buy[1:])
    with pytest.raises(ValueError, match="same shape"):
        features(low, sell[:-1], high, buy)
