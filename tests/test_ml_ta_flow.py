import pytest

np = pytest.importorskip("numpy")

from ml import ta_flow  # noqa: E402


def market(n=21):
    return tuple(np.full((12, n), number) for number in (100.0, 30.0, 120.0, 10.0))


def test_persistence_requires_adjacent_signed_imbalances_with_shared_magnitude():
    low, sell, high, buy = market(3)
    sell[-4:, 0], buy[-4:, 0] = [60, 80, 70, 30], [40, 20, 30, 70]
    sell[-4:, 1], buy[-4:, 1] = buy[-4:, 0], sell[-4:, 0]
    sell[-4:, 2], buy[-4:, 2] = [75, 25, 75, 25], [25, 75, 25, 75]
    result = ta_flow.features(low, sell, high, buy)

    assert list(result) == ta_flow.FEATURES
    np.testing.assert_allclose(result["ta_sell_persistence"], [0.2, -0.2, 0])


def test_down_volume_weights_contemporaneous_trades_and_fixed_price_is_neutral():
    low, sell, high, buy = market(2)
    low[-4:, 0], sell[-3:, 0] = [100, 95, 97, 97], [100, 20, 40]
    result = ta_flow.features(low, sell, high, buy)
    np.testing.assert_allclose(result["ta_down_volume"], [0.5, 0])
    rescaled = ta_flow.features(low * 12, sell * 7, high * 12, buy * 7)
    for name in result:
        np.testing.assert_allclose(rescaled[name], result[name])


def test_breadth_excludes_the_scored_item_and_uses_geometric_midpoint():
    low, sell, high, buy = market()
    low[-1, 1:11] = 105
    high[-1, 1:11] = 100  # Ten midpoint declines despite rising seller prices.
    high[-1, 11:19] = 125  # Eight advances, two flat, plus focal column zero.
    result = ta_flow.features(low, sell, high, buy)
    assert result["ta_peer_breadth"][0] == pytest.approx(2 / 20)
    assert result["ta_breadth_persistence"][0] == pytest.approx((2 / 20) * 0.5)

    for focal_close in (50, 500):
        low[-1, 0] = focal_close
        changed = ta_flow.features(low, sell, high, buy)
        assert changed["ta_peer_breadth"][0] == result["ta_peer_breadth"][0]
    low[:3, 0] = np.nan  # It also excludes itself if the focal item is outside the peer universe.
    changed = ta_flow.features(low, sell, high, buy)
    assert changed["ta_peer_breadth"][0] == result["ta_peer_breadth"][0]
    assert changed["ta_breadth_missing"][0] == 0
    assert changed["ta_breadth_missing"][1:].all()  # Remaining members have only nineteen peers.


def test_each_missing_prefix_or_side_produces_its_own_support_flag():
    low, sell, high, buy = market()
    high[-3, 0] = np.nan  # The seller path remains funded and the last two midpoints exist.
    low[-3, 1] = np.nan
    sell[-2, 2] = 0  # Unfunded price cannot support either local signal or breadth membership.
    result = ta_flow.features(low, sell, high, buy)
    assert result["ta_persistence_missing"][:3].tolist() == [1, 1, 1]
    assert result["ta_down_volume_missing"][:3].tolist() == [0, 1, 1]
    assert result["ta_breadth_missing"][:3].tolist() == [1, 1, 0]
    assert result["ta_breadth_persistence"][0] == 0
    assert all(np.isfinite(value).all() for value in result.values())


def test_rejects_misaligned_or_incorrect_asof_windows():
    low, sell, high, buy = market()
    with pytest.raises(ValueError, match="aligned"):
        ta_flow.features(low, sell[:-1], high, buy)
    with pytest.raises(ValueError, match="aligned"):
        ta_flow.features(low[:-1], sell[:-1], high[:-1], buy[:-1])
