import pytest

from ge_advisor.engine import filters
from ge_advisor.engine.model import Params

P = Params()


@pytest.mark.parametrize(
    ("n_ok", "k", "passes"),
    [(9, 12, True), (8, 12, False), (12, 12, True), (0, 12, False), (0, 0, False)],
)
def test_persistence_boundary(n_ok, k, passes):
    # 0.75 x 12 = 9 buckets is exactly the share; absent buckets are already counted in k.
    reason = filters.persistence(n_ok, k, P)
    assert (reason is None) is passes
    if not passes:
        assert reason == f"spread not persistent ({n_ok}/{k} buckets)"


def test_persistence_exact_share_survives_float_rounding():
    assert filters.persistence(7, 100, Params(two_sided_share=0.07)) is None


def test_persistence_zero_buckets_fails_even_with_zero_share():
    assert filters.persistence(0, 12, Params(two_sided_share=0.0)) is not None


def test_quotes():
    assert filters.quotes(1001, 1001, -20, 3).startswith("no room inside the spread")
    assert filters.quotes(1001, 1021, 0, 3) == "unit profit below minimum (0 < 3 gp)"
    assert filters.quotes(1001, 1023, 2, 3) == "unit profit below minimum (2 < 3 gp)"
    assert filters.quotes(1001, 1024, 3, 3) is None


def test_unit_profit_floor_never_drops_below_one_gp():
    assert filters.unit_profit_floor(1, 0) is None
    assert filters.unit_profit_floor(0, 0) == "unit profit below minimum (0 < 1 gp)"
    assert filters.unit_profit_floor(-1_500, 3) == "unit profit below minimum (-1,500 < 3 gp)"


def test_history_boundary():
    assert filters.history(7.0, P) is None
    assert filters.history(6.99, P) == "short history (6.99 of 7 days)"
    assert filters.history(3.0, P) == "short history (3.00 of 7 days)"


def test_price_anomaly_boundary():
    assert filters.price_anomaly(4.0, P) is None
    assert filters.price_anomaly(4.0001, P) is not None


def test_volume_spike_boundary():
    assert filters.volume_spike(5.0, P) is None
    assert filters.volume_spike(5.0001, P) is not None
    assert filters.volume_spike(None, P) == "no baseline volume"


def test_spread_spike_boundary():
    assert filters.spread_spike(3.0, P) is None
    assert filters.spread_spike(3.0001, P) is not None


def test_returns_count_boundary():
    assert filters.returns_count(24, 24) is None
    assert filters.returns_count(23, 300) is not None
    assert filters.returns_count(300, 23) is not None


SINCE = 1_000_000


@pytest.mark.parametrize(
    ("latest", "moved"),
    [
        (None, False),
        ((None, None, None, None), False),
        ((1100, SINCE, 1100, SINCE), True),  # instant-sell print above our ask, at window end
        ((1100, SINCE, 1100, SINCE - 1), False),  # same print but inside the window: stale
        ((1099, SINCE, 1099, SINCE), False),  # low == ask is not beyond it
        ((1002, SINCE + 5, 990, SINCE + 5), True),  # instant-buy print below our bid
        ((1003, SINCE + 5, 990, SINCE + 5), False),
        ((1002, None, 990, SINCE + 5), False),
    ],
)
def test_market_moved(latest, moved):
    assert filters.market_moved(latest, bid=1003, ask=1099, since=SINCE) is moved


def _hour(lows, high_vol=100, low_vol=100):
    from ge_advisor.engine.model import Bucket

    return [Bucket(i * 300, 1100.0, high_vol, low, low_vol) for i, low in enumerate(lows)]


@pytest.mark.parametrize(
    ("buys", "sells", "flagged"),
    # (buys - sells) / both: -0.17 is the bottom fifth's cut (R9), and 0 volume says nothing.
    [(415, 585, True), (420, 580, False), (0, 100, True), (100, 0, False), (0, 0, False)],
)
def test_sellers_dominated_at_the_bottom_fifth_of_order_flow(buys, sells, flagged):
    flag = filters.sellers_dominated(_hour([1000.0] * 12, high_vol=buys, low_vol=sells))
    assert (flag is not None) is flagged
    if flagged:
        assert flag.startswith(filters.FLAG_SELLERS)


def test_margin_under_one_15_minute_move_is_relative_to_the_items_own_moves():
    import math
    from itertools import pairwise

    zigzag = [1000.0, 1010.0] * 6  # log moves of +-0.995%: SD 1.04%, x sqrt(3) = 1.80%
    moves = [math.log(b / a) for a, b in pairwise(zigzag)]
    sd = (sum((m - sum(moves) / 11) ** 2 for m in moves) / 10) ** 0.5
    move = sd * math.sqrt(3)
    under, over = math.floor(1000 * move) - 1, math.ceil(1000 * move) + 1
    assert filters.edge_under_move(_hour(zigzag), 1000, under).startswith(
        filters.FLAG_EDGE_UNDER_MOVE
    )
    assert filters.edge_under_move(_hour(zigzag), 1000, over) is None
    # The same margins at a 10x price with the same relative moves: dimensionless, same answer.
    ten = [10 * x for x in zigzag]
    assert filters.edge_under_move(_hour(ten), 10_000, 10 * under) is not None
    assert filters.edge_under_move(_hour(ten), 10_000, 10 * over) is None
    # A flat price never flags a positive margin; too few traded buckets say nothing.
    assert filters.edge_under_move(_hour([1000.0] * 12), 1000, 1) is None
    assert filters.edge_under_move(_hour([1000.0, 1100.0]), 1000, 1) is None


def test_missing_five_minute_returns_do_not_create_a_volatility_flag():
    # A one-hour gap between two flat stretches gives no evidence of a large five-minute move.
    rows = _hour([100.0, 100.0] + [None] * 11 + [150.0, 150.0])
    for observations in (rows, [b for b in rows if b.avg_low]):
        assert filters._five_minute_variance(observations) == 0
        assert filters.edge_under_move(observations, bid=100, unit_profit=1) is None


@pytest.mark.parametrize(("periods", "under"), [(2, 330), (3, 269)])
def test_two_observed_sparse_returns_support_a_five_minute_variance_estimate(periods, under):
    # Opposite log(1.21) changes over k five-minute periods give a 15-minute SD of
    # sqrt(6/k) * log(1.21). Missing rows and empty prices agree at both horizons.
    gap = [None] * (periods - 1)
    rows = _hour([100, *gap, 121, *gap, 100])
    for observations in (rows, [row for row in rows if row.avg_low]):
        assert filters.edge_under_move(observations, 1000, under)
        assert filters.edge_under_move(observations, 1000, under + 1) is None


def test_mixed_flat_and_ten_minute_returns_use_elapsed_time_for_drift():
    # One flat 5-minute return and a 50% rise in 10 minutes imply a fitted drift of
    # log(1.5)/3 per 5 minutes. The resulting 15-minute SD is log(1.5)/sqrt(2) = 28.67%.
    rows = _hour([100, 100, None, 150])
    assert filters.edge_under_move(rows, 1000, 286)
    assert filters.edge_under_move(rows, 1000, 287) is None
    # Exactly the same log change per elapsed five minutes has zero residual variance.
    assert filters.edge_under_move(_hour([100, 110, None, 133.1]), 1000, 1) is None


def test_one_within_horizon_return_cannot_establish_volatility():
    assert filters.edge_under_move(_hour([100, 120, None, None, None, 200]), 100, 1) is None
