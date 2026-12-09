import random

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")
from ml.hourly_regime_execution import replay_hourly  # noqa: E402
from ml.selloff_execution import Bar, Side, replay  # noqa: E402


@pytest.mark.parametrize("price", [160, 1600])
@pytest.mark.parametrize("touch", [0.5, 1])
def test_short_window_preserves_every_frozen_execution_field(price, touch):
    rng = random.Random(9026)

    def bar():
        def side():
            if rng.randrange(10) == 0:
                return None
            return Side(max(1, price * rng.uniform(0.93, 1.06)), rng.randrange(300))

        return Bar(side(), side())

    for _ in range(15):
        history = [bar() for _ in range(12)]
        future = [bar() if rng.randrange(10) else None for _ in range(rng.choice([24, 72]))]
        args = (price, price + 4, rng.randrange(1, 800), False, history, future, touch)
        original = replay(*args)
        measured = replay_hourly(*args, 30)
        occupied = measured.pop("occupied_minutes")
        assert original == measured
        assert 20 <= occupied <= len(future) * 5


def test_later_dip_can_fill_only_the_three_hour_bid():
    quiet = Bar(Side(2100, 10000), Side(1900, 10000))
    dip = Bar(Side(1700, 10000), Side(1900, 10000))
    sale = Bar(Side(2100, 10000), Side(2100, 10000))
    bars = [quiet] * 72
    bars[30], bars[32] = dip, sale
    args = (1800, 2000, 10, False, [quiet] * 12, bars, 0.5)
    short, long = (replay_hourly(*args, minutes) for minutes in (30, 180))
    assert short["bought"] == 0 and short["occupied_minutes"] == 30
    assert (long["bought"], long["first_buy_minute"], long["first_sale_minute"]) == (10, 150, 160)
    assert long["occupied_minutes"] == 165 and long["net_cash_flow_gp"] == 1600


def test_partial_buy_waits_for_checkpoint_and_unsold_stock_occupies_exit():
    quiet = Bar(Side(2100, 20000), Side(1800, 20000))
    bars = [quiet] * 72
    bars[35] = Bar(Side(1800, 8), quiet.high)
    bars[36] = Bar(quiet.low, Side(2200, 20000))  # reaction bucket
    bars[-1] = None
    out = replay_hourly(1800, 2000, 400, False, [quiet] * 12, bars, 0.5, 180)
    assert 0 < out["bought"] < 400
    assert out["bought"] == out["inventory"] and out["first_sale_minute"] is None
    assert out["occupied_minutes"] == 360 and out["net_cash_flow_gp"] < 0
    assert out["pnl_lower_gp"] < out["net_cash_flow_gp"] < out["pnl_upper_gp"]
    miss = replay_hourly(1800, 2000, 400, False, [quiet] * 12, [quiet] * 72, 0.5, 180)
    assert miss["bought"] == 0 and miss["occupied_minutes"] == 180


def test_cheap_item_resale_sensitivity_changes_only_the_ask_match():
    history = [Bar(Side(399, 8000), Side(500, 10000))] * 12
    future = [Bar(Side(399, 8000), Side(500, 10000))] * 23 + [None]
    args = (400, 501, 20, False, history, future, 0.5, 30)
    original = replay_hourly(*args)
    alternative = replay_hourly(*args, smooth_resale=True)
    assert original["bought"] == alternative["bought"] == 20
    assert original["first_buy_minute"] == alternative["first_buy_minute"] == 5
    assert original["sold_at_ask"] == 0 and original["inventory"] == 20
    assert alternative["sold_at_ask"] == 20 and alternative["inventory"] == 0
    expensive = (1400, 1501, 20, False, history, future, 0.5, 30)
    assert replay_hourly(*expensive) == replay_hourly(*expensive, smooth_resale=True)


def test_four_hour_exit_keeps_bid_fixed_and_can_sell_after_the_two_hour_exit():
    quiet = Bar(Side(1800, 400), Side(1700, 400))
    late = Bar(Side(1800, 400), Side(2100, 400))
    bars = [quiet] * 48
    bars[35] = late
    args = (1800, 2000, 10, False, [quiet] * 12)
    short = replay_hourly(*args, bars[:24], 1, 30)
    long = replay_hourly(*args, bars, 1, 30)
    assert short["bought"] == long["bought"] == 10
    assert short["liquidated"] == 10 and short["occupied_minutes"] == 120
    assert long["sold_at_ask"] == 10 and long["occupied_minutes"] == 180
    assert long["net_cash_flow_gp"] == 1600 and long["uncertain_active_buckets"] == 0
    forced = replay_hourly(*args, [quiet] * 48, 1, 30)
    assert forced["liquidated"] == 10 and forced["occupied_minutes"] == 240
