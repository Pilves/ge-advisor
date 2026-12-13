"""Price availability, target timing, controls and probability metrics."""

from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

import numpy as np

from ml.checkin_queue import paths
from ml.checkin_turnover import features as f
from ml.checkin_turnover import rank
from ml.checkin_turnover.audit import label
from ml.checkin_turnover.report import assess, calibration
from ml.roundtrip.market import BAR, DAY, STEP, Grid


def test_recent_uses_only_completed_timely_bars_on_the_right_side():
    bars = np.zeros((145, 1), dtype=BAR)
    seen = np.zeros(145, dtype=np.int64)
    t = f.GAP
    for j in (141, 142, 143, 144):
        bars[j, 0] = (3.99 if j == 141 else 4, 25, 11 if j == 141 else 10, 30)
        seen[j] = (j + 1) * STEP + 1
    seen[143] = t + f.OFFSET
    grid = Grid(0, STEP, bars, seen)
    stats, last = f.recent(grid, t, np.array([0]), np.array([4]), np.array([10]))
    values = dict(zip(f.RECENT, stats[0], strict=True))
    for side in ("bid", "ask"):
        assert values[side + "_through_1h"] == 0.5
        assert values[side + "_same_1h"] == 0.5
        assert values[side + "_active_1h"] == pytest.approx(1 / 6)
    assert values["bid_near_6h"] == 1
    assert values["ask_near_6h"] == 0.5
    assert last == t - STEP + 1
    bars[143:, 0] = (100, 100, 100, 100)
    assert np.array_equal(stats, f.recent(grid, t, np.array([0]), np.array([4]), np.array([10]))[0])


def test_completion_is_relative_to_observed_purchase_not_requested_units():
    records = np.zeros((4, paths.FIELDS), dtype=np.int64)
    records[:, paths.BID] = 10
    records[:, paths.CREDIT] = 12
    records[:, paths.MARK] = 5
    records[:, paths.BUY_MAIN] = [0, 4, 8, 1]
    records[:, paths.SELL_MAIN] = [8, 4, 2, 0]
    net, ticks, full = f.outcome(records, 8, 16, 0)
    np.testing.assert_array_equal(net, np.array([0, 8, -26, -5]) / 16)
    assert ticks.tolist() == [1, 2, 3, 3]
    assert full.tolist() == [False, True, False, False]


def test_extreme_target_clipping_preserves_the_signal_and_order():
    records = np.zeros((1, paths.FIELDS), dtype=np.int64)
    records[0, paths.BID] = 10
    records[0, paths.CREDIT] = 40
    records[0, paths.BUY_MAIN] = records[0, paths.BUY_CROWDED] = 20
    records[0, paths.SELL_MAIN] = 20
    snapshot = SimpleNamespace(
        indices=np.array([0]), menu=SimpleNamespace(bid=np.array([10]), edge=np.array([1]))
    )
    future = SimpleNamespace(data=records)
    values = f.targets(snapshot, np.array([0]), np.array([5]), future)
    assert values.tolist() == [[2, 2, 1], [-2, 3, 0]]
    records[0, paths.BID] = 11
    with pytest.raises(ValueError):
        f.targets(snapshot, np.array([0]), np.array([5]), future)


def test_combination_requires_both_scenarios_and_preserves_a_positive_scale():
    forecast = rank.Forecast((4, 9), (0.3, 0.4), (2, 2), (0.5, 0.125), (0.36, 0.25))
    assert forecast.score("past", 1, 2, 24, 8) == 6
    assert forecast.score("chance", 1, 2, 24, 8) == pytest.approx(2.4)
    assert forecast.score("joint", 1, 2, 24, 8) == 2
    assert forecast.score("blend", 8, 2, 24, 8) == 4
    assert forecast.score("size", 1, 2, 24, 8) == 12
    assert forecast.score("crowded", 1, 2, 24, 8) == 1
    assert rank.geometric(-1, -1) == 0
    with pytest.raises(ValueError):
        forecast.score("size", 1, 5, 4, 100)


def test_forecast_does_not_extend_partial_tickets_or_exceed_the_quarter():
    ticket = SimpleNamespace(qty=9, cost=90, bid=10, item_id=3)
    limits = {3: (10, 24)}
    assert rank.estimate_size(ticket, 5000, limits) == 9
    ticket.qty, ticket.cost = 10, 100
    assert rank.estimate_size(ticket, 510, limits) == 12
    assert rank.estimate_size(ticket, 5000, limits) == 24
    with pytest.raises(ValueError):
        rank.estimate_size(ticket, 399, limits)


@pytest.mark.parametrize(("clock", "latest"), [(9, 1), (10, 10 + f.OFFSET)])
def test_future_model_or_late_data_is_rejected_even_without_tickets(clock, latest):
    snapshot = SimpleNamespace(t=clock, latest=latest)
    with pytest.raises(ValueError):
        rank.predict({"fit": {"cutoff": 10}}, snapshot, [])


def test_probability_uses_actual_quantity_and_terminal_sale_collection():
    t = 1794988800
    order = [3, 3, 5, 100, 10, t, None, 0]
    sale = [3, 3, 5, 100, 4, t + DAY // 2, 6, 0]
    row = dict(
        at=t,
        equal=10,
        result=dict(t=t + DAY, last_fills=[[3, 4]]),
        orders=[dict(orders=[order], fills=[]), dict(orders=[sale], fills=[[3, 4]])],
    )
    record = label(row, [[t, 3, 10, [1, 0.25], [0.5, 0.5]]])[0]
    assert (record["complete"], record["sold"], record["qty"]) == (1, 4, 10)
    r = assess(record)
    assert r["probability"] == r["history"] == 0.5
    assert all(v["brier"] == 0.25 for v in calibration([r]))
    row["result"]["last_fills"] = [[3, 3]]
    assert not label(row, [[t, 3, 10, [1, 0.25], [0.5, 0.5]]])[0]["complete"]
