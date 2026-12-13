"""Use the same selected orders when attributing prediction improvements."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from ml import merchant_pick_check as picks  # noqa: E402
from ml import merchant_pick_support as support  # noqa: E402


def test_common_support_requires_the_exact_quote_and_quantity_and_an_unambiguous_menu():
    orders = pd.DataFrame([dict(ts=30, item_id=i, bid=100, ask=110, qty=4) for i in range(4)])
    menu = orders.copy()
    menu.loc[0, "ask"] = 109
    menu.loc[1, "ts"] = 7230
    menu.loc[2, "qty"] = 5
    assert support.match(orders, menu).tolist() == [False, False, False, True]
    with pytest.raises(ValueError):
        support.match(orders, pd.concat([menu, menu]))
    with pytest.raises(ValueError):
        support.match(orders, menu.iloc[:3])


def test_tail_errors_use_the_same_denominator_and_include_an_incomplete_percent():
    values = np.zeros(101)
    values[:3] = [-3, 4, 1]
    report = support.stats(values)
    assert report["tail_size"] == 2 and report["tail_mean"] == 3.5
    assert report["tail_mse_share"] == pytest.approx(25 / 26)
    assert report["mae_gp"] == pytest.approx(8 / 101)
    assert report["bias_gp"] == pytest.approx(2 / 101)
    assert support.stats(np.zeros(7))["tail_mse_share"] == 0
    with pytest.raises(ValueError):
        support.stats(np.array([np.nan]))


def test_decide_before_observation_with_one_position_per_family():
    menu = pd.DataFrame(
        {
            "ts": [30, 30, 30, 7230],
            "item_id": [1, 2, 3, 1],
            "family": [-1, -1, 3, -1],
            "bid": [25, 30, 35, 25],
            "qty": [2, 2, 4, 2],
            "cost": [50, 60, 140, 50],
            "buy_limit": [2, 2, 3, 2],
        }
    )
    rates = pd.DataFrame({picks.REFERENCE: [3, 2, 7, 1], "alternative": [1, 2, 7, -1]})
    result = picks.decisions(menu, rates)
    assert result[picks.REFERENCE].tolist() == [True, False, False, True]
    assert result.alternative.tolist() == [False, True, False, False]
    with pytest.raises(ValueError):
        picks.decisions(menu, rates.iloc[::-1])


def test_repeated_sizes_are_replayed_once_per_order_and_an_incomplete_clock_is_removed(monkeypatch):
    rows = pd.DataFrame(
        [
            dict(ts=t, item_id=2, bid=10, ask=12, qty=q, unit_profit=2)
            for t in (30, 7230)
            for q in (2, 4)
        ],
        index=[1, 2, 5, 6],
    )
    tape = SimpleNamespace(
        five=SimpleNamespace(index=lambda t: t // 300, seen=np.arange(48) * 300 + 315)
    )
    tape.five.seen[-1] = 0

    def settle(market, factory, frame, cutoff):
        assert not frame.duplicated(["ts", "item_id"]).any()
        return frame.assign(gain=0.25).reset_index(drop=True)

    monkeypatch.setattr(picks.labels, "measure", settle)
    result = picks.settled(tape, None, rows, 15000)
    assert result.index.tolist() == [1, 2]
    assert result.qty.tolist() == [2, 4]
    assert result.available.tolist() == [7215, 7215]


def test_frozen_board_and_new_order_go_to_different_comparisons():
    truth = pd.DataFrame(
        {
            "ts": [30, 30, 30],
            "item_id": [1, 1, 2],
            "qty": [2, 4, 3],
            "bid": [10, 10, 30],
            "unit_profit": [5, 5, 2],
            "gain": [1.0, 0.0, 1.0],
            "damage": [0.0, 0.1, 0.0],
            "occupied": [0.5, 2, 1],
            "pending": [0, 1.0, 0],
            "uncapped": [12, -4, 6],
        }
    )
    decision = pd.DataFrame({picks.REFERENCE: [True, False, True], "other": [False, True, True]})
    estimates = pd.DataFrame({picks.REFERENCE: [8, 2, 6], "other": [10, 5, 6]})
    result = picks.compare(truth, decision, estimates)
    assert result["other"]["shared_items"] == 2
    assert result["other"]["shared_orders"] == 1
    same = result["other"]["original_picks"]
    own = result["other"]["own_picks"]
    assert same["actual_gp"] == 16 and same["uncapped_gp"] == 18
    assert same["mae_gp"] == 0
    assert own["actual_gp"] == 2 and own["mae_gp"] == 4.5
    assert result["other"]["own_scored_by_original"]["mae_gp"] == 3
