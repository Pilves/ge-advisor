from types import SimpleNamespace

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from ml import shared_bankroll as study  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402


def matched(item, cost, *, group=None):
    return {
        "ts": 0,
        "item_id": item,
        "bid": cost,
        "qty": 1,
        "limit_remaining": 1,
        "family": ("item", item) if group is None else ("group", group),
        "bought": 1,
        "inventory": 0,
        "occupied_minutes": 30,
        "net_cash_flow_gp": 10,
        "realized_matched_gp": 10,
    }


def test_slots_share_one_wallet_and_require_observable_settlement():
    a = study.Portfolio()
    quotes = [matched(1, 70_000_000), matched(2, 40_000_000)]
    known = {t: t + 315 for t in range(300, 1800, 300)}
    with pytest.raises(ValueError, match="Overcommitted"):
        a.place(quotes, known)
    assert a.cash == study.CAPITAL and a.pending == {}
    a.place([quotes[0], matched(2, 20_000_000)], known)
    assert a.cash == 10_000_000
    a.release(1800)
    a.release(1815)
    assert len(a.pending) == 2 and not a.debits
    a.release(1816)
    assert a.cash == study.CAPITAL + 20 and not a.pending
    assert [r[0] for r in a.debits] == [0, 1]
    a.release(1800 + 14400)
    assert not a.debits


def test_family_uniqueness_survives_rejection_and_forecast_fallback_ties():
    a = study.Portfolio()
    known = {t: t + 300 for t in range(300, 1800, 300)}
    with pytest.raises(ValueError, match="Repeated exposure"):
        a.place([matched(1, 10, group=66), matched(2, 10, group=66)], known)
    assert not a.orders and a.cash == study.CAPITAL
    assert study.best_indices([-800, 1, -1, 2, 2], 4) == [3, 4, 1, 0]


def test_terminal_depth_is_shared_per_item_across_the_portfolio():
    t = 7200
    cash = {
        "inventory": {1: {"units": 10, "cost_gp": 100}, 2: {"units": 5, "cost_gp": 40}},
        "cash_change_gp": -100,
    }
    tape = SimpleNamespace(
        exempt={1, 2}, bars={(1, t): Bar(low=Side(20, 19)), (2, t): Bar(low=Side(30, 50))}
    )
    out = study.sale.liquidation(cash, tape, {t}, terminal=t, slots=8)
    assert [(r["item_id"], r["units"]) for r in out["orders"][:2]] == [(1, 1), (2, 5)]
    assert out["unpriced_units_by_item"] == {1: 9}
    assert out["net_proceeds_gp"] == 170


def test_final_sale_waits_for_last_receipt_and_reserves_that_slot():
    t = 7200
    stock = {i: {"units": 1, "cost_gp": 100 - i} for i in (1, 2, 3)}
    known = {t, t + 300}
    tape = SimpleNamespace(
        exempt=set(stock), bars={(i, u): Bar(low=Side(80, 100)) for i in stock for u in known}
    )
    out = study.sale.liquidation(
        {"inventory": stock, "cash_change_gp": -200},
        tape,
        known,
        terminal=t,
        slots=2,
        pending=[{"item_id": 1, "release": t, "receipt": t + 15}],
    )
    assert [(r["ts"], r["item_id"]) for r in out["orders"]] == [(t, 2), (t + 300, 1), (t + 300, 3)]
