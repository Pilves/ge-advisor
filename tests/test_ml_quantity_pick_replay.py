from types import SimpleNamespace

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from ml import quantity_pick_replay as study  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402


def quotes(*profit):
    return [
        {"ts": 500, "rank": n, "item_id": 10 + n, "ask": 50, "qty": n * 3, "rank_ep": gp}
        for n, gp in enumerate(profit, start=1)
    ]


def test_candidate_uses_full_funded_terms_and_half_native_weight():
    menu = quotes(1000, 750, 499)
    seen = []

    def predict(ts, item, ask, qty):
        seen.append((ts, item, ask, qty))
        return {"model": {11: 0, 12: 0.6, 13: 1}[item]}

    chosen, audit = study.quantity_pick(menu, predict)
    assert seen == [(500, 11, 50, 3), (500, 12, 50, 6), (500, 13, 50, 9)]
    assert chosen is menu[1] and audit["supported"]
    assert [e["adjusted_gp"] for e in audit["scores"]] == [500, 600, 499]


def test_one_missing_prediction_defers_entire_menu_even_when_last_rank_is_unsupported():
    menu = quotes(1000, 750, 499)
    chosen, audit = study.quantity_pick(
        menu, lambda ts, item, *args: {11: {"model": 0}, 12: {"model": 1}, 13: None}[item]
    )
    assert chosen is menu[0] and not audit["supported"]
    assert [e["adjusted_gp"] for e in audit["scores"]] == [500, 750, None]
    assert study.quantity_pick(menu, None)[0] is menu[0]


def test_half_up_integer_gp_ties_retain_engine_order():
    menu = quotes(201, 101)
    chosen, audit = study.quantity_pick(menu, lambda ts, i, *args: {"model": int(i == 12)})
    assert chosen is menu[0]
    assert [e["adjusted_gp"] for e in audit["scores"]] == [101, 101]


@pytest.mark.parametrize("bad", [None, -0.01, 1.01, float("nan")])
def test_invalid_menu_order_or_forecast_fails_closed(bad):
    menu = quotes(1, 1)
    if bad is None:
        menu.reverse()
    with pytest.raises(ValueError):
        study.quantity_pick(menu, lambda *args: {"model": bad})


def test_terminal_sale_can_use_earlier_development_receipts_without_changing_forward_clock():
    t = 172800
    actual = study.valuation.TERMINAL
    a = {"inventory": {7: {"units": 3, "cost_gp": 120}}, "cash_change_gp": -120}
    tape = SimpleNamespace(bars={(7, t): Bar(low=Side(50, 20))}, exempt={7})
    result = study.valuation.liquidation(a, tape, {t}, terminal=t)
    assert result["net_proceeds_gp"] == 100
    assert result["unpriced_units_by_item"] == {7: 1}
    assert result["additional_occupied_minutes"] == 30
    assert result["orders"][0]["ts"] == t
    assert study.valuation.TERMINAL == actual
    assert study.valuation.liquidation(a, tape, {t})["net_proceeds_gp"] == 0


def test_no_occupied_hour_cannot_pass_ranking_gate(monkeypatch):
    account = study.state.PaperAccount("empty")
    empty = dict(account.finish(), uncertain_active_buckets=0)
    empty["decisions"] = [{"ts": t, "action": "abstain"} for t in study.ISSUES]
    empty["status"] = {"abstain": len(study.ISSUES)}
    terminal_receipts = {t: t + 310 for t in range(study.TERMINAL, study.TERMINAL + 1800, 300)}
    monkeypatch.setattr(
        study.replay,
        "ExecutionTape",
        lambda *args: SimpleNamespace(bars={}, exempt=set(), known=lambda _: terminal_receipts),
    )
    paths = {t: {a: empty for a in study.ARMS} for t in study.state.TOUCHES}
    result = study.evaluate(paths, None, 2**62)
    assert not result["development_gate_passed"]
    for scenario in result["scenarios"].values():
        assert scenario["comparisons"]["engine"]["rate_difference_gp_per_occupied_hour"] is None
        assert scenario["arms"]["quantity"]["fallback_menus"] == 0


def test_public_decision_trace_keeps_rank_two_reason_after_private_scratch_is_removed():
    menu = [dict(row, bid=25) for row in quotes(100, 90)]
    choice, reason = study.quantity_pick(menu, lambda ts, i, *args: {"model": int(i == 12)})
    entry = {
        "ts": 500,
        "action": "accepted",
        "menu": [study.terms(r) for r in menu],
        "choice": study.terms(choice),
        "forecast": reason,
    }
    traces = study.decision_trace([entry, {"ts": 4100, "action": "busy"}])
    assert traces[0]["choice"] == study.terms(menu[1])
    assert traces[0]["own_native"] == study.terms(menu[0])
    assert [s["adjusted_gp"] for s in traces[0]["compared_forecasts"]] == [50, 90]
    assert traces[1] == {"ts": 4100, "action": "busy"}
