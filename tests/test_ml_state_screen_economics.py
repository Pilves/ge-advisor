import json
from types import SimpleNamespace

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from ge_advisor.engine.tax import net_proceeds  # noqa: E402
from ml import feasible_menu_forward as funded  # noqa: E402
from ml import native_bankroll  # noqa: E402
from ml import state_screen_economics as econ  # noqa: E402

KNOWN = set(range(funded.START, funded.TERMINAL + 1800, 300))
TAPE = SimpleNamespace(bars={}, exempt=set())


def path(learned=False, switch_days=7, late_residual=0, only_last_wins=False, empty=False):
    issues = [d + 3600 for d in funded.DAYS]
    orders, decisions = [], []
    for ts in funded.ISSUES:
        entry = {"ts": ts, "action": "busy" if ts - 3600 in issues and not empty else "abstain"}
        if ts in issues and not empty:
            day = issues.index(ts)
            held = late_residual if day == 6 else 0
            sold = 10 - held
            ask = (170 if day == 6 else 104) if only_last_wins else 110 if learned else 105
            proceeds = net_proceeds(ask) * sold
            orders.append(
                {
                    "ts": ts,
                    "item_id": 33,
                    "bid": 100,
                    "ask": ask,
                    "qty": 10,
                    "buy_limit": 10,
                    "occupied_minutes": 120,
                    "bought": 10,
                    "sold_at_ask": sold,
                    "liquidated": 0,
                    "inventory": held,
                    "net_cash_flow_gp": proceeds - 1000,
                    "realized_matched_gp": proceeds - sold * 100,
                    "uncertain_active_buckets": 0,
                }
            )
            entry.update(action="accepted", chosen_rank=2 if learned and day < switch_days else 1)
        decisions.append(entry)
    return {"account": native_bankroll.fund(orders), "decisions": decisions, "status": {}}


def paths():
    return {
        touch: {arm: path(arm == "learned_five") for arm in econ.ARMS} for touch in econ.TOUCHES
    }


def test_funded_gain_passes_on_both_execution_settings_and_both_controls():
    data = paths()
    report = econ.evaluate(json.loads(json.dumps(data)), TAPE, KNOWN)
    assert report["decision"] == "owner_validation_only"
    assert sum(report["issue_counts_by_date"].values()) == 167
    for scenario in report["scenarios"].values():
        summary = scenario["arms"]["learned_five"]
        assert summary["bought_units"] == 70 == summary["sold_at_ask_units"]
        assert summary["residual_units"] == 0
        assert summary["gain_at_cost_per_calendar_hour"] == pytest.approx(560 / 168)
        for pair in scenario["comparisons"].values():
            assert (
                pair["cost_marked_wealth_difference_gp"] == pair["liquidation_difference_gp"] == 350
            )
            assert pair["shared_recovery_difference_bounds_gp"] == [350, 350]
            assert pair["rate_minus_two_day_block_se"] == 25


def test_full_touch_liquidation_can_veto_a_gain_at_cost_and_on_rate():
    data = paths()
    data["1"]["learned_five"] = path(True, late_residual=5)
    result = econ.evaluate(json.loads(json.dumps(data)), TAPE, KNOWN)
    assert result["decision"] == "missed"
    pair = result["scenarios"]["1"]["comparisons"]["engine"]
    assert pair["cost_marked_wealth_difference_gp"] == 310
    assert pair["liquidation_difference_gp"] == -190
    summary = result["scenarios"]["1"]["arms"]["learned_five"]
    assert summary["inventory_at_cost_gp"] == 500
    assert summary["residual_share_of_bought_units"] == 5 / 70
    assert summary["liquidation_proxy"]["additional_occupied_minutes"] == 30
    assert summary["liquidation_proxy"]["unpriced_units_by_item"] == {33: 5}
    assert not result["criteria"]["1_higher_liquidation_wealth_vs_engine"]


def test_four_deviation_dates_and_day_uncertainty_are_distinct_gates():
    data = paths()
    data["0.5"]["learned_five"] = path(True, switch_days=3, only_last_wins=True)
    report = econ.evaluate(data, TAPE, KNOWN)
    assert report["decision"] == "missed"
    pair = report["scenarios"]["0.5"]["comparisons"]["engine"]
    assert pair["difference_gp_per_hour"] > 0 > pair["rate_minus_two_day_block_se"]
    assert not report["criteria"]["primary_deviates_on_four_dates"]
    assert not report["criteria"]["primary_day_block_gain_vs_engine"]


def test_clock_and_terminal_gaps_prevent_an_economic_verdict():
    data = paths()
    data["1"]["frequency"]["decisions"].pop(5)
    result = econ.evaluate(data, TAPE, KNOWN - {funded.START + 300, funded.TERMINAL + 1500})
    assert result["decision"] == "incomplete"
    assert "1_frequency" in result["coverage_errors"]
    assert result["missing_execution_buckets"] == [funded.START + 300]
    assert result["missing_liquidation_buckets"] == [funded.TERMINAL + 1500]
    assert not result["scenarios"]


def test_an_unoccupied_control_has_no_measurable_rate():
    data = paths()
    data["0.5"]["frequency"] = path(empty=True)
    result = econ.evaluate(data, TAPE, KNOWN)
    pair = result["scenarios"]["0.5"]["comparisons"]["frequency"]
    assert result["decision"] == "missed"
    assert pair["difference_gp_per_hour"] is None
    assert pair["rate_minus_two_day_block_se"] is None


def test_item_recovery_stress_can_veto_positive_terminal_sales_and_reports_public_lag():
    from ml.selloff_execution import Bar, Side

    data = paths()
    data["0.5"]["learned_five"] = path(True, late_residual=5)
    tape = SimpleNamespace(bars={(33, funded.TERMINAL): Bar(low=Side(140, 50))}, exempt=set())
    receipts = {t: t + 315 for t in KNOWN}
    report = econ.evaluate(data, tape, receipts)
    gate = report["criteria"]
    assert gate["0.5_higher_liquidation_wealth_vs_engine"]
    assert gate["0.5_higher_cost_marked_wealth_vs_engine"]
    assert not gate["primary_robust_terminal_wealth_vs_engine"]
    arm = report["scenarios"]["0.5"]["arms"]["learned_five"]
    assert arm["liquidation_proxy"]["ending_liquid_cash_gp"] == arm["ending_cash_gp"] + 5 * 138
    assert len(arm["last_settlement_bar_late_or_unverified"]) == 7
    for lag in arm["last_settlement_bar_late_or_unverified"]:
        assert lag["public_receipt"] - lag["next_issue"] == 15
