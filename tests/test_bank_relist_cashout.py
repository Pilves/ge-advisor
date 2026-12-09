import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml.bank_relist_cashout import cashout  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402


def test_common_liquidation_respects_eight_slot_analogue_and_values_unsold_units():
    end = 86400
    summary = dict(
        valuation=end,
        arm="bank_model",
        capital_gp=1000,
        slots=1,
        result=dict(stock_basis_gp=640, cash_gp=360, ending_marked_gp=1000),
    )
    trace = dict(
        arm="bank_model",
        equity=[dict(ts=end, escrow_gp=0, cash_gp=360)],
        stock={
            "1": dict(units=4, cost=400, mark_gp=400),
            "2": dict(units=2, cost=240, mark_gp=240),
        },
    )
    receipts = {t: t + 315 for t in range(end, end + 4 * 1800, 300)}
    bars = {
        (1, end + 300): Bar(low=Side(110, 5)),
        (2, end + 300): Bar(low=Side(130, 200)),
        (2, end + 2100): Bar(low=Side(130, 2)),
        (1, end + 3900): Bar(low=Side(90, 2)),
        (2, end + 5700): Bar(low=Side(130, 2)),
    }
    result = cashout(summary, trace, bars, receipts, set())
    assert result["sale_proceeds_gp"] == 561
    assert result["collectible_cash_gp"] == 921
    assert result["remaining_basis_gp"] == 100
    assert result["remaining_mark_gp"] == 89
    assert result["ending_marked_gain_gp"] == 10
    receipts[end + 300] = end + 1830
    with pytest.raises(ValueError, match="late bulk receipt"):
        cashout(summary, trace, bars, receipts, set())
