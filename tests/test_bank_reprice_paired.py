import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import bank_reprice_paired as comparison  # noqa: E402
from ml.bank_relist_owner_fills import grade  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402


def test_available_requires_published_completed_receipts_and_sell_rounds_per_bar():
    ts = 9030
    records = {(1, t): Bar(high=Side(120, 3)) for t in (7800, 8100, 8400, 8700, 9000)}
    receipts = {7800: 8100, 8100: 8399, 8400: ts, 8700: 9015, 9000: 9315}
    assert set(comparison.available(1, ts, records, receipts)) == {(1, 7800), (1, 8700)}
    bars = [Side(120, 3), Side(119, 5), Side(121, 3)]
    assert comparison.sell(10, 120, 50, bars, False) == (2, 236)
    assert comparison.sell(1, 120, 100, bars, True) == (1, 120)
    assert comparison.sell(10, 120, 10, bars, False) == (0, 0)


def test_paired_reconciles_real_fills_and_keeps_equal_marks(monkeypatch):
    ts = 9030
    receipts = {t: t + 315 for t in range(0, 11700, 300)}
    tape = {(1, 8700): Bar(low=Side(105, 2)), (1, 9300): Bar(high=Side(125, 3))}
    trace = dict(
        arm="recent_flow",
        equity=[dict(ts=ts), dict(ts=ts + 3600)],
        orders=[
            dict(item_id=1, ts=ts, origin_ts=30, qty=3, bid=100, ask=110, sold=1, proceeds=108)
        ],
    )
    expected = {"original": 110, "learned_price": 123, "flow_price": 130}
    monkeypatch.setattr(comparison, "_records", lambda *args: tape)
    monkeypatch.setattr(comparison, "_receipts", lambda *args: receipts)
    monkeypatch.setattr(comparison, "choose_price", lambda mode, *args: expected[mode])
    out = comparison.paired(trace, None, None, set())
    stats = out["participation_pct"][50]
    assert out["diagnostics"] == {"exact_baseline_replays": 1}
    assert stats["original"]["gp_over_common_mark"] == 8
    assert stats["flow_price"]["attempts_with_sales"] == 0
    assert stats["learned_price"]["gp_vs_original"] == 13
    assert stats["learned_price"]["gp_vs_flow_price"] == 21
    assert stats["learned_price"]["gp_vs_flow_price_without_best_item"] == 0
    assert out["participation_pct"][100]["learned_price"]["gp_vs_original"] == 39
    del tape[1, 8700]
    out = comparison.paired(trace, None, None, set())
    assert out["diagnostics"]["unpriced_at_attempt_expiry"] == 1
    assert out["participation_pct"][50]["original"]["attempts"] == 0
    trace["orders"][0]["proceeds"] += 1
    with pytest.raises(ValueError, match="Baseline units or after-tax proceeds differ"):
        comparison.paired(trace, None, None, set())


def test_real_fill_error_bounds_weight_each_offer_once_and_preserve_unresolved_counters():
    rows = [(2, 1, 1, {10: 0, 50: 1, 100: 2}), (20, 2, 10, {10: 1, 50: 8, 100: 20})]
    stats = grade(rows)
    assert stats[50]["exact"] == 1
    assert stats[50]["within_observed_interval"] == 2
    assert stats[50]["exact_mean_absolute_fraction_error"] == 0
    assert stats[50]["all_mean_signed_fraction_error_bounds"] == pytest.approx([-0.05, 0.15])
    assert stats[10]["exact_mean_signed_fraction_error"] == -0.5
    assert grade([])[50]["exact_mean_absolute_fraction_error"] is None
