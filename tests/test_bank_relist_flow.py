import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml.bank_relist_flow import predict_increment  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402


def test_flow_values_only_recent_price_qualified_whole_units_with_asof_coverage():
    ts = 300 * 30 + 30
    grid = list(range(300 * 6, 300 * 30, 300))
    receipts = {start: start + 315 for start in grid}
    records = {
        (1, grid[-7]): Bar(high=Side(120, 1000), low=Side(105, 50)),  # outside last 30m
        (1, grid[-3]): Bar(high=Side(119, 100)),  # below ask
        (1, grid[-2]): Bar(high=Side(120, 3)),
        (1, grid[-1]): Bar(high=Side(130, 7), low=Side(105, 1)),
        (1, ts + 300): Bar(high=Side(150, 1000)),  # future
    }
    # Four units qualify; net ask 118, conservative mark capped at the 100 GP cost.
    assert predict_increment(ts, 1, 100, 120, 5, records, receipts) == pytest.approx(72)
    assert predict_increment(ts, 1, 100, 120, 2, records, receipts) == pytest.approx(36)
    assert predict_increment(ts, 1, 100, 140, 5, records, receipts) == 0
    receipts[grid[-1]] = ts
    assert predict_increment(ts, 1, 100, 120, 5, records, receipts) is None
