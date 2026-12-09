import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import hourly_demand as demand  # noqa: E402
from ml.day_low_reversal import Tape  # noqa: E402


def test_hourly_pattern_uses_preissue_receipts_and_shrinks_to_own_item_mean():
    start = demand.START - 10 * demand.DAY
    stamps = np.arange(start, demand.START + demand.DAY, demand.HOUR)
    buy = np.ones((len(stamps), 1))
    sell = np.ones_like(buy)
    buy[stamps % demand.DAY == 4 * demand.HOUR] = 9
    side = np.full_like(buy, 100.0)
    tape = Tape(
        np.array([99]),
        (side, sell, side, buy),
        stamps,
        stamps + 3610,
        np.full_like(stamps, 500),
        "fixture",
    )
    ids, b, m, n = demand.predictions(tape, demand.START)
    assert n == 1 and ids.tolist() == [0]
    assert 0.5 < b[0] < m[0] < 0.9
    tape.prices_and_volumes[3][stamps >= demand.START] = 999
    assert demand.predictions(tape, demand.START)[2][0] == m[0]
    tape.received_at[stamps % demand.DAY == 4 * demand.HOUR] = demand.START
    assert len(demand.predictions(tape, demand.START)[1]) == 0
