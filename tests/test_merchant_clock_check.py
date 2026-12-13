"""Small deterministic arrays for the independent chronological replay check."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ml import merchant_clock_check as audit  # noqa: E402
from ml.roundtrip.market import BAR, STEP, Grid  # noqa: E402


def test_cut_excludes_late_missing_and_incomplete_buckets_and_unlisted_items():
    bars = np.ones((6, 3), dtype=BAR)
    bars["low"] = np.arange(18).reshape((6, 3))
    grid = Grid(0, STEP, bars, np.array([325, 650, 1550, 0, 1530, 1801]))
    copy = audit.as_known(grid, 1530, 4 * STEP, [2, 0])
    assert copy.start == STEP
    assert copy.seen.tolist() == [650, 0, 0, 0]
    assert copy.bars.shape == (4, 2)
    assert copy.bars["low"][0].tolist() == [5, 3]
    assert all(not copy.bars[k][1:].any() for k in BAR.names)
    assert not np.shares_memory(copy.bars, grid.bars)
    assert not np.shares_memory(copy.seen, grid.seen)
    assert grid.bars["lv"].sum() == 18


@pytest.mark.parametrize("at,window", [(300, 600), (600, 450), (1200, 300)])
def test_bad_windows_cannot_shorten_history(at, window):
    grid = Grid(0, STEP, np.ones((3, 1), dtype=BAR), np.zeros(3, dtype=int))
    with pytest.raises(ValueError, match="history"):
        audit.as_known(grid, at, window, [0])


def test_undated_catalogue_cannot_substitute_for_history():
    source = SimpleNamespace(catalogue=lambda t: (t, []), meta={"reconstruct_before": 0})
    with pytest.raises(ValueError, match="dated"):
        audit.pretrade(source, 300)


def test_matching_means_equal_prices_and_no_change_in_any_ranking():
    table = pd.DataFrame(dict(bid=[1, 2, 3], score=[1.0, 2.0, 2.0]))
    assert audit.paired(table, table, ["score"]) == 0
    assert audit.paired(table, table.assign(score=table.score + 1e-14), ["score"]) > 0
    with pytest.raises(AssertionError):
        audit.paired(table, table.assign(bid=[1, 2, 4]), ["score"])
    # The numerical tolerance alone would not reject the broken tie.
    with pytest.raises(AssertionError):
        audit.paired(table, table.assign(score=[1.0, 2.0, 2.0 + 1e-14]), ["score"])
    with pytest.raises(AssertionError):
        audit.paired(table, table.assign(score=[1.1, 2.0, 2.0]), ["score"])
    assert audit.paired(table.iloc[:0], pd.DataFrame(), ["score"]) == 0
