import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ml.merchant_removal import compare, recorded, remove  # noqa: E402


def test_remove_leaves_every_other_quantity_and_score_untouched():
    rows = pd.DataFrame(
        {"item_id": [2, 1, 2, 4], "qty": [5, 1, 7, 4], "score": [3.4, 2.8, 1.1, 3.8]},
        index=[8, 9, 15, 21],
    )
    pd.testing.assert_frame_equal(remove(rows, 2), rows.iloc[[1, 3]].reset_index(drop=True))
    assert len(rows) == 4
    with pytest.raises(ValueError):
        remove(rows, 0)


def book(items):
    gp = sum(items.values())
    return dict(
        by_item=items,
        cash=100_000_000 + gp,
        realized=gp,
        gp=gp,
        marked=0,
        basis=0,
        escrow=0,
        occupied_s=100,
        bids=2,
        bought_gp=500,
    )


def test_contribution_and_replacement_are_distinct():
    before = book({"1": 14, "2": -6})
    after = book({"1": 14, "3": 9})
    change = compare(before, after, 2)
    assert change["gp"] == 8
    assert change["other_gp"] == 14
    assert change["reallocated_gp"] == 23
    assert change["replacement_effect"] == 9
    with pytest.raises(ValueError, match="Excluded item"):
        compare(before, before, 2)
    with pytest.raises(ValueError, match="reconcile"):
        compare(before, dict(after, escrow=10), 2)


def test_recorded_item_keys_reconcile_without_losing_zero_balances():
    assert recorded({"ref": book({1: 9, 2: 0})})["ref"] == book({"1": 9, "2": 0})
    with pytest.raises(ValueError, match="Duplicate item"):
        recorded({"ref": book({1: 9, "1": 0})})
