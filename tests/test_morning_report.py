"""Concentration and calendar checks for the offline morning-price table."""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from ml.morning_exit import report  # noqa: E402


def test_paired_contributions_can_change_sign_after_one_item():
    first = dict(daily_gp=[5, -2, 9, 10], by_item={"1": 25, "5": -3}, available_hours=320)
    original = dict(daily_gp=[0, 5, 8, 2], by_item={"1": 8, "5": 7}, available_hours=320)
    diff = report.compare(first, original, intervals=True)
    assert diff["wins"] == 3 and diff["ties"] == 0 and diff["gp"] == 7
    assert diff["without_best_item"] == -10
    assert diff["without_best_night"] == -1
    assert diff["night_low"] <= 7 / 4 <= diff["night_high"]
    with pytest.raises(ValueError, match="Unmatched"):
        report.compare(first, dict(original, by_item={"2": 8, "5": 7}), intervals=False)


def test_one_night_has_no_estimated_uncertainty():
    total = dict(daily_gp=[20], by_item={"1": 20}, available_hours=80)
    assert "night_high" not in report.compare(total, total, intervals=False)
    with pytest.raises(ValueError, match="several"):
        report.compare(total, total, intervals=True)


def test_price_comparison_rejects_replaced_purchases():
    row = dict(
        at=20,
        capital=100,
        board="joint",
        bought=3,
        cost=30,
        bought_cost=30,
        orders=1,
        fills=1,
        sales=1,
        held=0,
        sold=3,
        changed=0,
        cash=106,
        basis=0,
        marked=0,
        realized=6,
        gp=6,
        by_item={"1": 6},
    )
    report.validate(row, row)
    for change in (dict(bought=2, sold=2), dict(cash=105), dict(by_item={"3": 6})):
        with pytest.raises(ValueError, match="evening orders"):
            report.validate(dict(row, **change), row)
