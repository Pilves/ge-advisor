"""Accounting and ranking contrasts for orders previously fixed in a paper receipt."""

from types import SimpleNamespace

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import merchant_offer_review as review  # noqa: E402


def test_interaction_is_split_between_the_two_orders_of_adding_features():
    # The independent changes are +4 and -8. The joint fit gains 6 more.
    data = review.score_change(10, 14, 2, 12)
    assert data["chart_effect"] == 7
    assert data["history_effect"] == -5
    assert data["combined"] - data["personal"] == 2
    with pytest.raises(ValueError, match="Nonfinite"):
        review.score_change(5, 6, float("inf"), 10)


def test_partial_sale_with_a_markdown_reconciles_paid_units():
    terms = dict(item_id=2, bid=8, ask=12, qty=100)
    position = SimpleNamespace(
        **terms, bought=80, sold=50, raises=0, proceeds=600, spent=640, held_cost=240
    )
    row = review.line(terms, position, 150)
    assert row["realized"] == 200 and row["marked"] == 190
    assert row["gp"] == row["realized"] - (row["held_cost"] - row["marked"])
    with pytest.raises(ValueError, match="inventory"):
        review.line(terms, position, 201)
    with pytest.raises(ValueError, match="differs"):
        review.line({**terms, "bid": 9}, position, 150)


def test_no_purchase_cannot_generate_an_inventory_mark():
    terms = dict(item_id=3, bid=2, ask=3, qty=70)
    empty = SimpleNamespace(**terms, bought=0, sold=0, raises=0, proceeds=0, spent=0, held_cost=0)
    assert review.line(terms, empty, 0)["gp"] == 0
    with pytest.raises(ValueError, match="inventory"):
        review.line(terms, empty, 1)


def test_issued_bytes_are_checked_before_market_access(tmp_path):
    receipt = tmp_path / "receipt.json"
    receipt.write_text("{}\n")
    with pytest.raises(ValueError, match="digest"):
        review.review(None, None, receipt, None, "0" * 64)
