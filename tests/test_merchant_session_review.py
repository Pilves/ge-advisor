"""Reconcile repeated offers, repriced purchases and stock remaining at the close."""

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import merchant_session_review as review  # noqa: E402


def offer(**changes):
    row = dict(
        item_id=42,
        bought=4,
        sold=1,
        qty=6,
        spent=39,
        proceeds=12,
        held_cost=30,
        mark=7,
        marked=21,
        realized=3,
        gp=-6,
    )
    return {**row, **changes}


def totals(**changes):
    account = dict(bids=1, filled_bids=1, bought_gp=39, basis=30, marked=21, realized=3, gp=-6)
    return {**account, **changes}


def test_sale_gain_and_inventory_loss_are_reported_separately():
    review.check_orders([offer()], totals())
    with pytest.raises(ValueError, match="basis"):
        review.check_orders([offer()], totals(basis=21))
    with pytest.raises(ValueError, match="inventory mark"):
        review.check_orders([offer(realized=-6)], totals())


def test_mark_is_capped_even_if_the_indicative_exit_is_high():
    review.check_orders(
        [offer(mark=100, marked=30, gp=3)],
        totals(marked=30, gp=3),
    )
    with pytest.raises(ValueError, match="inventory mark"):
        review.check_orders([offer(mark=100, marked=300, gp=273)], totals(marked=300, gp=273))


def test_unfilled_and_empty_accounts_still_match_bid_counts():
    no_fill = offer(bought=0, sold=0, spent=0, proceeds=0, held_cost=0, marked=0, realized=0, gp=0)
    zeros = dict.fromkeys(totals(), 0)
    review.check_orders([], zeros)
    review.check_orders([no_fill], {**zeros, "bids": 1})
    with pytest.raises(ValueError, match="bids"):
        review.check_orders([no_fill], zeros)


def test_repeated_items_and_a_missing_counterpart_retain_negative_differences():
    a = [offer(), offer(), offer(item_id=23)]
    b = [offer(), offer(item_id=5)]
    changes = review.item_changes(a, b)
    assert changes[42] == {"gp": -6, "realized": 3, "held_cost": 30, "marked": 21}
    assert changes[23] == changes[42]
    assert changes[5]["gp"] == 6 and changes[5]["held_cost"] == -30
    assert sum(x["gp"] for x in changes.values()) == -6


def test_digest_check_precedes_access_to_the_market(tmp_path):
    source = tmp_path / "report.json"
    source.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        review.review(tmp_path, source, "0" * 64)
