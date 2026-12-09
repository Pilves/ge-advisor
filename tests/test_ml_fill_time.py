"""Synthetic first-fill diagnostics on both sides of a price path."""

import pytest

from ml.fill_time import STEP, crossing_curve, cumulative, paired_brier_bounds


@pytest.mark.parametrize(("side", "trend"), [("buy", 1), ("sell", -1)])
def test_crossings_use_correct_side_and_only_fully_elapsed_anchors(side, trend):
    prices = {i * STEP: 100 + (i - 23) * trend for i in range(24)}
    placement = 24 * STEP
    # Each anchor lies one step behind the next price, so no quote is touched.
    # Only anchor starts 0 through 11 have 12 complete future buckets.
    h1, h2, h3 = crossing_curve(prices, placement, 100, side)
    assert (h1, h2, h3) == pytest.approx(
        [1 - (1 - 0.5 / (12 * width + 1)) ** width for width in (1, 2, 9)]
    )
    assert crossing_curve(prices, placement - 1, 100, side) is None
    other = "buy" if side == "sell" else "sell"
    # All anchors cross immediately in the opposite direction. Later hazards are unknown.
    assert crossing_curve(prices, placement, 100, other) is None


def test_sparse_quotes_and_stale_marks_abstain():
    # Every path has two funded bars followed by missing observations. A later price
    # cannot establish exposure through that gap.
    prices = {step * STEP: 100 + step for step in range(98) if step % 4 < 2}
    assert crossing_curve(prices, 98 * STEP, 100, "buy") is None
    dense = {i * STEP: 100 + i for i in range(30)}
    assert crossing_curve(dense, 34 * STEP, 100, "buy") is None
    assert crossing_curve(dense, 29 * STEP, 100, "buy") is None


def test_cumulative_first_fill_survives_each_preceding_interval():
    assert cumulative((0.2, 0.5, 0.25)) == pytest.approx((0.2, 0.6, 0.7))
    adjusted = cumulative((0.2, 0.5, 0.25), -1)
    assert 0 < adjusted[0] < adjusted[1] < adjusted[2] < 0.7


def test_uncertain_label_uses_same_outcome_for_both_predictions():
    pairs = [(0.2, 0.5, 1), (0.1, 0.4, None), (0.2, 0.2, None)]
    bounds = paired_brier_bounds(pairs)
    known = 0.8**2 - 0.5**2
    assert bounds["n"] == 3
    assert bounds["lower"] == pytest.approx((known + 0.1**2 - 0.4**2) / 3)
    assert bounds["upper"] == pytest.approx((known + 0.9**2 - 0.6**2) / 3)
