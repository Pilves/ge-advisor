"""One-GP changes must respect the original cash, tax and information constraints."""

from random import Random
from statistics import mean, stdev
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

from ge_advisor.engine.tax import net_proceeds
from ml.checkin_ticks import independent as other
from ml.checkin_ticks import price
from ml.roundtrip.market import DAY

ITEM = 6332


def test_increase_stays_funded_and_preserves_a_positive_margin():
    assert price.bid_options(ITEM, 25, 30, 200, False) == {0: 200, -1: 200, 1: 192}
    assert price.bid_options(ITEM, 1, 2, 100, False) == {0: 100}
    assert price.bid_options(ITEM, 50, 100, 1, True) == {0: 1}
    with pytest.raises(ValueError):
        price.bid_options(ITEM, 49, 50, 50, False)
    with pytest.raises(ValueError):
        price.bid_options(ITEM, 10, 20, 0, False)


@pytest.mark.parametrize("restricted", [True, False])
def test_bid_grid_with_rounding_and_active_minimum(restricted):
    for bid in (50, 51, 100, 150, 99_999, 250_000_000):
        for qty in (1, 2, 501, 10_000):
            for delta in (1, 5, 10_000_000):
                ask = bid + delta
                if net_proceeds(ask) <= bid:
                    continue
                choices = price.bid_options(ITEM, bid, ask, qty, restricted)
                assert choices[0] == qty
                for d, n in choices.items():
                    p = bid + d
                    assert (50 if restricted else 1) <= p < net_proceeds(ask)
                    assert 0 < n <= qty and n * p <= bid * qty
                    assert n == qty or (n + 1) * p > bid * qty


def test_sale_respects_tax_boundary_and_never_raises_for_the_same_credit():
    assert price.ask_options(ITEM, 48, 49) == ()
    assert price.ask_options(ITEM, 47, 49) == (-1,)
    assert price.ask_options(ITEM, 47, 50) == (-1, 1)
    assert price.ask_options(ITEM, 49, 50) == ()
    assert price.ask_options(ITEM, 50, 45) == ()


def test_both_paired_and_mean_selectors_and_ties():
    def simulate(n):
        low, high = {0: (0, 0), 1: (3, 3), -1: (10, -2)}[n]
        return [[low] * 14, [high] * 14]

    assert price.select("paired", (-1, 1), True, simulate) == 1
    assert price.select("average", (-1, 1), True, simulate) == -1
    assert price.select("paired", (1,), True, lambda _: simulate(0)) == 0
    assert price.select("inside", (-1,), True, None) == 0
    assert price.select("inside", (-1,), False, None) == -1
    assert price.select("off", (1,), True, None) == 0
    with pytest.raises(ValueError):
        price.select("unsupported", (1,), True, simulate)


def test_paired_uses_standard_error_at_each_queue_before_taking_minimum():
    rng = Random(9678)
    for _ in range(75):
        v = [[rng.randint(-(10**9), 10**9) for _ in range(14)] for _ in range(2)]
        target = min(mean(q) - stdev(q) / 14**0.5 for q in v)
        assert price.value(v, True) == pytest.approx(target)
        assert other.statistic(v, False) == pytest.approx(target)
        assert price.value(v, False) == other.statistic(v, True)
    with pytest.raises(ValueError):
        price.value([[0] * 14], True)
    with pytest.raises(ValueError):
        price.value([[0] * 13] * 2, False)


def test_bought_remainder_marked_only_down_and_charged_an_extra_interval():
    assert price.historical_bid(0, 20, 10, 5, 10, 2, 200) == -200
    assert price.historical_bid(90, 20, 10, 5, 10, 2, 200) == 50 * 224 - 2 * 200
    assert price.historical_bid(90, 8, 10, 5, 10, 2, 200) == (40 - 6) * 224 - 3 * 200
    assert price.historical_bid(90, 8, 10, 5, 10, 12, 200) == 40 * 224 - 3 * 200
    assert price.historical_sale(0, 10, 5, 200) == -200
    assert price.historical_sale(8, 10, 5, 200) == 40 * 224 - 200
    assert price.historical_sale(10, 10, 5, 200) == 50 * 224


def test_decision_has_no_future_volumes_and_skips_missing_quotes():
    recorded = []
    now = 20 * DAY

    def position(t, i, limit, offset, v):
        recorded.append((t, t + DAY))
        return 10, 9, 10 + offset, 18, 8

    def listing(t, i, offset, v):
        recorded.append((t, t + price.GAP))
        return 8

    fake = SimpleNamespace(quotes=lambda t, i: (10, 20), historical=position, listing=listing)
    assert price.Evidence.bid(fake, now, "paired", ITEM, 100, 10, 20, 30, False, 200) == (9, 30)
    assert price.Evidence.ask(fake, now, "paired", ITEM, 10, 20, 30, 200) == 21
    assert len(recorded) == 2 * 14 * 3 * 2
    assert min(t for t, _ in recorded) == now - 14 * DAY
    assert max(t for _, t in recorded) == now
    with pytest.raises(ValueError):
        price.Evidence.ask(fake, now, "paired", ITEM, 10, 21, 30, 200)
    fake.quotes = lambda t, i: (0, 0)
    assert price.Evidence.ask(fake, now, "paired", ITEM, 10, 20, 30, 200) == 20
    assert price.Evidence.ask(fake, now, "paired", ITEM, 10, 0, 30, 200) == 0
