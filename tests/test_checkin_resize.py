"""Nonincreasing demand, opportunity cost and hindsight quantity checks."""

from fractions import Fraction
from random import Random

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("scipy.optimize")

import numpy as np
from scipy.optimize import isotonic_regression

from ml.checkin_headroom.curves import GAP, Curve, Lot
from ml.checkin_resize import audit
from ml.checkin_resize import selection as s


def test_historical_quartiles_never_add_to_funded_size():
    q = s.quantities(101, 65, [range(3, 17), [10000] * 14])
    assert q == [6, 9, 12, 13, 26, 38, 51, 64, 65, 76, 89, 101]
    assert s.quantities(1, 2, [[0] * 14]) == [1]
    with pytest.raises(ValueError):
        s.quantities(1, 2, [[0] * 13])


def test_nonincreasing_rates_are_the_least_squares_fit():
    rng = Random(72)
    for n in range(1, 16):
        v = [rng.random() for _ in range(n)]
        np.testing.assert_allclose(s.decreasing(v), isotonic_regression(v, increasing=False).x)
    assert s.decreasing([]) == []
    for x in (4, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            s.decreasing([x])


def test_quantity_tradeoff_rejects_reductions_when_the_reward_is_too_small():
    sizes = [10, 20]
    take = [[140, 140], [280, 280]]
    sold = [[140, 140], [140, 140]]
    output = [[1, 1], [0.5, 0.5]]
    freq = [[1, 1], [1, 1]]
    data = s.Samples(sizes, take, sold, output, freq, 2)
    assert data.choose("probability", 224 * 39) == 20
    assert data.choose("probability", 224 * 40) == 20
    assert data.choose("probability", 224 * 41) == 10
    assert data.choose("double", 224 * 39) == 10
    assert data.choose("sold", 224) == 10
    assert data.choose("frequency", 224 * 100000) == 20


def test_queue_prediction_averages_differ_from_limited_assumption():
    data = s.Samples(
        [1, 10],
        [[14, 14], [140, 14]],
        [[14, 14], [140, 14]],
        [[1, 1], [1, 0.5]],
        [[1, 1], [1, 0.5]],
        4,
    )
    assert data.choose("probability", 224) == 10
    assert data.choose("slow", 224) == 1
    with pytest.raises(ValueError):
        data.choose("auto", 224)
    with pytest.raises(ValueError):
        data.choose("probability", 0)


@pytest.mark.parametrize("seed", range(8))
def test_best_hindsight_quantity_matches_all_positive_integer_orders(seed):
    rng = Random(seed)

    class Price:
        def mark(self, t, i):
            return 7

    for _ in range(24):
        lots = tuple(Lot(k * GAP, rng.randint(1, 6), rng.randint(-5, 8)) for k in range(2, 7))
        qty = sum(s.qty for s in lots) + rng.randint(0, 4)
        full = rng.randint(1, qty + 10)
        profile = Curve(0, 12, 12, 10, qty, lots)
        stop = GAP * rng.randint(1, 7)
        true = max(
            (Fraction(*profile.value(n, stop, Price().mark)), n) for n in range(1, full + 1)
        )[1]
        assert s.hindsight(profile, full, stop, Price().mark) == true
        assert audit.ultimate(profile, full, stop, Price()) == true
        assert audit.used(profile, true, stop) == profile.value(true, stop, Price().mark)[1]
