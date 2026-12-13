"""Exhaustive checks for the fixed-cardinality funding decision."""

import itertools
import random
from fractions import Fraction

import pytest

from ml.checkin_allocation.packing import Option, select
from ml.checkin_allocation.proof import independent


def exhaustive(rows, cash, free):
    results = []
    for k in range(min(len(rows), free) + 1):
        for indices in itertools.combinations(range(len(rows)), k):
            board = [rows[i] for i in indices]
            spent = sum(o.cost for o in board)
            if spent <= cash and len({o.family for o in board}) == k:
                results.append((-sum(Fraction(o.score) for o in board), spent, indices))
    return min(results)[2]


def test_smaller_initial_choice_can_fund_another_high_score():
    rows = (Option(1, 7, 9.0), Option(2, 5, 8.0), Option(1, 5, 7.5), Option(3, 3, 2.5))
    assert select(rows, 10, 2) == (1, 2)
    assert select(rows, 12, 2) == (0, 1)
    assert select(rows, 10, 1) == (0,)
    assert select(rows, 0, 1) == select(rows, 1, 0) == ()


def test_ties_prefer_lower_cost_then_the_first_order_and_no_rounded_totals():
    rows = (Option(3, 8, 10.0), Option(2, 4, 5.0), Option(1, 3, 5.0), Option(4, 3, 5.0))
    assert select(rows, 8, 2) == (2, 3)
    assert select(rows, 11, 2) == (0, 2)
    items = (Option(1, 2, 2**65), Option(1, 1, 2**65 - 1), Option(2, 1, 1))
    assert select(items, 2, 2) == (0,)
    assert select((*items, Option(3, 1, 1.5)), 2, 2) == (1, 3)


@pytest.mark.parametrize("seed", [31, 78, 201, 740])
def test_mixed_menu_agrees_with_enumeration(seed):
    rng = random.Random(seed)
    for _ in range(250):
        rows = [
            Option(
                rng.randint(-2, 5),
                rng.randint(1, 18),
                rng.choice([1, 2, 2.5, 5, 5, 6, 8, rng.uniform(0.01, 10)]),
            )
            for _ in range(rng.randrange(12))
        ]
        cash = rng.randrange(1, 51)
        free = rng.randrange(1, 9)
        correct = exhaustive(rows, cash, free)
        assert select(rows, cash, free) == independent(rows, cash, free) == correct


def test_malformed_budgets_and_nonfinite_or_nonpositive_candidates():
    for cash, free in [(-1, 2), (0.5, 1), (12, -1), (12, 9), (12, True)]:
        with pytest.raises(ValueError):
            select([], cash, free)
    for cost, score in [(1, float("nan")), (2, float("inf")), (0, 3), (3, 0), (3, -1)]:
        with pytest.raises(ValueError):
            select([Option(1, cost, score)], 10, 2)
