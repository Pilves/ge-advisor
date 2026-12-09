import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml.stack_pick_replay import TEST_START, eligible_clocks, select


def menu():
    return [
        {"ts": 900, "item_id": i, "rank": rank, "bid": 50, "ask": ask, "qty": qty, "rank_ep": ep}
        for rank, (i, ask, qty, ep) in enumerate(
            [(3, 71, 7, 20), (5, 96, 2, 16), (7, 55, 100, -1)], 1
        )
    ]


def test_score_uses_target_sale_full_size_stable_rank_and_nonnegative_native_score():
    calls = []

    def full_stack(t, i, ask, qty):
        calls.append((t, i, ask, qty))
        return {3: 0.2, 5: 0.5, 7: 1.0}[i]

    picked = select(menu(), full_stack)
    assert calls == [(900, 3, 71, 7), (900, 5, 96, 2), (900, 7, 55, 100)]
    assert [a["score"] for a in picked["alternatives"]] == [4, 8, 0]
    assert picked["item_id"] == 5 and picked["rank"] == 2 and not picked["fallback"]
    probabilities = {3: 0.4, 5: 0.5, 7: 1.0}
    assert select(menu(), lambda t, i, a, q: probabilities[i])["item_id"] == 3


def test_one_missing_candidate_restores_native_winner_even_if_different_complete_pick_wins():
    for missing in (3, 5, 7):
        result = select(
            menu(),
            lambda t, i, a, q, missing=missing: (
                None if i == missing else {3: 0.01, 5: 1, 7: 0.1}[i]
            ),
        )
        assert result["item_id"] == 3 and result["fallback"]
        assert len(result["alternatives"]) == 3
    assert select(menu(), lambda *_: None)["fallback"]


@pytest.mark.parametrize("invalid", [-0.01, 1.1, math.nan, math.inf])
def test_invalid_probability_is_a_model_error(invalid):
    with pytest.raises(ValueError, match="probability"):
        select(menu(), lambda *_: invalid)


def test_embargo_includes_exact_boundary_but_no_earlier_clock():
    assert eligible_clocks([TEST_START - 1, TEST_START, TEST_START + 1]) == [
        TEST_START,
        TEST_START + 1,
    ]
    with pytest.raises(ValueError, match="rank order"):
        select(menu()[::-1], lambda *_: 1)
