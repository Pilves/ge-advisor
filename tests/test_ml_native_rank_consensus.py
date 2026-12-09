import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml.native_rank_consensus import choose  # noqa: E402


def selection(scores, *, fallback=False):
    menu = [{"rank": r} for r in range(1, len(scores) + 1)]
    return choose(menu, {"fallback": fallback, "deltas": scores})["rank"]


def test_native_wins_a_two_way_tie_and_neutral_fallback():
    assert selection([0, 1000]) == 1
    assert selection([None, None], fallback=True) == 1
    assert selection([0, 0, 0]) == 1


def test_agreement_can_select_an_alternative_or_a_compromise():
    assert selection([0, 4, 3, 2, 1]) == 2
    assert selection([0, 3, 1, 4, 2]) == 2


def test_invalid_learned_predictions_are_not_ranked():
    with pytest.raises(ValueError, match="finite"):
        selection([0, float("nan")])
