import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from ml import stack_completion_study as study  # noqa: E402


def case(label, fitted, pace, frequency):
    return dict(
        label=label,
        completed=label,
        cleared=label,
        reason="test",
        model=fitted,
        pace=pace,
        frequency=frequency,
    )


def test_unknown_owner_outcomes_can_reverse_an_apparent_win():
    rows = [case(1, 0.8, 0.7, 0.6), case(None, 0.95, 0.1, 0.2)]
    summary = study.summarize(rows)
    assert summary["resolved"] == 1 and summary["unknown"] == 1
    assert summary["probabilities"]["model"]["brier"] < summary["probabilities"]["pace"]["brier"]
    assert summary["paired_brier_difference"]["pace"]["upper"] > 0
    assert not study.probability_screen(summary)


def test_both_controls_must_be_beaten_and_empty_support_cannot_pass():
    assert not study.probability_screen(study.summarize([]))
    assert not study.probability_screen(study.summarize([case(1, 0.8, 0.6, 0.8)]))
    assert study.probability_screen(
        study.summarize([case(1, 0.9, 0.6, 0.7), case(0, 0.1, 0.3, 0.4)])
    )


def test_frozen_fit_refuses_earlier_native_clocks():
    fitted = study.CompletionFit(None, {}, 0.5, {})
    with pytest.raises(ValueError, match="embargo"):
        fitted.full_probability(None, study.TEST_START - 1, 1, 100, 10)
