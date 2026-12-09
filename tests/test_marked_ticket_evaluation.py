import json

import pytest

pd = pytest.importorskip("pandas")

from ml.marked_ticket_evaluation import COLUMNS, evaluate  # noqa: E402
from ml.split import DAY  # noqa: E402


def ticket(ts, rank, *, size=2, gp=0, hours=1, score=0, **changes):
    return {
        "ts": ts,
        "rank": rank,
        "item_id": 100 + rank,
        "menu_n": size,
        "ok_half": True,
        "g_half": gp,
        "t_half": hours,
        "hurdle": score,
        "direct": -score,
        "frequency": 0,
        **changes,
    }


def test_same_shortlist_ties_losses_and_ratio_of_total_gp_to_total_time():
    rows = [ticket(30, r, size=9, gp=-r, hours=r, score=r) for r in range(1, 10)]
    rows += [ticket(DAY + 30, 1, size=1, gp=18, hours=2)]
    grade = evaluate(pd.DataFrame(rows[::-1]), 0, 2 * DAY)
    pooled = grade["pooled"]
    assert pooled["scheduled_clocks"] == 96
    assert pooled["observed_clocks"] == pooled["graded_clocks"] == 2
    assert pooled["coverage"] == 2 / 96
    assert pooled["arms"]["hurdle"] == {
        "picks": 2,
        "changed_vs_native": 1,
        "changed_vs_direct": 1,
        "marked_gp": 10,
        "occupied_hours": 10,
        "gp_per_occupied_hour": 1,
    }
    for arm in ("direct", "frequency"):
        assert pooled["arms"][arm] == pooled["arms"]["native"]
    assert grade["daily"]["1970-01-01"]["arms"]["hurdle"]["marked_gp"] == -8
    assert grade["daily"]["1970-01-02"]["arms"]["hurdle"]["gp_per_occupied_hour"] == 9
    json.dumps(grade, allow_nan=False)


def test_incomplete_or_unsupported_shortlists_remove_the_whole_clock():
    rows = [
        ticket(30, 2),
        ticket(1830, 1),
        ticket(1830, 2, ok_half=False),
        ticket(3630, 1),
        ticket(3630, 2, gp=float("nan")),
        ticket(5430, 1, size=1, hours=0),
        ticket(DAY + 30, 1),
    ]
    result = evaluate(pd.DataFrame(rows), 0, DAY)["pooled"]
    assert result["observed_clocks"] == 4
    assert result["ungraded_clocks"] == {
        "absent": 44,
        "incomplete_menu": 1,
        "unsupported_outcome": 3,
    }
    assert result["graded_clocks"] == 0
    assert all(v["gp_per_occupied_hour"] is None for v in result["arms"].values())


def test_labels_outside_the_action_set_do_not_choose_which_clocks_to_grade():
    rows = [ticket(30, rank, size=9) for rank in range(1, 10)]
    rows[-1].update(ok_half=False, g_half=float("nan"), hurdle=float("nan"))
    assert evaluate(pd.DataFrame(rows), 0, DAY)["pooled"]["graded_clocks"] == 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"rank": 1}, "Duplicate"),
        ({"item_id": 101}, "Duplicate"),
        ({"menu_n": 3}, "menu size"),
        ({"rank": 3}, "menu size"),
        ({"rank": 1.5}, "positive integers"),
        ({"ts": 1800}, "off the registered"),
        ({"direct": float("nan")}, "finite scores"),
        ({"frequency": float("inf")}, "finite scores"),
    ],
)
def test_malformed_predictions_are_rejected(changes, message):
    rows = [ticket(30, 1), ticket(30, 2) | changes]
    with pytest.raises(ValueError, match=message):
        evaluate(pd.DataFrame(rows), 0, DAY)


def test_empty_calendar_keeps_days_and_null_rates_and_checks_boundaries():
    empty = pd.DataFrame(columns=COLUMNS)
    pooled = evaluate(empty, DAY, 2 * DAY)["pooled"]
    assert pooled["coverage"] == 0
    assert pooled["ungraded_clocks"]["absent"] == 48
    assert pooled["arms"]["native"]["gp_per_occupied_hour"] is None
    for bounds in [(0, 0), (0, DAY + 1), (0.25, DAY)]:
        with pytest.raises(ValueError):
            evaluate(empty, *bounds)
