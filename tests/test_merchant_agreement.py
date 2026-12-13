"""Use the four complete forecasts for one and the same offered order."""

import copy

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from ml.merchant_agreement import LENGTHS, POLICIES, replay, report  # noqa: E402
from ml.roundtrip import selection  # noqa: E402
from ml.roundtrip.market import DAY  # noqa: E402


def test_minimum_and_average_use_whole_order_scores_without_changing_controls():
    rates = pd.DataFrame(
        [[3, 8, 2, 6], [1, 1, 1, 1], [9, 9, 10, -1]], columns=LENGTHS, index=[3, 6, 9]
    )
    out = replay.combine(rates)
    assert tuple(out) == POLICIES
    pd.testing.assert_frame_equal(rates, out[list(LENGTHS)], check_exact=True)
    assert out.minimum.to_list() == [2, 1, -1]
    np.testing.assert_array_equal(out["mean"], [4.75, 1, 6.75])
    for bad in (rates.iloc[:, :3], rates.iloc[:, ::-1], rates.replace(2, np.nan)):
        with pytest.raises(ValueError):
            replay.combine(bad)


def test_disagreement_can_change_the_stack_size_or_leave_a_slot_empty():
    actions = pd.DataFrame(
        {
            "family": [4, 4, 7],
            "qty": [2, 8, 5],
            "buy_limit": [8, 8, 5],
            "cost": [20, 80, 10],
        }
    )
    rates = pd.DataFrame([[8, 8, 8, 9], [5, 11, 30, 45], [8, 6, 1, -1]], columns=LENGTHS)
    actions = pd.concat([actions, replay.combine(rates)], axis=1)

    def choices(key):
        return [i for i, _ in selection.choices(actions, 100, 2, frozenset(), {}, key)]

    assert choices("minimum") == [0]
    assert set(choices("mean")) == {1, 2}
    assert set(choices("alld_110")) == {1, 2}


def test_every_checkpoint_must_match_its_individual_account_and_positions():
    data = dict(capital=100_000_000, slots=8, models={"reference": "trees"}, market="market")
    clock = dict(start=DAY, stop=DAY + 10800, quotes=1, actions=3, on_time_bars=36)
    results = {name: dict(gp=i, by_item={"100": i}) for i, name in enumerate(POLICIES)}
    trials = dict(
        **data,
        start=DAY,
        stop=DAY + 10800,
        panels={str(DAY): None},
        sample={"rows": 13},
        scales=["g0b"],
        sessions=[dict(**clock, results={"g0b": results})],
    )
    control = dict(
        **data,
        panels={"0": None, str(DAY): None},
        samples={"0": {"rows": 13}},
        sessions=[
            dict(start=DAY - 10800),
            dict(**clock, results={"g0b": {k: results[k] for k in LENGTHS}}),
        ],
    )
    assert report.checked(trials, control, ["g0b"]) == 4
    for level in LENGTHS:
        changed = copy.deepcopy(trials)
        changed["sessions"][0]["results"]["g0b"][level]["by_item"] = {"101": 1}
        with pytest.raises(ValueError, match=level):
            report.checked(changed, control, ["g0b"])
    for bad in (
        dict(trials, panels={"0": None}),
        dict(trials, stop=DAY + 21600),
        dict(trials, slots=4),
    ):
        with pytest.raises(ValueError):
            report.checked(bad, control, ["g0b"])
