"""Causality, attribution and same-round contracts for the dated refit."""

import json

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ml.merchant import memory  # noqa: E402
from ml.merchant_refresh import POLICIES, extend, fit, replay, report  # noqa: E402
from ml.resale import model  # noqa: E402
from ml.roundtrip.market import DAY, digest  # noqa: E402


def block(count):
    return pd.DataFrame(np.zeros((count, len(model.FIELDS))), columns=model.FIELDS)


def test_training_replaces_the_table_at_each_midnight_and_rejects_late_history():
    rows = pd.DataFrame(
        {
            "ts": [DAY + 30, DAY + 30, 2 * DAY + 30],
            "available": [DAY + 7215, DAY + 7215, 2 * DAY + 7215],
            "item_id": [7, 9, 7],
        }
    )
    windows = {
        str(day): dict(
            last_issue=day - 14400,
            last_receipt=day - 10,
            as_of=day,
            memory={"7": [float(day / DAY)] * len(memory.FIELDS)},
        )
        for day in (DAY, 2 * DAY)
    }
    data = block(3)
    inputs = extend.dated_inputs(data, rows, {"windows": windows}, DAY, 3 * DAY)
    assert inputs["past_win"].to_list() == [1, 0, 2]
    np.testing.assert_array_equal(data, 0)
    np.testing.assert_array_equal(inputs.drop(columns=list(memory.FIELDS)), 0)
    windows[str(DAY)]["last_receipt"] = DAY
    with pytest.raises(ValueError, match="unpublished"):
        extend.dated_inputs(data, rows, {"windows": windows}, DAY, 3 * DAY)


def test_new_labels_remain_strictly_before_cutoff_and_preserve_the_old_set(monkeypatch):
    base = {"fit": {"cutoff": DAY, "orders": 1, "scales": [0.5, 1.0]}}
    data = block(2)
    rows = pd.DataFrame({"ts": [30, DAY + 30], "available": [7215, DAY + 7215], "item_id": [7, 7]})
    monkeypatch.setattr(fit, "train", lambda data, targets: {})
    summary = fit.assemble(data, rows, base, 2 * DAY, {"7": [1]}, {})["fit"]
    assert summary["orders"] == 2 and summary["new"] == 1
    for bad in (
        rows.assign(available=[7215, 2 * DAY]),
        rows.assign(ts=[30, 2 * DAY - 7170], available=[7215, 2 * DAY - 1]),
        rows.assign(ts=[DAY + 30, DAY + 30]),
        rows.assign(ts=[31, DAY + 30]),
    ):
        with pytest.raises(ValueError):
            fit.assemble(data, bad, base, 2 * DAY, {"7": [1]}, {})


def test_scores_change_only_the_prescribed_factors(monkeypatch):
    actions = pd.DataFrame([dict(ts=4, qty=4, cost=100, unit_profit=10, item_id=7)])
    base = {"heads": {"repriced": 10}, "memory": {"7": [1] * 7}, "features": list(model.FIELDS)}
    newer = {"heads": 20, "memory": {"7": [2] * 7}, "fit": {"cutoff": 4}}
    data = block(1)
    data[list(memory.FIELDS)] = 1.0

    def terms(head, fields, spread, costs):
        assert spread[0] == 40 and costs[0] == 100
        return head["heads"] + fields.past_arrival.to_numpy(), np.array([1.0]), np.array([0.0])

    monkeypatch.setattr(replay.model, "terms", terms)
    result = replay.scores(base, newer, actions, data)
    assert tuple(result) == POLICIES
    assert result.iloc[0].to_dict() == {"original": 11, "table": 12, "trees": 21, "both": 22}
    assert data.past_arrival.iat[0] == 1
    with pytest.raises(ValueError, match="precede"):
        replay.scores(base, newer, actions.assign(ts=3), data)
    with pytest.raises(ValueError, match="Unknown"):
        replay.estimator(base, newer, "extra")


def test_loader_demands_matching_reference_and_exact_round_count(tmp_path):
    path = tmp_path / "old.json"
    old_meta = dict(
        cutoff=DAY, orders=3, scales=[0.5, 1.0], horizon=7200, last_issue=30, last_receipt=7215
    )
    heads = {k: {"trees": [[]] * 110} for k in model.BOUNDS}
    old = dict(
        schema=model.SCHEMA,
        heads={k: heads for k in model.POLICIES},
        memory={},
        features=list(model.FIELDS),
        fit=old_meta,
    )
    path.write_text(json.dumps(old))
    result = tmp_path / "new.json"
    meta = dict(
        old_meta,
        cutoff=2 * DAY,
        orders=5,
        previous=DAY,
        new=2,
        last_issue=DAY + 30,
        last_receipt=DAY + 7215,
    )
    new = dict(
        schema=fit.SCHEMA,
        heads=heads,
        memory={"7": [1] * 7},
        features=old["features"],
        fit=meta,
        provenance={"reference": digest(path)},
    )
    result.write_text(json.dumps(new))
    assert replay.load(path, result)[1] == new
    heads["pending"]["trees"].pop()
    result.write_text(json.dumps(new))
    with pytest.raises(ValueError, match="110 rounds"):
        replay.load(path, result)
    path.write_text(json.dumps(old, indent=2))
    with pytest.raises(ValueError, match="reference"):
        replay.load(path, result)


def test_control_switches_from_older_to_newer_in_the_second_historical_period():
    meta = dict(capital=100_000_000, slots=8, panels={}, market="tape", start=0, stop=10800)
    clock = dict(start=0, stop=10800, quotes=1, actions=2, on_time_bars=36)
    wallets = {k: {"gp": 5, "cash": 10 + i} for i, k in enumerate(POLICIES)}
    data = dict(
        **meta,
        models={"reference": "first", "newer": "second"},
        scales=["g0b"],
        sessions=[dict(**clock, results={"g0b": wallets})],
    )
    ref = dict(
        **meta,
        models={"reference": "second"},
        sessions=[dict(**clock, results={"g0b": {"set_31": dict(wallets["both"])}})],
    )
    assert report.checked(data, ref, "both", ["g0b"]) == 1
    with pytest.raises(ValueError, match="reference weights"):
        report.checked(data, ref, "original", ["g0b"])
    wallets["both"]["cash"] -= 1
    with pytest.raises(ValueError, match="replay differs"):
        report.checked(data, ref, "both", ["g0b"])


def test_paper_board_reports_the_two_clocks_separately(monkeypatch):
    from ml.merchant_refresh import __main__ as command

    base = dict(heads={"repriced": 0}, memory={}, fit=dict(cutoff=10, orders=100))
    later = dict(heads=1, memory={}, fit=dict(cutoff=20, orders=200))
    monkeypatch.setattr(command, "plan", lambda *args: {})
    for variant, cutoffs in zip(POLICIES, [(10, 10), (10, 20), (20, 10), (20, 20)], strict=True):
        result = command.board(None, 30, None, base, later, variant)
        assert result["paper_only"]
        assert (result["training_cutoff"], result["table_as_of"]) == cutoffs
        assert result["training_orders"] == cutoffs[0] * 10
