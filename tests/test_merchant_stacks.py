"""The quantity experiment varies only the training orders in a dated sample."""

import json

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ml.merchant_stacks import LIMIT, POLICIES, fit, prepare, replay, report  # noqa: E402
from ml.resale import model  # noqa: E402
from ml.roundtrip import features  # noqa: E402
from ml.roundtrip.market import DAY, digest  # noqa: E402


def test_menu_uses_distinct_choices_with_caps_and_breaks_ties_down(monkeypatch):
    frame = pd.DataFrame({"bid": [10, 250_000, LIMIT // 2, LIMIT // 2 + 1]})
    monkeypatch.setattr(features, "capacity", lambda _: np.array([64, 500, 300, 10]))
    index = prepare.ladder(frame, [10, 50, 200, 3])
    assert index.source.tolist() == [0, 0, 0, 1, 1, 1, 1, 2]
    assert index.qty.tolist() == [4, 16, 64, 6, 25, 50, 100, 2]
    assert index.level.tolist() == [0, 1, 2, 0, 1, 2, 3, 0]
    assert index.loc[index.nearest, "qty"].tolist() == [4, 50, 2]
    assert index.loc[index.exact, "qty"].tolist() == [50]
    with pytest.raises(ValueError):
        prepare.ladder(frame, [4, 20, 2])


def examples():
    return pd.DataFrame(
        [
            dict(
                ts=30, item_id=10, bid=10, ask=15, qty=4, unit_profit=5, available=7215, gain=0.25
            ),
            dict(ts=30, item_id=11, bid=20, ask=26, qty=3, unit_profit=6, available=7215, gain=0.0),
        ]
    )


def test_check_support_and_reconcile_inputs_labels_and_nearest_tags():
    truth = examples()
    original = pd.DataFrame(np.zeros((2, len(model.FIELDS))), columns=model.FIELDS)
    index = pd.DataFrame(
        dict(
            source=[0, 0, 1],
            level=[0, 1, 0],
            exact=[False, True, False],
            nearest=[False, True, True],
        )
    )
    x = original.iloc[index.source].reset_index(drop=True)
    y = truth.iloc[index.source].reset_index(drop=True).assign(qty=[2, 4, 5])
    part = pd.concat([index, x, y.add_prefix("outcome_")], axis=1)
    pd.testing.assert_frame_equal(fit.validate_grid(part, original, truth, 0, 2), y)
    for bad in (
        part.assign(nearest=[True, False, True]),
        part.assign(exact=[True, False, False]),
        part.assign(outcome_qty=[4, 4, 5]),
        part.iloc[:2],
    ):
        with pytest.raises(ValueError):
            fit.validate_grid(bad, original, truth, 0, 2)
    for column in (model.FIELDS[0], "outcome_gain", "outcome_available", "outcome_bid"):
        changed = part.copy()
        changed.loc[1, column] += 1
        with pytest.raises(AssertionError):
            fit.validate_grid(changed, original, truth, 0, 2)


def test_repeated_prices_can_share_a_market_path_but_cannot_duplicate_an_order():
    rows = pd.concat([examples(), examples().assign(qty=[9, 5])], ignore_index=True)
    stats = fit.verify_sample(rows, DAY, 4)
    assert (stats["rows"], stats["items"], stats["menus"]) == (4, 2, 1)
    for bad in (
        rows.assign(available=DAY),
        rows.assign(ts=31),
        rows.assign(ts=DAY - 7200 + 30, available=DAY - 15),
        rows.assign(qty=2),
        rows.assign(qty=LIMIT),
        rows.assign(qty=[1, 4, 5, 6]),
    ):
        with pytest.raises(ValueError):
            fit.verify_sample(bad, DAY, 4)


def test_missing_or_changed_training_sample_is_rejected(tmp_path):
    ref = tmp_path / "baseline.json"
    meta = dict(
        cutoff=DAY,
        scales=[0.5, 1.0],
        horizon=7200,
        first_issue=30,
        last_issue=30,
        last_receipt=7215,
        orders=5,
        items=5,
        menus=1,
    )
    heads = {k: {"trees": [[]] * 110} for k in model.BOUNDS}
    obj = dict(
        schema=model.SCHEMA,
        heads={k: heads for k in model.POLICIES},
        features=list(model.FIELDS),
        fit=meta,
        sources={"panels": {"date": "menu"}},
        memory={},
    )
    ref.write_text(json.dumps(obj))
    counts = dict(original=5, exact=2, capped=3, nearest=4, available=4, all_sizes=12)
    for p in POLICIES[1:]:
        target = tmp_path / (p + ".json")
        fitted = dict(
            policy=p,
            schema=fit.SCHEMA,
            heads=heads,
            counts=counts,
            features=list(model.FIELDS),
            sample=dict(
                rows=counts[p],
                menus=1,
                items=2,
                dates=1,
                first=30,
                last_issue=30,
                last_receipt=7215,
            ),
            training=dict(cutoff=DAY, reference=digest(ref), orders=5),
            grid={"date": "sample"},
        )
        target.write_text(json.dumps(fitted))
    base, models, _, samples = replay.load(ref, tmp_path)
    assert models["original"]["heads"] == base["heads"]["repriced"]
    assert samples["all_sizes"]["rows"] == 12
    for bad in (
        dict(fitted, grid={"date": "replaced"}),
        dict(fitted, sample=dict(fitted["sample"], last_receipt=DAY)),
        dict(fitted, policy="nearest"),
        dict(fitted, features=list(model.FIELDS)[1:]),
        dict(fitted, heads=dict(heads, occupied={"trees": [[]] * 109})),
    ):
        target.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            replay.load(ref, tmp_path)


def test_reference_must_match_only_the_registered_subset_of_full_starts():
    common = dict(capital=100_000_000, slots=8, models={"reference": "model"}, market="tape")
    clock = dict(start=DAY, stop=DAY + 10800, quotes=1, actions=2, on_time_bars=36)
    trial = dict(
        **common,
        start=DAY,
        stop=DAY + 10800,
        scales=["g0b"],
        panels={str(DAY): None},
        sessions=[dict(**clock, results={"g0b": {p: {"gp": 8} for p in POLICIES}})],
    )
    before = dict(start=DAY - 10800)
    match = dict(**clock, results={"g0b": {"set_31": {"gp": 8}}})
    control = dict(**common, panels={"0": None, str(DAY): None}, sessions=[before, match])
    assert report.checked(trial, control, ["g0b"]) == 1
    for bad in (
        dict(control, panels={"0": None}),
        dict(control, sessions=[before]),
        dict(control, sessions=[match, match]),
        dict(control, sessions=[dict(match, quotes=3)]),
        dict(control, sessions=[dict(match, results={"g0b": {"set_31": {"gp": 9}}})]),
    ):
        with pytest.raises(ValueError):
            report.checked(trial, bad, ["g0b"])
