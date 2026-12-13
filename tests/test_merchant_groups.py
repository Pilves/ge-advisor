"""Columns, complete refits and paired attribution across the five groups."""

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ml.merchant import memory, signals  # noqa: E402
from ml.merchant_groups import groups  # noqa: E402
from ml.resale import model as resale  # noqa: E402
from ml.roundtrip import features  # noqa: E402


def test_each_group_adds_distinct_inputs_in_the_original_order():
    assert groups.fields(0) == features.FIELDS
    assert groups.fields(groups.ALL) == resale.FIELDS
    columns = [k for values in groups.GROUPS.values() for k in values]
    assert len(set(columns)) == len(columns) == 52
    assert set(columns) == set(signals.FIELDS + memory.FIELDS)
    assert [len(g) for g in groups.GROUPS.values()] == [9, 14, 16, 6, 7]
    assert len({groups.fields(m) for m in groups.MASKS}) == 32
    for m in groups.MASKS:
        fields = groups.fields(m)
        assert tuple(k for k in resale.FIELDS if k in fields) == fields
        assert {"item_id", "qty", "ts", "available", "gain", "damage"}.isdisjoint(fields)
        assert len(groups.included(m)) == m.bit_count()
    for bad in (-1, groups.COUNT, 2.1):
        with pytest.raises(ValueError):
            groups.included(bad)


def test_two_way_interaction_is_divided_between_the_participants():
    table = np.array(
        [100 + 4 * bool(m & 1) - 12 * bool(m & 4) + 60 * ((m & 6) == 6) for m in groups.MASKS]
    )
    results = groups.contributions(table)
    assert list(results.values()) == pytest.approx([4, 30, 18, 0, 0])
    joint = np.column_stack([table, -table, np.full(len(table), 15)])
    results = groups.contributions(joint)
    assert results["calendar"] == pytest.approx([18, -18, 0])
    assert results["direction"] == pytest.approx([4, -4, 0])
    assert results["exit_support"] == pytest.approx([30, -30, 0])
    assert sum(results.values()) == pytest.approx(joint[-1] - joint[0])


def test_pairwise_combinations_are_required_and_checked():
    for table in (np.zeros(31), np.zeros((2, 32)), np.full((32, 3), np.nan)):
        with pytest.raises(ValueError):
            groups.contributions(table)


def test_selection_rejects_a_one_day_windfall_and_prefers_fewer_inputs_on_ties():
    daily = np.zeros((32, 6), dtype=int)
    daily[0, -1] = 9000
    daily[3, :] = daily[4, :] = daily[8, :] = 20
    assert groups.choose(daily) == 4
    daily[8, -1] = 21
    assert groups.choose(daily) == 8
    daily[31, :] = 100
    assert groups.choose(daily) == 31
    with pytest.raises(ValueError):
        groups.choose(np.zeros((32, 10), dtype=int))
    with pytest.raises(ValueError):
        groups.choose(daily.astype(float))


def test_pooled_choice_averages_expected_money_and_time_before_division(monkeypatch):
    from ml.merchant_groups import model

    def predicted(candidate, *_):
        # The second set takes three times as long after the inventory charge.
        a = (10, 0.5, 0) if candidate < 16 else (15, 1.375, 0.5)
        return tuple(np.array([value]) for value in a)

    monkeypatch.setattr(model, "terms", predicted)
    fits = {m: m for m in groups.MASKS}
    table = model.scores(fits, [0], [1], [1])
    assert table["set_00"].iat[0] == 20
    assert table["set_31"].iat[0] == 10
    assert table["pool"].iat[0] == 12.5
    del fits[14]
    # Subsets are never allowed to masquerade as the full pool.
    assert "pool" not in model.scores(fits, [0], [1], [1])


def test_historical_choice_and_attribution_are_computed_from_day_totals():
    from ml.merchant_groups.report import breakdown

    table = {
        groups.key(k): {
            "daily_gp": [10 * (k & 1), -5 * (k & 1), 8 * (k & 2)],
            "gp": 5 * (k & 1) + 8 * (k & 2),
        }
        for k in groups.MASKS
    }
    effect = breakdown(table)
    assert effect["direction"]["daily"] == pytest.approx([10, -5, 0])
    assert effect["exit_support"]["contribution_gp"] == pytest.approx(16)
    assert effect["calendar"]["ties"] == 16
    assert effect["direction"]["improves"] == 16
    table["set_18"]["gp"] += 1
    with pytest.raises(ValueError, match="differ"):
        breakdown(table)


def test_matrix_requires_fully_observed_market_evidence_in_training_order():
    from ml.merchant.registry import load
    from ml.merchant_groups import model

    base, _ = load("repriced")
    cutoff = base["fit"]["cutoff"]
    orders = pd.DataFrame(dict(ts=[cutoff], item_id=[42]))
    design = pd.DataFrame(
        [[0.0] * len(signals.FIELDS + features.FIELDS)],
        columns=list(features.FIELDS + signals.FIELDS),
    )
    data = model.matrix(base, orders, design)
    assert tuple(data) == resale.FIELDS
    with pytest.raises(ValueError):
        model.matrix(base, orders.assign(ts=cutoff - 1), design)
    with pytest.raises(ValueError):
        model.matrix(base, orders, design.iloc[:, ::-1])
    with pytest.raises(ValueError):
        model.matrix(base, orders, design * np.nan)


def test_remapped_splits_preserve_values_without_touching_original_weights():
    from ml.merchant.registry import load
    from ml.merchant_groups import model

    base, _ = load("repriced")
    original = base["heads"]["repriced"]
    # Retain only the stack group. The final split index moves in the larger matrix.
    kept = list(groups.fields(8))
    tree = [[len(kept) - 1, 0.5, 1, 2], [-2], [-1]]
    partial = {
        "mask": 8,
        "features": kept,
        "training": base["fit"],
        "heads": {h: {"base": 0, "trees": [tree]} for h in resale.BOUNDS},
    }
    converted = model.as_estimator(base, partial)
    assert converted["variant"] == "repriced"
    assert base["heads"]["repriced"] is original
    assert tree[0][0] == len(kept) - 1
    data = pd.DataFrame(0.0, index=range(3), columns=resale.FIELDS)
    data[kept[-1]] = [0.2, 0.5, 0.8]
    for h in resale.BOUNDS:
        x = resale.project(partial["heads"][h], data[kept].to_numpy(), h)
        y = resale.project(converted["heads"]["repriced"][h], data.to_numpy(), h)
        assert np.array_equal(x, y)
    tree[0][0] = -1
    with pytest.raises(ValueError):
        model.as_estimator(base, partial)


def test_matched_bids_keep_ties_and_measure_top_quarter_overlap():
    from ml.merchant_groups.placements import summarize

    values = np.array([4, -5, 6, 8, 0])
    identity = np.arange(5)
    scores = {"native": identity, "base": -identity, "all": np.zeros_like(identity)}
    result = summarize(values, scores)
    assert result["native"]["top"]["gp"] == 8
    assert result["base"]["top"]["gp"] == -1
    assert result["base"]["top"]["losses"] == 1
    assert result["all"]["shared_with_native"] == 0
    assert result["all"]["top"] == result["base"]["top"]
    assert result["native"]["shared_with_native"] == 2
    with pytest.raises(ValueError):
        summarize(values, {"native": identity[:2]})
    assert summarize(values[:0], {}) == {}


def test_bundled_groups_match_the_full_repriced_model_and_the_protected_pins(monkeypatch):
    from ml.merchant import registry as reference
    from ml.merchant_groups import registry

    original, _ = reference.load("repriced")
    full, labels = registry.load("all")
    assert full == original
    assert labels == list(groups.GROUPS)
    assert registry.load("base")[1] == []
    selected, labels = registry.load()
    assert labels == groups.included(registry.SELECTED)
    assert original["fit"] == selected["fit"]
    assert selected["memory"] == original["memory"]
    assert set(registry.PINS) == {groups.key(m) for m in registry.VARIANTS.values()}
    with pytest.raises(ValueError):
        registry.load("winner")
    monkeypatch.setitem(registry.PINS, "set_00", "0" * 64)
    with pytest.raises(ValueError, match="weights"):
        registry.load("base")


def test_loading_cannot_mix_windows_or_permute_predictors(tmp_path):
    import json

    from ml.merchant import registry as reference
    from ml.merchant_groups import model, registry

    fitted = json.loads((registry.ROOT / "set_00.json").read_bytes())
    original = reference.ROOT / "resale.json"
    target = tmp_path / "set_00.json"
    with pytest.raises(ValueError, match="distinct"):
        model.load(original, tmp_path, [0, 0])
    fitted["features"].reverse()
    target.write_text(json.dumps(fitted))
    with pytest.raises(ValueError, match="Incompatible"):
        model.load(original, tmp_path, [0])
    fitted["features"].reverse()
    fitted["training"]["cutoff"] += 1
    target.write_text(json.dumps(fitted))
    with pytest.raises(ValueError, match="Incompatible"):
        model.load(original, tmp_path, [0])
