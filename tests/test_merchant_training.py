"""Fit-length diagnostics and the predeclared selection procedure."""

import json

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ml.merchant_training import (  # noqa: E402
    POLICIES,
    REFERENCE,
    ROUNDS,
    WINDOWS,
    diagnostics,
    fit,
    key,
    replay,
    report,
)
from ml.resale import model  # noqa: E402
from ml.roundtrip.market import DAY, digest, midnight  # noqa: E402


def test_training_dates_count_included_panels_with_a_gap_and_unequal_row_counts():
    stamps = [i * DAY + 30 for i in range(32) if i != 30]
    rows = pd.DataFrame({"ts": sorted(stamps + stamps[-2:])})
    assert fit.sample(rows, 0) == 0
    for window in (7, 14, 28):
        first = fit.sample(rows, window)
        assert first == len(stamps) - window
        assert rows.ts.iloc[first:].nunique() == window
        assert first == 0 or rows.ts.iloc[first - 1] < rows.ts.iloc[first]
    for bad in (1, -1, 21, 100):
        with pytest.raises(ValueError):
            fit.sample(rows, bad)
    with pytest.raises(ValueError):
        fit.sample(rows.iloc[::-1], 7)
    with pytest.raises(ValueError):
        fit.sample(rows.iloc[:6], 7)


def test_training_rejects_late_or_reordered_labels_even_if_file_digest_matches(tmp_path):
    day = midnight("2026-11-12")
    cutoff = day + DAY
    panel = tmp_path / "2026-11-12.parquet"
    raw = pd.DataFrame(
        [
            dict(
                ts=day + 30,
                item_id=item,
                qty=4,
                bid=100,
                available=day + 7215,
                gain=item / 4,
                damage=0.1,
                occupied=1.5,
                pending=0.3,
            )
            for item in (1, 2)
        ]
    )
    base = {
        "sources": {"panels": {panel.name: "panel"}},
        "fit": {"cutoff": cutoff, "horizon": 7200},
    }
    matrix = pd.DataFrame({"target_" + name: raw[name] for name in model.BOUNDS})
    matrix["weight"] = 1.0

    def write(data):
        data.to_parquet(panel, index=False)
        (tmp_path / "labels.json").write_text(json.dumps({panel.name: digest(panel)}))

    write(raw)
    pd.testing.assert_frame_equal(fit.labels(tmp_path, base, matrix), raw)
    for changed in (
        raw.assign(available=cutoff),
        raw.assign(available=day + 30),
        raw.assign(ts=cutoff - 7200, available=cutoff - 1),
        raw.assign(item_id=1),
        raw.iloc[::-1],
    ):
        write(changed)
        with pytest.raises(ValueError, match="Labels"):
            fit.labels(tmp_path, base, matrix)
    panel.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Unregistered"):
        fit.labels(tmp_path, base, matrix)


def test_shorter_predictor_keeps_baseline_and_order_of_additive_updates():
    heads = {k: {"base": -2, "trees": [[[n / 1e5]] for n in range(440)]} for k in model.BOUNDS}
    for n in ROUNDS:
        shorter = replay.prefix(heads, n)
        for k, h in shorter.items():
            assert h["base"] == -2 and h["trees"] == heads[k]["trees"][:n]
            assert len(heads[k]["trees"]) == 440
        x = np.zeros((2, 1))
        y = model.project(shorter["gain"], x, "gain")
        np.testing.assert_allclose(y, np.exp(-2 + n * (n - 1) / 2e5))
    for bad in (0, 109, 441):
        with pytest.raises(ValueError):
            replay.prefix(heads, bad)
    heads["pending"]["trees"].pop()
    with pytest.raises(ValueError):
        replay.prefix(heads, 55)


def test_chosen_length_uses_only_calibrated_wallet_results_and_explicit_tie_rules():
    assert len(set(POLICIES)) == len(ROUNDS) * len(WINDOWS) == 16
    records = {name: {"gp": 2, "basis": 20} for name in POLICIES}
    sessions = [{"results": {"g0b": records, "other": {REFERENCE: {"gp": 9}}}}]
    assert replay.choose(sessions)["selected"] == key(0, 55)
    records[key(7, 220)]["basis"] = 19
    assert replay.choose(sessions)["selected"] == key(7, 220)
    records[key(14, 220)]["basis"] = 19
    assert replay.choose(sessions)["selected"] == key(14, 220)
    records[REFERENCE]["gp"] = 3
    assert replay.choose(sessions)["selected"] == REFERENCE
    with pytest.raises(ValueError):
        replay.choose([])
    with pytest.raises(ValueError):
        key(1, 110)
    with pytest.raises(ValueError):
        key(14, 10)


def test_same_costs_use_gain_less_damage_per_charged_hour():
    heads = {}
    for name, value in {"gain": 0.4, "damage": 0.02, "occupied": 1.0, "pending": 0.6}.items():
        heads[name] = dict(base=value if name == "occupied" else np.log(value), trees=[])
    records = {REFERENCE: dict(features=["x"], heads=heads)}
    data = pd.DataFrame({"x": [0.0, 0.0]})
    scores = replay.scores(records, data, np.array([4, 8]), np.array([100, 100]))
    np.testing.assert_allclose(scores[REFERENCE].to_numpy(), np.array([-0.4, 1.2]) / 1.35)


def test_diagnostics_use_the_capped_net_and_keep_occupied_time_separate():
    values = {"gain": 0.4, "damage": 0.02, "occupied": 1.0, "pending": 0.6}
    heads = {k: dict(base=v if k == "occupied" else np.log(v), trees=[]) for k, v in values.items()}
    data = pd.DataFrame(np.zeros((1, len(model.FIELDS))), columns=model.FIELDS)
    target = pd.DataFrame(
        [dict(ts=1, available=2, item_id=3, bid=100, qty=4, unit_profit=10, **values)]
    )
    target["uncapped"] = 20
    result = diagnostics.errors(data, target, {REFERENCE: {"heads": heads}})
    assert result["average_gp"] == 8
    assert result["errors"][REFERENCE]["mae_gp"] < 1e-10
    assert result["errors"][REFERENCE]["occupied"] == 0
    target["damage"] = 0.03
    assert diagnostics.errors(data, target, {REFERENCE: {"heads": heads}})["errors"][REFERENCE][
        "bias_gp"
    ] == pytest.approx(4.0)


def test_same_total_profit_does_not_allow_a_different_control_path():
    metadata = dict(
        capital=100_000_000, slots=8, market="bars", models={"reference": "weights"}, panels={}
    )
    clock = dict(start=0, stop=10800, quotes=1, actions=2, on_time_bars=36)
    entries = {k: {"gp": 4, "bids": 2} for k in POLICIES}
    records = [{**clock, "results": {"g0b": entries}}]
    trials = dict(**metadata, start=0, stop=10800, sessions=records, scales=["g0b"])
    archived = dict(
        **metadata,
        sessions=[{**clock, "results": {"g0b": {"set_31": {"gp": 4, "bids": 2}}}}],
    )
    assert report.checked(trials, archived, ["g0b"]) == 1
    entries[REFERENCE]["bids"] = 3
    with pytest.raises(ValueError, match="wallet differs"):
        report.checked(trials, archived, ["g0b"])


def test_offline_planner_rejects_mismatched_training_receipt(tmp_path, monkeypatch):
    from ml.merchant_training import __main__ as command

    source = tmp_path / "receipt.json"
    monkeypatch.setattr(command, "RECEIPT", source)
    sample = {0: {"dates": 53, "rows": 233350}}
    data = {"reference": command.registry.RESALE, "weights": "a"}
    original = {"heads": {"resting": "fixed", "repriced": "old"}}
    models = {key(0, 220): {"heads": "longer"}}
    monkeypatch.setattr(command.replay, "load", lambda *_: (original, models, data, sample))
    source.write_text(json.dumps({"models": data, "samples": sample}))
    fitted, meta = command.load(0, 220)
    assert fitted["heads"] == {"resting": "fixed", "repriced": "longer"}
    assert original["heads"]["repriced"] == "old"
    assert meta == sample[0]
    data["weights"] = "b"
    with pytest.raises(ValueError, match="Weights differ"):
        command.load(0, 220)
