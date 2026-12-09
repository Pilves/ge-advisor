from dataclasses import replace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from ge_advisor.engine.model import Bucket, ItemData  # noqa: E402
from ml.frozen_drop import CUTOFF, HOUR, FrozenDrop, load_drop  # noqa: E402
from ml.frozen_drop_study import labeled  # noqa: E402


def test_inference_uses_only_closed_known_hours_and_matches_fit():
    t = CUTOFF + 24 * HOUR
    starts = list(range(t - 7 * HOUR, t - HOUR, HOUR))
    bars = [Bucket(at, p + 20, 150, p, 100) for at, p in zip(starts, range(150, 156), strict=True)]
    item = ItemData(1, "test", 20, False, (), (), baseline=bars, baseline_ts=frozenset(starts))
    model = FrozenDrop((1.3, 2.1, 0.5, -0.1), -1.0)
    mats = [
        np.array([getattr(b, name) for b in bars] + [500, 145, 151], dtype=float)[:, None]
        for name in ("avg_low", "low_vol", "avg_high", "high_vol")
    ]
    valid = np.ones(9, dtype=bool)
    _, x, ref, y = labeled((np.array([1]), *mats, valid), 7, valid, valid)
    expected = 1 / (1 + np.exp(-(x[0] @ model.weights + model.intercept)))
    assert ref[0] == 155 and y[0] == 1
    assert model.probability(item, t) == pytest.approx(expected)
    assert model.probability(
        replace(item, baseline=[*bars, Bucket(t, 1, 1, 1, 1)]), t
    ) == pytest.approx(expected)
    assert model.probability(replace(item, baseline_ts=frozenset(starts[1:])), t) is None
    assert (
        model.probability(replace(item, baseline=[replace(bars[0], low_vol=0), *bars[1:]]), t)
        is None
    )
    assert model.probability(item, t + 1) is None
    assert model.probability(item, CUTOFF - HOUR) is None


def test_late_label_does_not_remove_prediction():
    valid = np.ones(9, dtype=bool)
    values = np.full((9, 1), 150.0)
    outcomes = valid.copy()
    outcomes[-1] = False
    result = labeled((np.array([1]), values, values, values, values, valid), 7, valid, outcomes)
    assert len(result[0]) == 1 and np.isnan(result[-1][0])


def test_loader_withholds_on_vintage_or_damaged_artifact(tmp_path):
    assert load_drop() is None
    path = tmp_path / "weights.json"
    path.write_text('{"weights": [1.0]}')
    assert load_drop(path, allow_reconstruction=True) is None
