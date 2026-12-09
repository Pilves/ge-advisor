import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from ml import owner_quantity_study as study  # noqa: E402
from ml.stack_completion_model import Features  # noqa: E402


def test_train_one_order_one_vote_excludes_unknown_and_late_labels(monkeypatch):
    last = (study.TRAIN_FREEZE - study.GAP) * 1000
    through = last // 1000 + study.HORIZON - 2

    def row(t, item, n, lo, hi):
        return {
            "placed_ms": t,
            "item_id": item,
            "price": 17,
            "total": n,
            "lower": lo,
            "upper": hi,
        }

    rows = [
        row(last - 3000, 1, 5, 2, 2),
        row(last - 3000, 2, 1000, 6, 6),
        row(last - 3000, 3, 10, 10, 10),  # Resolved but without tape.
        row(last - 3000, 4, 10, 2, 6),
        row(last - 1999, 5, 10, 0, 0),  # One millisecond short at the cursor.
        row(last + 1, 6, 1, 1, 1),
    ]
    checked = []

    def fake_offers(conn, *, as_of):
        checked.append(as_of)
        return rows

    def fake_features(conn, ts, item, ask, qty):
        return None if item == 3 else Features(float(item), math.log1p(qty), 0.0, 1.0)

    monkeypatch.setattr(study, "offers", fake_offers)
    monkeypatch.setattr(study, "covered_through", lambda c: through)
    monkeypatch.setattr(study, "features", fake_features)
    fitted = study.train(None)
    assert checked == [study.TRAIN_FREEZE]
    assert fitted.diagnostics == {
        "placed_before_cutoff": 5,
        "eligible": 4,
        "resolved": 3,
        "interval_only": 1,
        "excluded_immature": 1,
        "resolved_supported": 2,
    }
    assert fitted.pooled == pytest.approx((0.4 + 0.006 + 1) / 3)
    assert fitted.frequency(99) == fitted.pooled
    assert fitted.frequency(1) == pytest.approx((0.4 + 20 * fitted.pooled) / 21)
    scaler, ridge = fitted.model[0], fitted.model[1]
    assert ridge.alpha == 10 and ridge.intercept_ == pytest.approx((0.4 + 0.006) / 2)
    x = np.array([fake_features(None, 0, 1, 17, 5), fake_features(None, 0, 2, 17, 1000)])
    z = scaler.transform(x)
    y = np.array([0.4, 0.006])
    assert z.T @ (ridge.predict(z) - y) + 10 * ridge.coef_ == pytest.approx(np.zeros(4))


@pytest.mark.parametrize(
    ("raw", "clipped", "units"), [(-2.0, 0.0, 1), (1.3, 1.0, 300), (0.4, 0.4, 0)]
)
def test_bounded_predictor_and_native_pace(monkeypatch, raw, clipped, units):
    class Stub:
        def predict(self, rows):
            return [raw]

    def features(conn, ts, item, ask, qty):
        return None if item == 99 else Features(math.log1p(units / qty), math.log1p(qty), 0, 1)

    monkeypatch.setattr(study, "features", features)
    fitted = study.QuantityFit(Stub(), {}, 0.5, {})
    first = study.TEST_START
    assert fitted.predict(None, first, 1, 10, 2) == pytest.approx(
        {"model": clipped, "frequency": 0.5, "pace": min(1, 0.5 * 0.765 * units / 2)}
    )
    assert fitted.predict(None, first, 99, 10, 2) is None
    with pytest.raises(ValueError, match="embargo"):
        fitted.predict(None, first - 1, 1, 10, 2)


def test_paired_absolute_loss_extrema_exact_for_partial_integer_intervals():
    rows = [
        {"lower": 2, "upper": 6, "total": 8, "model": 0.55, "pace": 0.25},
        {"lower": 1, "upper": 9, "total": 10, "model": 0.21, "pace": 0.8},
    ]
    differences = []
    for i in range(2, 7):
        for j in range(1, 10):
            differences.append(
                sum(
                    abs(r["model"] - n / r["total"]) - abs(r["pace"] - n / r["total"])
                    for r, n in zip(rows, (i, j), strict=True)
                )
                / 2
            )
    assert study.paired_bounds(rows, "pace") == pytest.approx(
        {"lower": min(differences), "upper": max(differences)}
    )


def test_order_and_unit_error_have_different_weights():
    rows = [
        {"lower": 0, "upper": 0, "total": 100, "model": 0.5},
        {"lower": 1, "upper": 1, "total": 1, "model": 0.0},
    ]
    out = study.accuracy(rows, "model")
    assert out["mae"] == 0.75 and out["signed_error"] == -0.25
    assert out["unit_weighted_mae"] == pytest.approx(51 / 101)
    assert out["unit_weighted_signed_error"] == pytest.approx(49 / 101)
    assert (out["forecast_units"], out["observed_units"], out["posted_units"]) == (50, 1, 101)


def test_pre_registered_window_boundaries():
    assert study.window(study.TEST_START * 1000 - 1) is None
    assert study.window(study.TEST_START * 1000) == "morning"
    assert study.window(study.NOON * 1000 - 1) == "morning"
    assert study.window(study.NOON * 1000) is None
    assert study.window(study.EVENING * 1000 - 1) is None
    assert study.window(study.EVENING * 1000) == "evening"
    assert study.window(study.TEST_END * 1000) == "evening"
    assert study.window(study.TEST_END * 1000 + 1) is None
