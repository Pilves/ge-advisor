"""Regression tests for forecast vintage, selection using unresolved candidates, and baselines."""

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import selloff as s  # noqa: E402

FEATURES = ["sell_pressure", "past_low_ratio"]


def example():
    rows = []
    for day in range(3):
        for step in range(6):
            t = day * s.DAY + step * s.HORIZON
            for item in range(6):
                drop = (step + item) % 3 == 0
                rows.append(
                    {
                        "ts": t,
                        "item_id": item,
                        "reference_gp": 1000,
                        "sell_pressure": (step + item) / 12,
                        "past_low_ratio": 0.99,
                        "realized_low_gp": 950 if drop else 1000,
                        "dumped": int(drop),
                        "outcome_known_ts": t + s.HORIZON + 60,
                        "first_cross_ts": t + 300 if drop else None,
                        "blind_crossed": False,
                    }
                )
    return pd.DataFrame(rows)


def test_train_respects_actual_arrival_and_clock_boundaries():
    frame = example()
    frame.loc[0, "outcome_known_ts"] = s.DAY
    train, val, v, t = s.windows(frame)
    assert (v, t) == (s.DAY, 2 * s.DAY)
    assert 0 not in train.index
    assert train.outcome_known_ts.max() < v and train.ts.max() + s.HORIZON <= v
    assert val.ts.min() == v and val.ts.max() < t
    with pytest.raises(s.InsufficientHistory):
        s.windows(frame[frame.ts < 2 * s.DAY])


def test_unknown_alert_is_neither_replaced_nor_counted_as_a_miss():
    frame = example().iloc[:6].copy()
    frame["model"] = [0.5, 0.9, 0.9, 0.5, 0.3, 0.1]
    frame.loc[1, "dumped"] = float("nan")  # tied higher-scoring item sorts first by ID
    summary = s.alerts(frame, "model", 0.8)
    assert (summary["selected"], summary["known"], summary["unknown"]) == (1, 0, 1)
    assert summary["precision_known"] is None
    assert summary["precision_bounds"] == [0.0, 1.0]
    assert not s.alert_mask(frame, "model", 0.9).any()


def test_issued_forecast_is_independent_of_later_results_and_single_item_filter():
    frame = example()
    now = 2 * s.DAY
    candidates = frame[frame.ts == now].drop(columns=["dumped", "realized_low_gp"])
    first = s.forecast(frame, FEATURES, candidates, now)
    frame.loc[frame.ts >= s.DAY, ["dumped", "realized_low_gp"]] = [0, 998]
    assert s.forecast(frame, FEATURES, candidates, now) == first
    single = s.forecast(frame, FEATURES, candidates, now, item=1)
    assert single["rows"] == [r for r in first["rows"] if r["item_id"] == 1]
    assert all(1 <= r["low_p10_gp"] <= r["low_p50_gp"] for r in first["rows"])
    assert sum(r["alert"] for r in first["rows"]) <= 1


def test_static_item_baseline_and_one_partial_test_day():
    frame = example()
    train, _, _, test_time = s.windows(frame)
    model = s.Estimate.fit(train, FEATURES)
    candidates = frame[frame.ts == test_time].copy()
    candidates.loc[candidates.index[0], "item_id"] = 99
    scored = model.score(candidates)
    assert scored.loc[0, "item_frequency"] == model.climatology
    report = s.evaluate(frame, FEATURES)
    assert report["test_days_with_labels"] == 1
    assert report["day_se_brier_gain_over_item_frequency"] is None
    daily = next(iter(report["by_utc_date"].values()))
    assert daily == report["test"]
    assert set(daily["risk"]) == set(s.RISK_SCORES)
    assert daily["same_alert_times"]["model"]["selected"] == daily["alerts"]["model"]["selected"]
