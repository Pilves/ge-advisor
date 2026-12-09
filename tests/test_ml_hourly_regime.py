"""Historical boundaries and a full hour of advance warning in the hourly archive pilot."""

import sqlite3
from contextlib import closing

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import hourly_regime as hr  # noqa: E402


def tape(items=3):
    shape = (24, items)
    return (
        np.arange(items),
        np.full(shape, 200.0),
        np.full(shape, 100.0),
        np.full(shape, 210.0),
        np.full(shape, 100.0),
        np.ones(24, dtype=bool),
    )


def test_only_post_lead_hour_prices_can_trigger_fresh_event():
    data = tape()
    _, low, _, _, _, _ = data
    issue = 13
    low[issue - 1, 0] = 194
    low[issue, 1] = 194
    low[issue + 1] = 194
    frame = hr.at_decision(data, {"first": hr.EPOCH}, issue).sort_values("item_id")
    assert frame.reference_gp.tolist() == [200, 200, 200]
    assert frame.label.tolist() == [0, 0, 1]
    prior = frame[hr.BASE + ["item_id"]].copy()
    low[issue + 1] = 1_000_000
    low[issue + 2] = np.nan
    later = hr.at_decision(data, {"first": hr.EPOCH}, issue).sort_values("item_id")
    pd.testing.assert_frame_equal(later[prior.columns], prior)
    assert later.label.isna().all()
    assert later.hit_lower.tolist() == [0, 0, 0]
    assert later.hit_upper.tolist() == [0, 0, 1]


def test_missing_history_abstains_and_volume_ties_have_deterministic_limit():
    data = tape(300)
    ids, _, sell, _, buy, valid = data
    # The 12 eligible feature bars start after this clock; newer volume must have no effect.
    sell[11, 299] = buy[11, 299] = 5000
    actual = hr.at_decision(data, {"first": hr.EPOCH}, 13)
    assert actual.item_id.tolist() == [299, *range(255)]
    sell[12:, 297] = buy[12:, 297] = 1_000_000
    pd.testing.assert_series_equal(
        hr.at_decision(data, {"first": hr.EPOCH}, 13).item_id, actual.item_id
    )
    valid[5] = False
    assert hr.at_decision(data, {"first": hr.EPOCH}, 13) is None


def test_training_outcomes_after_embargo_do_not_change_any_arm_and_pre_never_grades():
    start = hr.FOLDS[0]

    def batch(day, rows, pre):
        dt = pd.DataFrame(
            {
                "ts": day + np.arange(rows) * hr.HOUR,
                "item_id": np.arange(rows) % 4,
                "reference_gp": 200,
                "label": np.arange(rows) % 2,
                "pre": pre,
            }
        )
        for i, feature in enumerate(hr.BASE):
            dt[feature] = (dt.item_id + i) % 3
        return dt

    pre = batch(hr.EPOCH - 60 * hr.HOUR, 40, 1)
    post = batch(start - 60 * hr.HOUR, 50, 0)
    test = batch(start, 8, 0)
    first, _ = hr.predict_fold(post, pre, test, start)
    late = batch(start - 7 * hr.HOUR, 7, 0)
    changed, _ = hr.predict_fold(
        pd.concat([post, late], ignore_index=True), pre, test.assign(label=1 - test.label), start
    )
    pd.testing.assert_frame_equal(first, changed)
    for arm in hr.ARMS:
        assert first.groupby("ts")[arm + "_watch"].sum().eq(1).all()
    with pytest.raises(ValueError, match="overlap"):
        hr.predict_fold(post, pre, pre, start)


def test_incomplete_pilot_fails_before_reading_item_history(tmp_path):
    from ge_advisor import db
    from ge_advisor.config import Config

    path = tmp_path / "pilot.db"
    db.initialize_storage(Config(db_path=path))
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "INSERT INTO fetch_log(endpoint,ts,fetched_at,http_status,n_items) "
            "VALUES('1h',?,?,200,0)",
            (hr.EPOCH - hr.HOUR, hr.EPOCH),
        )
    with pytest.raises(ValueError, match="1 of 168"):
        hr.read_tape(path, pilot=True)
