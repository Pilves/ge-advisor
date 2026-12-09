import sqlite3
from contextlib import closing

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from ge_advisor.config import Config  # noqa: E402
from ml import technical_fill as tf  # noqa: E402


def fixture(conn):
    cfg = Config()
    t = cfg.model_epoch + 14 * tf.STEP + 15
    end = t // tf.STEP * tf.STEP
    conn.execute("CREATE TABLE fetch_log(endpoint,ts,n_items,fetched_at,http_status,revised)")
    conn.execute("CREATE TABLE bucket_5m(item_id,ts,avg_high,high_vol,avg_low,low_vol)")
    for i in range(12):
        ts = end - (12 - i) * tf.STEP
        conn.execute("INSERT INTO fetch_log VALUES ('5m',?,100,?,200,0)", (ts, ts + tf.STEP + 1))
        conn.execute("INSERT INTO bucket_5m VALUES (1,?,?,75,100,25)", (ts, 200 + int(i >= 9)))
    return cfg, t, end - tf.STEP


def test_buyer_sma_and_persistence_have_the_buyers_direction_and_known_scaling():
    with closing(sqlite3.connect(":memory:")) as db:
        cfg, t, _ = fixture(db)
        x = tf.indicators(db, cfg, t, 1)
        expected = np.tanh(100 * np.log(201 / ((5 * 200 + 3 * 201) / 8)))
        assert x == pytest.approx([expected, 0.5, 0, 0])


@pytest.mark.parametrize("invalidate", ["receipt", "revised", "unfunded", "missing"])
def test_unusable_last_bucket_is_neutral_and_flagged_without_jump_across_gap(invalidate):
    with closing(sqlite3.connect(":memory:")) as db:
        cfg, t, last = fixture(db)
        if invalidate == "receipt":
            db.execute("UPDATE fetch_log SET fetched_at=? WHERE ts=?", (t, last))
        elif invalidate == "revised":
            db.execute("UPDATE fetch_log SET revised=1 WHERE ts=?", (last,))
        elif invalidate == "unfunded":
            db.execute("UPDATE bucket_5m SET high_vol=0 WHERE ts=?", (last,))
        else:
            db.execute("DELETE FROM bucket_5m WHERE ts=?", (last,))
        assert tf.indicators(db, cfg, t, 1) == pytest.approx([0, 0, 1, 1])


def test_correction_meets_fixed_penalized_score_equations():
    xs = np.array([[0.7, 0.2, 0, 0], [-0.7, -0.2, 0, 0], [0, 0.4, 1, 0], [0, 0, 1, 1]] * 12)
    y = np.array([1, 0, 0, 1] * 12)
    base = np.full(len(y), 0.45)
    beta = tf.fit_correction(base, xs, y)
    p = tf.expit(tf.logit(base) + xs @ beta)
    assert np.max(np.abs(xs.T @ (p - y) + beta)) < 0.00001
    assert np.all(tf.fit_correction(base, np.zeros_like(xs), y) == 0)


def test_aggregate_retains_unknown_orders_for_paired_bounds_and_neutral_missing_features():
    controls = {"calibrated": 0.3, "frequency": 0.6, "engine_pace": 0.55}
    x = np.array([0.0, 0.0, 1.0, 1.0])
    rows = [
        tf.Order("<1K", 1, "exact", controls, x),
        tf.Order("1K–100K", None, "immature", controls, x),
        tf.Order("<1K", 1, "exact", {}, None),
    ]
    r = tf.grade(rows, np.array([0.0, 0.0, 0.2, -0.1]))
    assert (r["placed"], r["curve_issued"], r["no_curve"]) == (3, 2, 1)
    group = r["by_band"]["all"]
    assert r["unknown_reasons_among_issued"] == {"immature": 1}
    assert group["scores"]["technical"]["n"] == 1 and group["paired_bounds"]["calibrated"]["n"] == 2
    assert r["missing_sma_among_issued"] == r["missing_persistence_among_issued"] == 2
    assert tf.grade([], np.zeros(4))["by_band"]["all"]["scores"]["technical"] == {"n": 0}
