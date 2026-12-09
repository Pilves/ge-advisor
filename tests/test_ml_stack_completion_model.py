import math
import sqlite3
from contextlib import closing

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from ml import stack_completion_model as sm  # noqa: E402


@pytest.fixture
def tape():
    with closing(sqlite3.connect(":memory:")) as con:
        con.execute(
            "CREATE TABLE fetch_log(endpoint, ts, n_items, fetched_at, http_status, revised)"
        )
        con.execute("CREATE TABLE bucket_5m(ts, item_id, avg_high, high_vol, avg_low, low_vol)")
        first = sm.CONFIG.model_epoch + 20 * sm.BUCKET_5M
        for i in range(-10, 13):
            t = first + i * sm.BUCKET_5M
            con.execute("INSERT INTO fetch_log VALUES ('5m',?,100,?,200,0)", (t, t + 314))
            # The final seven bars alternate above and below the ask. Other items and
            # the instant-sell side are deliberately unrealistic.
            high = 110 if i % 2 else 90
            vol = 6 if i % 2 else 12
            con.execute("INSERT INTO bucket_5m VALUES (?,1,?,?,10000,1000000)", (t, high, vol))
            con.execute("INSERT INTO bucket_5m VALUES (?,2,900,6000,800,100)", (t,))
        yield con, first, first + 11 * sm.BUCKET_5M + 315


def test_engine_touch_and_whole_stack_features_use_only_buyer_side(tape):
    con, _, ts = tape
    # Six above-ask bars receive half their volume, six far below receive 1%.
    expected_units = 6 * (0.5 * 6 + 0.01 * 12)
    x = sm.features(con, ts, 1, 100, 10)
    assert x == pytest.approx(
        (math.log1p(expected_units / 10), math.log1p(10), math.log(100 / 110), 0.5)
    )
    large = sm.features(con, ts, 1, 100, 100)
    assert large.log_touch_per_unit == pytest.approx(math.log1p(expected_units / 100))
    assert large.log_relative_ask == x.log_relative_ask
    con.execute("UPDATE bucket_5m SET low_vol=0,avg_low=NULL")
    con.execute("UPDATE bucket_5m SET avg_high=100000 WHERE item_id=2")
    assert sm.features(con, ts, 1, 100, 10) == x
    assert sm.features(con, ts, 1, 100, 0) is None


@pytest.mark.parametrize(
    "defect",
    [
        "fetched_at=?",
        "fetched_at=ts+299",
        "revised=1",
        "http_status=500",
        "n_items=0",
        "n_items=49",
    ],
)
def test_receipt_publication_and_quality_are_reconstructed_at_placement(tape, defect):
    con, first, ts = tape
    last = first + 11 * sm.BUCKET_5M
    con.execute(
        f"UPDATE fetch_log SET {defect} WHERE ts=?", ((ts, last) if "?" in defect else (last,))
    )
    x = sm.features(con, ts, 1, 100, 10)
    assert x.log_relative_ask == pytest.approx(math.log(100 / 90))
    assert x.reaching_fraction == pytest.approx(5 / 11)


def test_nominal_publication_rolls_the_entire_twelve_position_window(tape):
    con, first, ts = tape
    con.execute("UPDATE fetch_log SET fetched_at=ts+300")
    assert sm.features(con, ts - 1, 1, 100, 10).log_relative_ask == pytest.approx(
        math.log(100 / 90)
    )
    assert sm.features(con, ts, 1, 100, 10).log_relative_ask == pytest.approx(math.log(100 / 110))
    con.execute("UPDATE bucket_5m SET high_vol=0,avg_high=NULL WHERE ts<?", (first,))
    con.execute("UPDATE bucket_5m SET high_vol=0 WHERE ts=?", (first,))
    assert sm.features(con, ts, 1, 100, 10).reaching_fraction == pytest.approx(6 / 11)


def test_six_prints_and_fifteen_minutes_since_last_funded_close_are_required(tape):
    con, first, ts = tape
    con.execute(
        "UPDATE bucket_5m SET high_vol=0 WHERE ts>=? OR ts<?", (first + 9 * 300, first + 3 * 300)
    )
    # Last remaining start is first+8*300. Exactly 900s after close is usable if six prints.
    cutoff = first + 8 * 300 + 300 + 900
    assert sm.features(con, cutoff, 1, 100, 10) is not None
    assert sm.features(con, cutoff + 1, 1, 100, 10) is None
    con.execute("UPDATE bucket_5m SET avg_high=NULL WHERE ts=?", (first + 5 * 300,))
    assert sm.features(con, cutoff, 1, 100, 10) is None
    assert sm.features(con, ts, 1, 100, 10) is None


def test_revisions_and_future_counts_cannot_reinstate_sparse_buckets(tape):
    con, first, ts = tape
    # Earlier complete receipts establish a 100-item baseline; a long outage must
    # not reset the as-of median inside the last twelve spots.
    con.execute("UPDATE fetch_log SET n_items=20 WHERE ts>=?", (first,))
    assert sm.features(con, ts, 1, 100, 10) is None
    con.execute("UPDATE fetch_log SET fetched_at=? WHERE ts<?", (ts + 300, first))
    assert sm.features(con, ts, 1, 100, 10) is not None
    con.execute("UPDATE fetch_log SET revised=1 WHERE ts>=?", (first,))
    assert sm.features(con, ts, 1, 100, 10) is None


def test_each_owner_order_contributes_once_to_both_train_only_standardized_fits():
    data = [
        (i, sm.Features(i / 10, math.log1p(i + 2), (-1) ** i, (i % 5) / 4), int(i % 3 == 0))
        for i in range(16)
    ]
    fits = sm.fit([*data, (20, None, 1), (21, sm.Features(1e6, 1e6, 1e6, 1e6), None)])
    x = np.array([r[1] for r in data])
    y = np.array([r[2] for r in data])
    for arm, n in (("pace", 1), ("model", 4)):
        scaler, logistic = fits[arm].steps[0][1], fits[arm].steps[1][1]
        assert scaler.mean_ == pytest.approx(np.mean(x[:, :n], axis=0))
        probs = fits[arm].predict_proba(x[:, :n])[:, 1]
        gradient = scaler.transform(x[:, :n]).T @ (probs - y) + logistic.coef_[0]
        assert abs(sum(probs - y)) < 0.003 and np.max(abs(gradient)) < 0.003
        assert logistic.C == 1
    result = sm.predict(fits, data[4][1])
    assert set(result) == {"pace", "model"} and all(0 < p < 1 for p in result.values())
    assert sm.predict(fits, None) is None
    assert sm.predict(sm.fit([(1, data[0][1], 0)]), data[0][1]) is None
    assert sm.fit([(3, None, None)]) is None
    with pytest.raises(ValueError, match="Duplicate"):
        sm.fit([*data, data[-1]])
