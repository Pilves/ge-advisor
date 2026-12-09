"""Public sell-off targets and live scoring must use the same forecast-time universe."""

from contextlib import closing

import pytest

from ge_advisor import db
from ge_advisor.config import Config

pd = pytest.importorskip("pandas")

from ml import selloff_data as sd  # noqa: E402

T = ((Config().model_epoch // 1800) + 2) * 1800 + 12 * 3600
STEP = sd.BUCKET_S
REF = 4_000_000_000.125


def _seed(path):
    with closing(db.connect(path)) as c:
        db.migrate(c)
        for k in range(-37, 6):
            prices = [REF, 100.25, 1000, 1000, 50, 1000]
            if k == -1:  # Unavailable at decision time; this one starts falling early.
                prices[2] = 950
            if k == -2:  # Already fell relative to the trailing hour.
                prices[5] = 960
            if k in (1, 4):
                prices[0] = REF * 0.95
                prices[2] = 950
            if k == 0:
                prices[1] = 97.25  # Rounding averages first would mistakenly call this a drop.
            rows = [
                (i, low + 2, 3, low, 0 if i == 4 and k == 2 else 9)
                for i, low in enumerate(prices, start=1)
            ]
            db.upsert_buckets(c, "5m", T + k * STEP, rows, fetched_at=T + k * STEP + 315)
        c.commit()


def test_selloff_features_ignore_open_bar_and_unresolved_outcomes(tmp_path):
    path = tmp_path / "market.db"
    _seed(path)
    features = sd.features_at(path, T)
    assert features.item_id.tolist() == [1, 2, 3, 4]
    assert features.sell_pressure.tolist() == [0.75] * 4
    assert features.reference_gp.tolist() == [REF, 100.25, 1000, 1000]
    assert features[sd.FEATURES].notna().all().all()
    df = sd.make_frame(path)
    rows = df[df.ts == T].set_index("item_id")
    pd.testing.assert_frame_equal(features, rows.reset_index()[sd.FEATURE_COLUMNS])
    sealed = features[["item_id", "reference_gp"]]
    grade = sd.outcomes_at(path, T, sealed).set_index("item_id")
    pd.testing.assert_frame_equal(grade, rows[sd.OUTCOMES + sd.DIAGNOSTICS])
    assert rows.loc[1, "dumped"] == 1
    assert rows.loc[1, "first_cross_ts"] == T + STEP
    assert rows.loc[1, "realized_low_gp"] == pytest.approx(REF * 0.95)
    assert rows.loc[1, "outcome_known_ts"] == T + 6 * STEP + 16
    assert rows.loc[2, "dumped"] == 0
    assert pd.isna(rows.loc[2, "first_cross_ts"])
    assert rows.loc[3, "blind_crossed"] == 1
    assert rows.loc[3, "blind_known_ts"] == T + 16
    assert pd.isna(rows.loc[4, "dumped"])  # Missing future sell print stays in the universe.
    with closing(db.connect(path)) as c, c:
        c.execute("DELETE FROM fetch_log WHERE ts>=?", (T - STEP,))
        c.execute("DELETE FROM bucket_5m WHERE ts>=?", (T - STEP,))
    pd.testing.assert_frame_equal(features, sd.features_at(path, T))
    assert T not in sd.make_frame(path).ts.tolist()  # Physical archive ended before T.


@pytest.mark.parametrize("broken", ["late", "same_second", "partial", "unclosed", "suspect"])
def test_selloff_requires_provable_prior_vintages(tmp_path, broken):
    path = tmp_path / "market.db"
    _seed(path)
    bucket = T - 3 * STEP
    with closing(db.connect(path)) as c, c:
        if broken == "partial":
            c.execute("DELETE FROM fetch_log WHERE ts=?", (bucket,))
        elif broken == "suspect":
            c.execute("UPDATE fetch_log SET n_items=1 WHERE ts=?", (bucket,))
        else:
            when = {"late": T + 1, "same_second": T, "unclosed": bucket + 299}[broken]
            c.execute("UPDATE fetch_log SET fetched_at=? WHERE ts=?", (when, bucket))
    assert sd.features_at(path, T).empty


def test_selloff_rejects_suspect_future_feed_without_changing_eligibility(tmp_path):
    path = tmp_path / "market.db"
    _seed(path)
    with closing(db.connect(path)) as c, c:
        c.execute("UPDATE fetch_log SET n_items=1 WHERE ts=?", (T + STEP,))
    rows = sd.make_frame(path).query("ts == @T")
    assert rows.item_id.tolist() == [1, 2, 3, 4]
    assert rows.outcome_known_ts.isna().all()
    assert rows.dumped.isna().all()
    with pytest.raises(ValueError, match="half-hour"):
        sd.features_at(path, T + 1)


def test_clean_history_requires_six_observed_prices_above_threshold(tmp_path):
    path = tmp_path / "market.db"
    _seed(path)
    with closing(db.connect(path)) as c, c:
        c.execute("UPDATE bucket_5m SET low_vol=0 WHERE item_id=1 AND ts=?", (T - 4 * STEP,))
        c.execute("UPDATE bucket_5m SET avg_low=970 WHERE item_id=3 AND ts=?", (T - 4 * STEP,))
    features = sd.features_at(path, T).set_index("item_id")
    assert features.observed_history_clean.to_dict() == {1: False, 2: True, 3: False, 4: True}
    assert "observed_history_clean" not in sd.FEATURES
