"""Coverage of a market feed and availability of an item's prints are distinct."""

from contextlib import closing

import pytest

from ge_advisor import db

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from test_selloff_data import STEP, T, _seed  # noqa: E402
from test_selloff_onset import _history  # noqa: E402

from ml import selloff_coverage as sc  # noqa: E402
from ml.selloff_data import FEATURE_COLUMNS, make_frame  # noqa: E402
from ml.selloff_onset import onset_labels  # noqa: E402


def test_clock_can_settle_without_item_prices_but_needs_all_feed_buckets(tmp_path):
    market = tmp_path / "market.db"
    _seed(market)
    original = make_frame(market).query("ts == @T")
    data = sc.prepare_coverage_training(market, original)
    assert data.coverage_known_ts.eq(T + 6 * STEP + 16).all()
    assert onset_labels(data)[data.item_id == 4].isna().all()  # Missing item volume in a valid bar.

    with closing(db.connect(market)) as c, c:
        c.execute("DELETE FROM fetch_log WHERE ts=?", (T + STEP,))
    with pytest.raises(ValueError, match="snapshot"):
        sc.prepare_coverage_training(market, original)
    data = sc.prepare_coverage_training(market, make_frame(market).query("ts == @T"))
    assert len(data) == len(original)
    assert data.coverage_known_ts.isna().all()  # Missing market record; no item can be graded.


def _training():
    history = _history()
    history["coverage_known_ts"] = history.outcome_known_ts
    # Items 0 and 1 historically have incomplete prints on every clock.
    history.loc[history.item_id < 2, ["dumped", "outcome_known_ts", "first_cross_ts"]] = float(
        "nan"
    )
    return history


def test_watches_use_prior_mature_feed_and_no_outcome_information_from_candidates():
    train = _training()
    cutoff = 3 * sc.DAY
    candidates = train.iloc[:20][FEATURE_COLUMNS].copy()
    candidates["ts"] = cutoff
    candidates["item_id"] -= 1  # Includes an item without training history.
    candidates["log_sell_volume"] = candidates["volatility"] = candidates["spread"] = 1.0
    candidates.loc[candidates.item_id == 2, "observed_history_clean"] = False
    expected = sc.coverage_watches(train, candidates, cutoff)
    assert expected.attrs["coverage_training_rows"] == len(train)
    assert expected.attrs["coverage_training_complete"] == 32 * 18
    assert expected[list(sc.WATCHES)].sum().eq(1).all()
    coverage = expected.set_index("item_id").coverage_probability
    assert coverage.loc[0] < coverage.loc[-1] < coverage.loc[3]
    assert 2 not in coverage
    assert expected.joint_onset_probability.eq(
        expected.coverage_probability * expected.onset_probability
    ).all()

    late = train.iloc[:3].copy()
    # These rows have unknown item outcomes, preventing onset-v1 from using them either.
    late["outcome_known_ts"] = float("nan")
    late.iloc[0, late.columns.get_loc("coverage_known_ts")] = cutoff
    late.iloc[1, late.columns.get_loc("coverage_known_ts")] = float("nan")
    late.iloc[2, late.columns.get_loc("ts")] = cutoff
    late["log_sell_volume"] = 100000
    updated = pd.concat([train, late], ignore_index=True)
    future = candidates.assign(
        blind_crossed=1, dumped=1, coverage_known_ts=0, first_cross_ts=cutoff
    )
    observed = sc.coverage_watches(updated, future, cutoff)
    pd.testing.assert_frame_equal(expected, observed)
    assert observed.attrs == expected.attrs
    assert sc.coverage_watches(train, candidates.assign(observed_history_clean=False), cutoff).empty


def test_development_evaluation_reports_unknowns_and_compares_the_same_clocks():
    history = _training()
    cutoff = 3 * sc.DAY
    candidate = history.iloc[:40].copy()
    candidate["ts"] = cutoff + candidate.ts - candidate.ts.min()
    candidate["first_cross_ts"] = candidate.ts + 600
    candidate["coverage_known_ts"] = candidate.ts + sc.HORIZON_S + 1
    candidate.loc[candidate.ts > cutoff, ["coverage_known_ts", "outcome_known_ts"]] = float("nan")
    data = pd.concat([history, candidate], ignore_index=True)
    result = sc.evaluate(data, cutoff)
    assert result["clocks"] == 2
    assert result["complete_feed_clocks"] == 1
    assert result["calibration"]["complete_prints"]["rows"] == 20
    assert result["calibration"]["confirmed_hit"]["rows"] == 20
    assert result["calibration"]["onset_given_complete_prints"]["rows"] == 18
    for arm in result["watches"].values():
        assert arm["selected"] == 2
        assert arm["unknown_feed"] == 1
        assert arm["unknown_early_drop"] == arm["unknown_item_prints"] + arm["unknown_feed"]
        assert arm["known_no_early_drop"] + arm["early_hits"] + arm["unknown_early_drop"] == 2
