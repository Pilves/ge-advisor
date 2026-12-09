"""A paper onset watch must precede a fresh drop, including the publication blind spot."""

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import selloff_onset as s  # noqa: E402


def _history():
    rows = []
    for day in range(2):
        for halfhour in range(16):
            t = (day + 1) * s.DAY + halfhour * s.HORIZON_S
            for item in range(20):
                late = (item + halfhour) % 5 == 0
                rows.append(
                    {
                        "ts": t,
                        "item_id": item,
                        "reference_gp": 1000,
                        "observed_history_clean": True,
                        "blind_crossed": 0,
                        "blind_known_ts": t + 16,
                        "outcome_known_ts": t + s.HORIZON_S + 16,
                        "dumped": float(late),
                        "first_cross_ts": t + 600 if late else float("nan"),
                        **{f: (item + day + halfhour) / 5 for f in s.FEATURES},
                    }
                )
    return pd.DataFrame(rows)


def test_onset_needs_a_clean_history_and_a_full_five_minute_head_start():
    a = _history().iloc[:8].copy()
    a["dumped"] = 1.0
    a["first_cross_ts"] = a.ts + 300
    a.loc[1, "first_cross_ts"] = a.loc[1, "ts"]
    a.loc[2, "blind_crossed"] = 1
    a.loc[3, "observed_history_clean"] = False
    a.loc[4, "outcome_known_ts"] = float("nan")
    a.loc[5, "blind_crossed"] = float("nan")
    a.loc[6, "first_cross_ts"] = a.loc[6, "ts"] + 1800
    a.loc[7, "dumped"] = 0
    a.loc[7, "first_cross_ts"] = float("nan")
    out = s.onset_labels(a)
    assert out.iloc[:3].tolist() == [1.0, 0.0, 0.0]
    assert out.iloc[3:7].isna().all()
    assert out.iloc[7] == 0.0


def test_onset_issue_uses_only_prior_observed_outcomes_and_deterministic_budget():
    history = _history()
    cutoff = 3 * s.DAY
    candidates = history.iloc[:20][s.ID_COLUMNS + s.FEATURES + ["observed_history_clean"]].copy()
    candidates["ts"] = cutoff
    candidates.loc[:, s.FEATURES] = 1.0
    candidates.loc[0, "observed_history_clean"] = False
    expected = s.onset_forecasts(history, candidates, cutoff)
    assert expected.attrs["training_rows"] == 640
    assert expected.attrs["training_positives"] == 128
    assert 0 not in expected.item_id.tolist()
    assert expected.loc[expected.onset_watch, "item_id"].tolist() == [1]
    assert expected.onset_baseline_watch.sum() == 1
    assert expected.onset_probability.between(0, 1).all()

    # A formerly unobserved late vintage, a blind-bar revision and a truly
    # future row may have arbitrary labels and predictors without affecting us.
    unobserved = history.iloc[:3].copy()
    unobserved.loc[:, s.FEATURES] = 10000.0
    unobserved.loc[0, "outcome_known_ts"] = cutoff
    unobserved.loc[1, "blind_known_ts"] = cutoff + 1
    unobserved.loc[2, "ts"] = cutoff
    scored = s.onset_forecasts(pd.concat([history, unobserved]), candidates, cutoff)
    pd.testing.assert_frame_equal(expected, scored)
    assert scored.attrs == expected.attrs
    assert s.onset_forecasts(history, candidates.iloc[:1], cutoff).empty
    assert s.onset_forecasts(history.iloc[:20], candidates, cutoff) is None
    with pytest.raises(ValueError, match="cutoff"):
        s.onset_forecasts(history, candidates.assign(ts=cutoff - 1800), cutoff)
