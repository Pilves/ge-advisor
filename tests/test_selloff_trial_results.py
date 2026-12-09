"""A prospective decision keeps its item, baseline, and issuance time when prices arrive."""

import json

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import selloff_trial  # noqa: E402
from ml import selloff_trial_results as report

T = 1795132800  # UTC midnight
H = report.HORIZON


def save(path, d):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(d))


def record(t=T, item_id=1):
    return {
        "as_of": t,
        "issued_at": t - 90,
        "horizon_end": t + H,
        "revision": "v1",
        "rows": [
            {
                "item_id": item_id,
                "reference_gp": 100,
                "low_p50_gp": 96,
                "low_p10_gp": 90,
                "prior_low_gp": 95,
                "drop_probability": 0.8,
                "item_frequency_probability": 0.2,
                "alert": True,
                "onset_watch": True,
                "onset_baseline_watch": True,
                "onset_probability": 0.7,
                "onset_item_baseline": 0.1,
            }
        ],
    }


def label(t=T):
    return {
        "item_id": 1,
        "realized_low_gp": 95,
        "dumped": 1,
        "first_cross_ts": t + 300,
        "blind_crossed": 0,
        "blind_known_ts": t + 60,
        "outcome_known_ts": t + H + 60,
    }


@pytest.fixture
def root(tmp_path):
    save(tmp_path / "trial.json", {"start": T, "end": T + 4 * H, "cutoff": T - H, "revision": "v1"})
    return tmp_path


def test_unresolved_clocks_and_watches_keep_their_bounds(root):
    for t in (T, T + H):
        save(root / f"forecasts/{t}.json", record(t))
    save(root / f"outcomes/{T}.json", {"as_of": T, "rows": [label()]})
    r = report.results(root, now=T + 3 * H)
    assert (r["due_clocks"], r["missing_due_clocks"], r["valid_sealed_clocks"]) == (4, 2, 2)
    assert (r["mature_sealed_clocks"], r["mature_sealed_clocks_with_outcome_source"]) == (2, 1)
    assert r["unknown_low_prices"] == 1
    for watch in ("raw_alerts", "onset_watches", "item_frequency_onset_watches"):
        assert r[watch]["hits"] == 1 and r[watch]["unknown"] == 1 and r[watch]["false"] == 0
        assert r[watch]["precision_bounds"] == [0.5, 1.0]
    assert r["raw_alerts"]["hits_with_clear_blind_bar_and_5m_after_issue"] == 1
    assert r["median_price_mae_bps_vs_current"] == {
        "matched": 1,
        "model": 100.0,
        "baseline": 500.0,
        "gain": 400.0,
    }
    assert r["median_price_mae_bps_vs_previous_low"]["baseline"] == 0
    assert r["onset_brier_vs_item_frequency"]["gain"] == pytest.approx(0.72)
    json.dumps(r, allow_nan=False)


def test_skip_open_window_and_hide_outcomes_not_yet_available(root):
    save(root / f"forecasts/{T}.json", record())
    save(root / f"outcomes/{T}.json", {"as_of": T, "rows": [label()]})
    pending = report.results(root, now=T + 60)
    assert pending["mature_sealed_clocks"] == 0 and pending["candidate_rows"] == 0
    assert pending["pending_candidate_rows"] == pending["pending_onset_watches"] == 1
    late = report.results(root, now=T + H + 1)
    assert late["raw_alerts"]["unknown"] == late["onset_watches"]["unknown"] == 1


def test_invalid_seals_and_duplicate_items_are_rejected(root):
    for field, bad in [
        ("revision", "v2"),
        ("issued_at", T),
        ("issued_at", T - 301),
        ("horizon_end", T + H + 1),
        ("rows", record()["rows"] * 2),
    ]:
        save(root / f"forecasts/{T}.json", record() | {field: bad})
        with pytest.raises(ValueError):
            report.results(root, now=T + 2 * H)
    save(root / f"forecasts/{T}.json", record())
    for labels in ([label(), label()], [dict(label(), item_id=123)]):
        save(root / f"outcomes/{T}.json", {"as_of": T, "rows": labels})
        with pytest.raises(ValueError):
            report.results(root, now=T + 2 * H)


def test_checkpoint_feedback_uses_original_reference_and_respects_the_blind_bar(root, monkeypatch):
    save(root / f"forecasts/{T}.json", record())
    market = root / "market.db"

    def grade(path, sealed):
        assert path == market and sealed["rows"][0]["reference_gp"] == 100
        return [label() | {"blind_crossed": 1}]

    monkeypatch.setattr(selloff_trial, "grade", grade)
    r = report.results(root, market=market, now=T + 2 * H)
    assert r["outcomes_source"] == "explicit_market_checkpoint"
    assert r["raw_alerts"]["hits"] == r["raw_alerts"]["hits_already_crossed_in_blind_bar"] == 1
    assert r["raw_alerts"]["hits_with_clear_blind_bar_and_5m_after_issue"] == 0
    assert r["onset_watches"]["false"] == 1
    # Issued in the first legal second, sealed a little later. A crossing in the
    # first bucket cannot establish a full five-minute pre-seal lead.
    save(root / f"forecasts/{T}.json", record() | {"issued_at": T - 300})
    save(root / f"outcomes/{T}.json", {"as_of": T, "rows": [label() | {"first_cross_ts": T}]})
    first = report.results(root, now=T + 2 * H)
    assert first["raw_alerts"]["hits_with_clear_blind_bar_and_5m_after_issue"] == 0
