import json

import pytest

pytest.importorskip("sklearn")
import pandas as pd

from ml import selloff_comparison as trial
from ml.selloff_comparison import WATCHES
from ml.selloff_trial import seal

MANIFEST = {
    "version": trial.VERSION,
    "primary_policies": list(trial.PRIMARY),
    "secondary_policy": trial.ARCHIVE,
}
TS = 1_800_000_000


def fixture(root):
    seal(root / "trial.json", {**MANIFEST, "start": TS, "end": TS + 3600, "revision": "abc"})
    pick = dict.fromkeys(WATCHES, True) | {"item_id": 1, "reference_gp": 200.5}
    record = {
        "as_of": TS,
        "issued_at": TS - 91,
        "revision": "abc",
        "eligible_count": 2,
        "rows": [pick],
    }
    seal(root / "forecasts" / f"{TS}.json", record)
    return pick, record


def test_status_counts_open_and_missing_clocks(tmp_path):
    fixture(tmp_path)
    assert trial.results(tmp_path, now=TS - 1)["scheduled"] == 0
    status = trial.results(tmp_path, now=TS + 1800)
    assert status["open_windows"] == [TS]
    assert status["missed"] == [TS + 1800]
    assert status["minimum_issue_lead_seconds"] == 91
    assert trial.results(tmp_path, now=TS + 1815)["awaiting_grade"] == [TS]


def test_sealed_grade_reproduces_and_cancels_shared_pick(tmp_path):
    pick, _ = fixture(tmp_path)
    row = pick | {
        "ts": TS,
        "onset_lower": 0,
        "onset_upper": 1,
        "bar_states": "CC?????",
        "bar_sources": ",".join(["observed"] * 2 + ["item_missing"] * 5),
        "horizon_mature": True,
        "first_start_min_s": 300,
        "first_start_max_s": 1500,
        "grade_as_of": TS + 7200,
    }
    out = tmp_path / "outcomes" / f"{TS}.json"
    seal(out, {"as_of": TS, "graded_at": TS + 7200, "rows": [row]})
    assert trial.results(tmp_path, now=TS + 7199)["awaiting_grade"] == [TS]
    observed = trial.results(tmp_path, now=TS + 7200)
    assert observed["graded_clocks"] == 1
    pairs = observed["comparisons"].values()
    assert len(pairs) == 8 and all(p["paired_gain_bounds"] == [0, 0] for p in pairs)
    tampered = json.loads(out.read_bytes())
    tampered["rows"][0]["reference_gp"] += 1
    out.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="sealed choices"):
        trial.results(tmp_path, now=TS + 7200)


def test_capture_seals_once_with_deadline_and_frozen_digest(tmp_path, monkeypatch):
    frame = tmp_path / "training.parquet"
    pd.DataFrame({"x": [1]}).to_parquet(frame)
    rates = tmp_path / "rates.json"
    seal(rates, {"rates": []})
    seal(
        tmp_path / "trial.json",
        {
            "start": TS,
            "end": TS + 3600,
            **MANIFEST,
            "cutoff": TS - 3600,
            "frame_sha256": trial.digest(frame),
            "rates_sha256": trial.digest(rates),
            "revision": "abc",
        },
    )
    monkeypatch.setattr(trial.time, "time", lambda: TS - 90)
    monkeypatch.setattr(trial, "checkpoint", lambda path, ts, **kwargs: path.touch())
    monkeypatch.setattr(trial, "features_at", lambda market, ts: [])

    def choices(*args):
        return {"candidate_count": 0, "eligible_count": 0, "rows": []}

    monkeypatch.setattr(trial, "choices", choices)
    monkeypatch.setattr("ml.selloff_order_trial.snapshot_orders", lambda market, ts, rows: rows)
    real_seal = trial.seal
    monkeypatch.setattr(
        trial,
        "seal",
        lambda path, record, deadline: real_seal(path, record, deadline=deadline, clock=lambda: TS),
    )
    with pytest.raises(TimeoutError):
        trial.capture(tmp_path)
    monkeypatch.setattr(
        trial,
        "seal",
        lambda path, record, deadline: real_seal(
            path, record, deadline=deadline, clock=lambda: TS - 1
        ),
    )
    trial.capture(tmp_path)
    path = tmp_path / "forecasts" / f"{TS}.json"
    before = path.read_bytes()
    frame.write_bytes(b"changed")
    trial.capture(tmp_path)
    assert path.read_bytes() == before
    monkeypatch.setattr(trial.time, "time", lambda: TS + 1710)
    with pytest.raises(ValueError, match="Frozen training"):
        trial.capture(tmp_path)
