import json
import math
import shutil
import sqlite3
from contextlib import closing

import pytest

pytest.importorskip("numpy")
pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from ml import ranker_refit as ranker  # noqa: E402
from ml import ranker_refit_build as build  # noqa: E402
from ml import ranker_refit_validation as validation  # noqa: E402
from ml import ranker_refit_watch as watch  # noqa: E402


def test_portable_sealed_scores_and_pins(tmp_path):
    candidate = {
        "qty": 50_000,
        "bid": 5,
        "unit_profit": 1,
        "rank_ep": 26852.7066433118,
        "e_buy_rank": 64406.56387434622,
        "e_sell_rank": 170707.97247396395,
        "touch_rate_buy": 351308.5302237066,
        "touch_rate_sell": 456151.54253413243,
        "margin_fraction": 0.2,
        "vol_ratio": 0.5592659283392853,
    }
    ref = ranker.load_ranker("sealed")
    assert ref.score(candidate) == 31031.84987184101
    assert ranker.features(candidate) == build.learning.design(candidate)
    for k, v in (
        ("qty", 0),
        ("qty", -1),
        ("qty", math.nan),
        ("rank_ep", math.nan),
        ("vol_ratio", None),
    ):
        assert ref.score(dict(candidate, **{k: v})) is None
    assert ref.score({}) is None
    assert ranker.load_ranker("validation", tmp_path, allow_reconstructed=True) is None
    path = tmp_path / "sealed"
    shutil.copytree(ranker.BUNDLED / "sealed", path)
    with pytest.raises(ValueError, match="Unexpected frozen"):
        ranker.load_ranker("sealed", tmp_path, expected_sha256="0")
    (path / "ranker.json").write_text("[]")
    with pytest.raises(ValueError, match="weight digest mismatch"):
        ranker.load_ranker("sealed", tmp_path)
    (path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest digest mismatch"):
        ranker.load_ranker("sealed", tmp_path)


def test_validation_requires_opt_in_and_immutable_pin(tmp_path):
    folder = tmp_path / "ranker-refit/artifacts/validation"
    source = ranker.BUNDLED / "sealed"
    weights = (source / "ranker.json").read_bytes()
    metadata = json.loads((source / "manifest.json").read_bytes())
    day = ranker.DAYS["validation"]
    metadata.update(
        phase="validation",
        fit_day=day,
        label_cutoff_exclusive=day - 7200,
        observations_retrieved_after_cutoff=True,
    )
    assert ranker.load_ranker("validation", folder.parent, allow_reconstructed=True) is None
    build.publish_weights(folder, weights, metadata)
    pin = watch.frozen_validation(tmp_path)
    assert watch.frozen_validation(tmp_path) == pin
    assert build.publish_weights(folder, weights, dict(metadata, fitted_utc="repeat")) == metadata
    with pytest.raises(build.EvidenceError, match="immutable"):
        build.publish_weights(folder, weights, dict(metadata, phase="unexpected"))
    assert ranker.load_ranker("validation", folder.parent) is None
    assert (
        ranker.load_ranker(
            "validation",
            folder.parent,
            allow_reconstructed=True,
            expected_sha256=pin["ranker_sha256"],
        ).manifest
        == metadata
    )
    metadata["fit_day"] = day + 3600
    build.write_json(folder / "manifest.json", metadata)
    with pytest.raises(ValueError, match="initial pin"):
        watch.frozen_validation(tmp_path)


def test_boundary_cut_before_reading_outcomes():
    day = ranker.DAYS["validation"]
    with pytest.raises(ValueError, match="decision horizon"):
        build.publish(None, "validation", None, {day - 4 * 3600: []}, None)
    assert validation.FIRST_ISSUE == day - 7 * 86400
    assert validation.LAST_ISSUE + 7200 < day - 7200
    assert validation.LAST_ISSUE + 3 * 3600 == day - 7200


def test_data_gaps_scoped_to_training_dependency(tmp_path):
    wiki = validation.archive
    cert = {
        "status": "verified_with_gaps",
        "physical_item_rows_verified": True,
        "violation_count": 0,
        "archive": str(tmp_path),
        "official_endpoint": wiki.SOURCE,
        "first": wiki.FIRST,
        "end_exclusive": wiki.END,
        "terminal_starts": wiki.TOTAL,
        "pending": 0,
        "gaps_closed_open": [
            {"first": wiki.FIRST, "end_exclusive": validation.FIVE_START, "kind": "malformed"},
            {"first": validation.FIVE_START, "end_exclusive": wiki.END, "kind": "empty"},
        ],
    }
    validation.verify_dependency(cert, tmp_path)
    for kind in ("pending", "unavailable", "malformed"):
        cert["gaps_closed_open"][1]["kind"] = kind
        with pytest.raises(ValueError, match="unavailable or malformed"):
            validation.verify_dependency(cert, tmp_path)
    cert["status"] = "in_progress"
    with pytest.raises(ValueError, match="independent receipt"):
        validation.verify_dependency(cert, tmp_path)


def test_copy_keeps_empty_receipts_and_reports_later_acquisition(tmp_path):
    start = validation.FIRST_ISSUE
    physical = ranker.DAYS["sealed"] + 123
    with closing(validation.create_market(tmp_path / "dest.db")) as con:
        with closing(validation.create_market(tmp_path / "for-copy.db")) as source, source:
            source.executemany(
                "INSERT INTO fetch_log VALUES('5m',?,?,200,?,0)",
                [(start, physical, 1), (start + 300, physical, 0)],
            )
            source.execute("INSERT INTO bucket_5m VALUES(?,?,10.0,2,NULL,0)", (start, 33))
        con.execute("ATTACH DATABASE ? AS src", (str(tmp_path / "for-copy.db"),))
        report = validation.copy_period(con, "5m", start, start + 600, 315)
        assert report["empty"] == 1 and report["item_observations"] == 1
        assert report["last_actual_acquisition_utc"] == build.utc(physical)
        assert con.execute("SELECT ts,fetched_at FROM fetch_log ORDER BY ts").fetchall() == [
            (start, start + 315),
            (start + 300, start + 615),
        ]
        with pytest.raises(ValueError, match="incomplete"):
            validation.copy_period(con, "5m", start + 600, start + 900, 315)


def test_transient_reader_error_remains_retryable(tmp_path, monkeypatch):
    root = tmp_path / "r35"

    def locked(_):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(watch, "progress", locked)
    with pytest.raises(sqlite3.OperationalError):
        watch.watch(root, tmp_path / "history", poll=0)
    assert not (root / "ranker-refit/final.json").exists()
    assert json.loads((root / "ranker-refit/status.json").read_bytes())["status"] == "retrying_io"


def test_verified_rejection_reported_once_to_both_owners(tmp_path, monkeypatch):
    root = tmp_path / "r35"
    evidence = root / "five-minute-audit"
    evidence.mkdir(parents=True)
    build.write_json(
        evidence / "coverage.json",
        {
            "status": "failed",
            "violations": ["bad receipt"],
            "archive": str((tmp_path / "history").resolve()),
            "official_endpoint": watch.archive.SOURCE,
            "journal_state": {
                "first": watch.archive.FIRST,
                "end_exclusive": watch.archive.END,
                "next_ts": watch.archive.END,
            },
        },
    )
    monkeypatch.setattr(watch, "progress", lambda _: {"remaining": 0})
    for _ in range(2):
        watch.watch(root, tmp_path / "history", poll=0)
    final = json.loads((root / "ranker-refit/final.json").read_bytes())
    assert final["status"] == "rejected_on_evidence"
    assert "bad receipt" in final["reason"]
    for path in (root / "FOR_CLAUDE.md", root / "ranker-refit/HANDOFF-ML-RANKER.md"):
        assert path.read_text().count("<!-- r35-ranker-refit-validation-") == 1


@pytest.mark.parametrize("kind", ["retryable", "legacy_locked", "wrong_archive", "partial"])
def test_upstream_technical_or_stale_receipt_keeps_fit_available(tmp_path, monkeypatch, kind):
    root = tmp_path / "r35"
    evidence = root / "five-minute-audit"
    evidence.mkdir(parents=True)
    directory = tmp_path / "history"
    archive = watch.archive
    receipt = {
        "status": "failed",
        "violations": ["bad receipt"],
        "archive": str(directory),
        "official_endpoint": archive.SOURCE,
        "journal_state": {
            "first": archive.FIRST,
            "end_exclusive": archive.END,
            "next_ts": archive.END,
        },
    }
    if kind == "retryable":
        receipt.update(status="retryable_error", error="database is locked")
    elif kind == "legacy_locked":
        receipt = {
            "status": "failed",
            "archive": str(directory),
            "violations": ["database is locked"],
        }
    elif kind == "wrong_archive":
        receipt["archive"] = str(tmp_path / "other")
    else:
        receipt["journal_state"]["next_ts"] -= 300
    build.write_json(evidence / "coverage.json", receipt)
    monkeypatch.setattr(watch, "progress", lambda _: {"remaining": 0})

    def stop_after_poll(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(watch.time, "sleep", stop_after_poll)
    with pytest.raises(KeyboardInterrupt):
        watch.watch(root, directory, poll=0)
    assert not (root / "ranker-refit/final.json").exists()
    status = json.loads((root / "ranker-refit/status.json").read_bytes())
    assert status["status"] == "waiting_for_verified_archive"
    assert status["last_audit_status"] == receipt["status"]


def test_completed_v1_audit_is_readable(tmp_path):
    a = watch.archive
    receipt = {
        "status": "verified",
        "archive": str(tmp_path),
        "official_endpoint": a.SOURCE,
        "terminal_starts": a.TOTAL,
        "pending": 0,
        "next_ts": a.END,
        "first": a.FIRST,
        "end_exclusive": a.END,
    }
    assert watch.terminal_audit(receipt, tmp_path)


def test_validation_tape_scores_one_clock_at_a_time_with_full_receipt_parity(tmp_path, monkeypatch):
    market = tmp_path / "training.db"
    first = validation.LAST_ISSUE - 3600
    second = first + 3600
    with closing(validation.create_market(market)) as con, con:
        for t in range(first - 3900, second + 7200, 300):
            if t == first + 300:
                continue  # missing global interval
            con.execute("INSERT INTO fetch_log VALUES('5m',?,?,200,2,0)", (t, t + 315))
            for item_id in (101, 102):
                con.execute(
                    "INSERT INTO bucket_5m VALUES(?,?,?,420,?,100)",
                    (t, item_id, 110.5 + item_id, 99.5 + item_id),
                )

    def order(i):
        return {"item_id": i, "bid": 100 + i, "ask": 110 + i, "qty": 200}

    menus = {first: [order(102), order(103)], second: [order(101), order(102)]}
    real = validation.replay.ExecutionTape
    full = real(market, menus)
    loads = []

    class ObservedTape(real):
        def __init__(self, market, group):
            loads.append(list(group))
            super().__init__(market, group)

    monkeypatch.setattr(validation.replay, "ExecutionTape", ObservedTape)
    bounded = validation.ValidationTape(market, menus)
    for cutoff in (first + 315, validation.CUT):
        known = full.known(cutoff)
        assert bounded.known(cutoff) == known
        for t, menu in menus.items():
            params = (t, menu, validation.replay.SCENARIOS[0], known, cutoff)
            assert bounded.outcomes(*params) == full.outcomes(*params)
    assert loads == [[first], [first], [second]] * 2
