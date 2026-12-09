import hashlib
import json
import os
from datetime import UTC, datetime

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import day_low_forward_run as runner  # noqa: E402


def publish(root, when, contents):
    root.mkdir(exist_ok=True)
    stem = datetime.fromtimestamp(when, UTC).strftime("market-%Y%m%dT%H%M%SZ")
    market = root / f"{stem}.db"
    market.write_bytes(contents)
    marker = market.with_suffix(".json")
    marker.write_text(
        json.dumps(
            {
                "source_kind": "hourly_market_checkpoint",
                "started_at": when - 1,
                "archived_at": when,
                "market_file": market.name,
                "source_market_sha256": hashlib.sha256(contents).hexdigest(),
            }
        )
    )
    return market, marker


def test_completed_source_available_before_read_clock_and_pinned_independently(
    tmp_path, monkeypatch
):
    issue = 1_800_000_000
    checkpoints = tmp_path / "checkpoints"
    job = tmp_path / "job"
    (job / "hours").mkdir(parents=True)
    market, marker = publish(checkpoints, issue - 599, b"published")
    original = marker.read_bytes()
    publish(checkpoints, issue - 100, b"future at read time")
    archive = tmp_path / "ordinary"
    observed = []
    monkeypatch.setattr(runner.time, "time_ns", lambda: (issue - 30) * 10**9)

    def sealer(staged, ts, out):
        assert ts == issue
        history = staged.parent / "source.json"
        meta = json.loads(history.read_bytes())
        assert meta["archived_at"] == issue - 599
        assert meta["checkpoint_marker_sha256"] == hashlib.sha256(original).hexdigest()
        before = staged.stat()
        assert (before.st_dev, before.st_ino) != (market.stat().st_dev, market.stat().st_ino)
        # Another consumer pins and the producer rotates while our forecast is running.
        os.link(market, tmp_path / "another-reader")
        marker.unlink()
        market.unlink()
        assert staged.stat().st_ctime_ns == before.st_ctime_ns
        assert runner.digest(staged) == meta["source_market_sha256"]
        observed.append(history.read_bytes())
        runner.seal(out, {"fixture": "timely"})

    monkeypatch.setattr(runner.day_low_watch, "forecast", sealer)
    assert runner.attempt(job, archive, issue, issue - 100, checkpoints) == "sealed"
    assert runner.attempt(job, archive, issue, issue - 99, checkpoints) == "sealed"
    [evidence] = (job / "source-receipts" / str(issue)).iterdir()
    evidence = runner.read(evidence)
    assert evidence["original_marker"].encode() == original
    assert evidence["sealer_marker"].encode() == observed[0]
    assert len(observed) == 1


def test_checkpoint_mismatch_cannot_issue_and_repeated_attempt_abstains(tmp_path, monkeypatch):
    issue = 1_800_000_000
    root = tmp_path / "job"
    (root / "hours").mkdir(parents=True)
    cp = tmp_path / "checkpoints"
    source, marker = publish(cp, issue - 90, b"before")
    source.write_bytes(b"changed")
    meta = runner.read(marker)
    calls = []

    def refuse_changed_market(staged, ts, out):
        calls.append(ts)
        if runner.digest(staged) != meta["source_market_sha256"]:
            raise ValueError("Archived source digest mismatch")
        pytest.fail("Expected the sealer to reject the staged bytes")

    monkeypatch.setattr(runner.day_low_watch, "forecast", refuse_changed_market)
    for _ in range(2):
        assert runner.attempt(root, tmp_path, issue, issue - 45, cp) == "no_fresh_supported_archive"
    assert not calls
    assert not (root / "forecasts").exists()
    assert not (root / "source-receipts").exists()
    assert (
        "digest mismatch"
        in runner.read(root / "hours" / f"{issue}.json")[meta["source_market_sha256"]]
    )


def test_daily_rollover_keeps_the_original_completed_pair(tmp_path):
    daily = tmp_path / "daily"
    daily.mkdir()
    for revision in ("earlier", "later"):
        release = tmp_path / revision
        release.mkdir()
        (release / "source.json").write_text(json.dumps({"release": revision}))
        (release / "full.db").write_text(revision)
    pointer = daily / "2026-11-18"
    pointer.symlink_to(tmp_path / "earlier")
    path, raw, _, marker = next(runner.sources(tmp_path, None, 1234))
    replacement = daily / "replacement"
    replacement.symlink_to(tmp_path / "later")
    replacement.replace(pointer)
    assert path.read_text() == "earlier"
    assert marker.read_bytes() == raw


def test_rotated_checkpoint_is_skipped_in_favor_of_a_present_pair(tmp_path):
    earlier, _ = publish(tmp_path, 100, b"earlier")
    disappeared, _ = publish(tmp_path, 200, b"later")
    disappeared.unlink()
    assert [c[0] for c in runner.market_checkpoint_feed.completed(tmp_path, 300)] == [earlier]
