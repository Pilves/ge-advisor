"""The bounded archive reads completed split public backups and writes only its own records."""

import errno
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

import pytest

from ge_advisor import db
from ml import native_vintages as archive
from ml.snapshots import open_snapshot

T = archive.FIRST_ISSUE


def folder(state, stamp, tail="abcd1234"):
    name = datetime.fromtimestamp(stamp, UTC).strftime("%Y%m%dT%H%M%SZ-") + tail
    return state / "backups" / name


def market(state, stamp, *, complete=True, bar=None):
    src = folder(state, stamp)
    dest = src / "set"
    dest.mkdir(parents=True)
    path = dest / "market.db"
    with closing(sqlite3.connect(path)) as c:
        c.execute(f"PRAGMA application_id={db.MARKET_ID}")
        db.migrate(c)
        db.upsert_items(c, [(101, "test", 1, 50, None, None, None)], stamp - 1)
        db.upsert_latest(c, [(101, 91, stamp - 2, 90, stamp - 3)], stamp - 1)
        ts = stamp // 300 * 300 - 300 if bar is None else bar
        db.upsert_buckets(c, "5m", ts, [(101, 91, 1, 90, 1)], fetched_at=ts + 300)
    if complete:
        publish(src)
    # Decoys intentionally have invalid contents. Hashing/verifying either would fail.
    (dest / "registry.db").write_bytes(b"unread")
    return src


def publish(src):
    sha = hashlib.sha256((src / "set/market.db").read_bytes()).hexdigest()
    (src / "set/backup.json").write_text(
        json.dumps({"version": 2, "sha256": {"market.db": sha, "registry.db": "unused"}})
    )
    return sha


@pytest.fixture
def dirs(tmp_path):
    state, root = tmp_path / "state", tmp_path / "ml"
    (state / "backups").mkdir(parents=True)
    root.mkdir()
    return state, root


def test_completion_gating_promotion_old_vintages_and_idempotent_source(dirs):
    state, root = dirs
    first = market(state, T - 900)
    second = market(state, T - 420, complete=False)
    a = archive.scan(state, root, clock=lambda: T - 400)
    assert a["archived_releases"] == 1
    assert (root / "daily/2026-11-19/full.db").samefile(first / "set/market.db")
    old_hash = archive.file_hash(first / "set/market.db")
    sha = publish(second)
    (state / "previous.json").write_text(
        json.dumps(
            {"backup": str(second), "rev": "a" * 40, "target": "b" * 40, "storage": "ignored"}
        )
    )
    result = archive.scan(state, root, clock=lambda: T - 300)
    assert result["archived_releases"] == 2
    r1, r2 = (root / "releases" / s.name for s in (first, second))
    assert not (r1 / "full.db").exists() and (r2 / "full.db").samefile(second / "set/market.db")
    assert archive.file_hash(first / "set/market.db") == old_hash
    rec = json.loads((r2 / "source.json").read_text())
    assert rec["source_market_sha256"] == sha and rec["pre_release_revision"] == "a" * 40
    assert rec["intended_next_revision"] == "b" * 40 and "storage" not in rec
    with open_snapshot(r1 / "market.db", market_only=True) as c:
        assert c.execute("SELECT item_id,buy_limit FROM items").fetchone()[:] == (101, 50)
        assert c.execute("SELECT fetched_at FROM latest").fetchone()[0] == T - 901
        assert not c.execute("SELECT 1 FROM bucket_5m").fetchone()
    second_scan = archive.scan(state, root, clock=lambda: T)
    assert second_scan["elapsed_issue_coverage"][0]["status"] == "preissue_source_available"
    assert json.loads((r2 / "source.json").read_text()) == rec
    assert not (r1 / "full.db").exists()


def test_cross_filesystem_fallback_copies_then_preserves_digest_and_provenance(dirs, monkeypatch):
    state, root = dirs
    src = market(state, T - 1000)

    def different_device(*args, **kwargs):
        raise OSError(errno.EXDEV, "cross-device link")

    monkeypatch.setattr(os, "link", different_device)
    archive.scan(state, root, clock=lambda: T - 60)
    full = root / "daily/2026-11-19/full.db"
    assert not full.samefile(src / "set/market.db")
    assert archive.file_hash(full) == archive.file_hash(src / "set/market.db")
    assert (
        archive.scan(state, root, clock=lambda: T)["elapsed_issue_coverage"][0]["status"]
        == "stale_preissue_source"
    )


def test_archive_discovered_after_issue_is_reconstruction_and_final_day_expires(dirs):
    state, root = dirs
    market(state, T - 420)
    ignored = market(state, archive.STOP + 60)
    r = archive.scan(state, root, clock=lambda: T + 1)
    assert r["elapsed_issue_coverage"] == [
        {"issue": T, "status": "no_preissue_archive", "release": None}
    ]
    final = market(state, archive.STOP - 60)
    archive.scan(state, root, clock=lambda: archive.STOP - 1)
    done = archive.scan(state, root, clock=lambda: archive.STOP + 60)
    assert len(done["elapsed_issue_coverage"]) == 168
    assert (root / "daily/2026-11-27/full.db").samefile(final / "set/market.db")
    assert not (root / "releases" / ignored.name).exists()


def test_corrupt_public_hash_or_nonmarket_file_is_never_published(dirs):
    state, root = dirs
    src = market(state, T - 900)
    marker = src / "set/backup.json"
    marker.write_text(json.dumps({"version": 2, "sha256": {"market.db": "c" * 64}}))
    assert "digest" in archive.scan(state, root, clock=lambda: T)["failed_releases"][src.name]
    assert not (root / "releases" / src.name).exists()
    with closing(sqlite3.connect(src / "set/market.db")) as c:
        c.execute("PRAGMA application_id=0")
    publish(src)
    assert "split public" in archive.scan(state, root, clock=lambda: T)["failed_releases"][src.name]


def test_rotation_ambiguity_and_daily_storage_cap_are_explicit(dirs, monkeypatch):
    state, root = dirs
    first = market(state, T - 3600)
    archive.scan(state, root, clock=lambda: T - 3590)
    first.rename(first.with_name("older-release-outside-retention"))
    for offset in (-3000, -2400, -1800):
        market(state, T + offset)
    out = archive.scan(state, root, clock=lambda: T - 1700)
    assert len(out["unverified_rotation_gaps"]) == 1
    assert (
        archive.scan(state, root, clock=lambda: T - 1600)["unverified_rotation_gaps"]
        == out["unverified_rotation_gaps"]
    )
    monkeypatch.setattr(archive, "PER_DAY_LIMIT", 4)
    market(state, T - 1200)
    assert "bound" in next(
        iter(archive.scan(state, root, clock=lambda: T)["failed_releases"].values())
    )


def test_digest_change_during_capture_does_not_publish_a_mixed_set(dirs, monkeypatch):
    state, root = dirs
    src = market(state, T - 500)
    original_hash = archive.file_hash

    def changed_after_pin(path):
        result = original_hash(path)
        if path.name == "full.db":
            marker = src / "set/backup.json"
            marker.write_text(json.dumps({"version": 2, "sha256": {"market.db": "b" * 64}}))
        return result

    monkeypatch.setattr(archive, "file_hash", changed_after_pin)
    out = archive.scan(state, root, clock=lambda: T)
    assert "changed" in out["failed_releases"][src.name]
    assert not (root / "releases" / src.name).exists()


def test_metadata_equality_deduplicates_compact_bytes_after_a_new_market_release(dirs):
    state, root = dirs
    first = market(state, T - 900)
    second = folder(state, T - 420)
    (second / "set").mkdir(parents=True)
    # Two different release captures can share a catalogue/tick vintage.
    import shutil

    shutil.copyfile(first / "set/market.db", second / "set/market.db")
    with closing(sqlite3.connect(second / "set/market.db")) as c:
        db.upsert_buckets(c, "5m", T - 600, [(101, 100, 1, 98, 1)], fetched_at=T - 200)
    publish(second)
    archive.scan(state, root, clock=lambda: T + 10)
    assert (root / "releases" / first.name / "market.db").samefile(
        root / "releases" / second.name / "market.db"
    )
    assert (root / "daily/2026-11-19/full.db").samefile(second / "set/market.db")


def test_market_marker_with_mixed_schema_rejected_before_any_archive(dirs):
    state, root = dirs
    src = market(state, T - 500)
    with closing(sqlite3.connect(src / "set/market.db")) as c:
        c.execute("CREATE TABLE extra_table(field)")
    publish(src)
    assert (
        "Invalid market backup"
        in archive.scan(state, root, clock=lambda: T)["failed_releases"][src.name]
    )
    assert not (root / "releases" / src.name).exists()


def test_export_crossing_final_deadline_remains_unpublished(dirs):
    state, root = dirs
    src = market(state, archive.STOP - 120)
    times = iter([archive.STOP - 1, archive.STOP - 1, archive.STOP])
    result = archive.scan(state, root, clock=lambda: next(times))
    assert "expired" in result["failed_releases"][src.name]
    assert not (root / "releases" / src.name).exists()


def test_second_cli_refuses_existing_lock_without_reading_any_sources(dirs, monkeypatch):
    import fcntl
    import sys

    state, root = dirs
    monkeypatch.setattr(archive, "STATE", state)
    monkeypatch.setattr(archive, "ROOT", root)
    monkeypatch.setattr(sys, "argv", ["native_vintages", "--once"])
    old_mask = os.umask(0o077)
    try:
        with (root / "watch.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with pytest.raises(SystemExit) as stopped:
                archive.main()
        assert stopped.value.code == 2 and not (root / "coverage.json").exists()
    finally:
        os.umask(old_mask)


def final_bars(src, *, fetch_delay=15, hourly=True, suspect=False):
    e = archive.FINAL_EXIT
    with closing(sqlite3.connect(src / "set/market.db")) as c:
        if suspect:
            for ts in range(e - (archive.TRAILING_N + 1) * 300, e - 300, 300):
                db.record_fetch(c, "5m", ts, ts + 315, 200, 100)
        db.upsert_buckets(c, "5m", e - 300, [(101, 91, 1, 90, 1)], fetched_at=e + fetch_delay)
        if hourly:
            db.upsert_buckets(c, "1h", e - 3600, [(101, 91, 1, 90, 1)], fetched_at=e)
    publish(src)


def test_ordinary_retained_checkpoint_finishes_immediately_when_eligible(dirs):
    state, root = dirs
    src = market(state, archive.FINAL_EXIT + 30)
    final_bars(src)
    archive.scan(state, root, clock=lambda: archive.STOP - 30)
    src.rename(src.with_name("release-pruned"))
    r = archive.scan(state, root, clock=lambda: archive.STOP)
    assert r["terminal_outcome"]["status"] == "ready"
    assert r["archived_releases"] == 1 and len(r["elapsed_issue_coverage"]) == 168
    info = json.loads((root / "outcome/source.json").read_text())
    assert info["accepted_bars"]["5m"] == {
        "ts": archive.FINAL_EXIT - 300,
        "fetched_at": archive.FINAL_EXIT + 15,
    }
    assert (root / "outcome/full.db").samefile(root / "daily/2026-11-27/full.db")


def test_grace_rejects_early_or_suspect_prices_and_takes_first_suitable_outcome_only(dirs):
    state, root = dirs
    old = market(state, archive.STOP - 30, bar=archive.FINAL_EXIT - 300)
    final_bars(old, fetch_delay=14)
    archive.scan(state, root, clock=lambda: archive.STOP - 10)
    assert (
        archive.scan(state, root, clock=lambda: archive.STOP)["terminal_outcome"]["status"]
        == "awaiting_outcome_backup"
    )
    for i, kw in enumerate(({"hourly": False}, {"suspect": True})):
        wrong = market(state, archive.STOP + (i + 1) * 100, bar=archive.FINAL_EXIT - 300)
        final_bars(wrong, **kw)
    s = archive.scan(state, root, clock=lambda: archive.STOP + 250)
    assert (
        s["terminal_outcome"]["status"] == "awaiting_outcome_backup" and s["archived_releases"] == 1
    )
    good = market(state, archive.STOP + 3600)
    final_bars(good)
    later = market(state, archive.STOP + 7200)
    final_bars(later)
    result = archive.scan(state, root, clock=lambda: archive.STOP + 7300)
    assert result["terminal_outcome"]["status"] == "ready"
    assert result["archived_releases"] == 1 and len(result["elapsed_issue_coverage"]) == 168
    assert (
        not (root / "releases" / good.name).exists()
        and not (root / "releases" / later.name).exists()
    )
    assert (root / "outcome/full.db").samefile(good / "set/market.db")
    assert (
        archive.scan(state, root, clock=lambda: archive.GRACE_END)["terminal_outcome"]["status"]
        == "ready"
    )


def test_missing_final_outcomes_expire_without_archiving_new_release(dirs):
    state, root = dirs
    future = market(state, archive.GRACE_END + 1)
    final_bars(future)
    assert (
        archive.scan(state, root, clock=lambda: archive.GRACE_END - 1)["terminal_outcome"]["status"]
        == "awaiting_outcome_backup"
    )
    done = archive.scan(state, root, clock=lambda: archive.GRACE_END)
    assert done["terminal_outcome"]["status"] == "missing_at_expiry"
    assert not (root / "outcome").exists() and len(done["elapsed_issue_coverage"]) == 168
