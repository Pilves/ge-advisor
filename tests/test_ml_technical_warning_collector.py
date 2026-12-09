import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

import pytest

from ml import technical_warning_collector as c

ISSUE = 1793404800


def public_db(path, receipt=None):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA application_id=0x47454D31")
        db.execute(
            "CREATE TABLE fetch_log(endpoint TEXT,ts INTEGER,fetched_at INTEGER,"
            "n_items INTEGER,http_status INTEGER)"
        )
        if receipt is not None:
            db.execute("INSERT INTO fetch_log VALUES('1h',?,?,1,200)", (ISSUE - 7200, receipt))


def checkpoint(root, completed, receipt=None):
    root.mkdir(exist_ok=True)
    stamp = datetime.fromtimestamp(completed, UTC).strftime("market-%Y%m%dT%H%M%SZ")
    db = root / (stamp + ".db")
    public_db(db, receipt)
    marker = {
        "source_kind": "hourly_market_checkpoint",
        "market_file": db.name,
        "started_at": completed - 8,
        "archived_at": completed,
        "source_market_sha256": c.filehash(db),
        "newest_closed_nonempty_5m": completed - 600,
    }
    db.with_suffix(".json").write_text(json.dumps(marker))
    return db, marker


def ordinary(root, receipt):
    folder = root / "releases" / "release"
    folder.mkdir(parents=True)
    (root / "daily").mkdir()
    (root / "daily" / "2026-10-30").symlink_to(folder)
    db = folder / "full.db"
    public_db(db, receipt)
    mark = {
        "archived_at": ISSUE - 2400,
        "release_started_at": ISSUE - 2410,
        "release": "ordinary",
        "source_market_sha256": c.filehash(db),
    }
    (folder / "source.json").write_text(json.dumps(mark))
    return db, mark


def test_checkpoint_completes_strictly_before_selection_and_uses_hourly_freshness(tmp_path):
    now = ISSUE - 560
    archive = tmp_path / "vintages"
    old, _ = ordinary(archive, ISSUE - 3500)
    new, meta = checkpoint(tmp_path / "store", now, ISSUE - 3400)
    assert c.newest(archive, now, ISSUE, tmp_path / "store")[0] == old
    assert c.newest(archive, now + 1, ISSUE, tmp_path / "store")[0] == new
    newest, _ = checkpoint(tmp_path / "store", now + 10, None)
    assert newest.is_file()
    assert c.newest(archive, now + 11, ISSUE, tmp_path / "store")[0] == new
    assert c.probe(new, ISSUE, ISSUE - 3400) == ("receipt_not_yet_available", ISSUE - 3400)
    assert meta["archived_at"] < ISSUE


@pytest.mark.parametrize("kind", ["ordinary", "checkpoint"])
def test_pin_separate_inode_and_persists_original_availability(tmp_path, kind):
    now = ISSUE - 540
    archive = tmp_path / "vintages"
    store = tmp_path / "store"
    source, meta = (
        checkpoint(store, now - 1, ISSUE - 3500)
        if kind == "checkpoint"
        else ordinary(archive, ISSUE - 3500)
    )
    before = source.stat()
    selected = c.newest(archive, now, ISSUE, store)
    job = tmp_path / "job"
    (job / "pins").mkdir(parents=True)

    def sealer(pin, t, asof, destination):
        assert (t, asof) == (ISSUE, now)
        assert (
            pin.stat().st_ino != before.st_ino and c.filehash(pin) == meta["source_market_sha256"]
        )
        assert source.stat().st_ctime_ns == before.st_ctime_ns
        source.unlink()
        assert pin.is_file()
        return "model_completed", ""

    report = c.attempt(
        selected, ISSUE, tmp_path / "attempt-only", job, run=sealer, clock=lambda: now
    )
    assert report["archived_at"] == meta["archived_at"]
    assert report["feature_receipt"] == ISSUE - 3500
    assert report["source_sha256"] == meta["source_market_sha256"]
    if kind == "checkpoint":
        assert report["checkpoint_marker"] == meta


def test_changed_bytes_and_changed_checkpoint_marker_fail_closed(tmp_path):
    now = ISSUE - 540
    store = tmp_path / "store"
    archive = tmp_path / "empty"
    job = tmp_path / "job"
    (job / "pins").mkdir(parents=True)
    path, meta = checkpoint(store, now - 5, ISSUE - 3500)
    selected = c.newest(archive, now, ISSUE, store)
    marker = path.with_suffix(".json")
    original = marker.read_bytes()
    marker.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="provenance changed"):
        c.attempt(selected, ISSUE, tmp_path / "out", job, clock=lambda: now)
    marker.write_bytes(original)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE fetch_log SET n_items=2")
    with pytest.raises(ValueError, match="hash differs"):
        c.attempt(selected, ISSUE, tmp_path / "out", job, clock=lambda: now)
