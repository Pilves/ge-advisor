"""Offline studies identify explicit checkpointed backups and never open either file for writes."""

import sqlite3
from contextlib import closing

import pytest

from ge_advisor import db
from ge_advisor.config import Config
from ml import retest
from ml.snapshots import open_snapshot


def test_offline_studies_require_both_stores_for_private_data_and_preserve_readonly(tmp_path):
    cfg = Config(db_path=tmp_path / "market #1.db")
    db.initialize_storage(cfg)
    account = db.account_path(cfg)
    with open_snapshot(cfg.db_path, account) as c:
        for statement in ("DELETE FROM items", "DELETE FROM watchlist"):
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                c.execute(statement)
    with pytest.raises(ValueError, match="account-db"), open_snapshot(cfg.db_path):
        pass
    with pytest.raises(ValueError), open_snapshot(account, cfg.db_path):
        pass
    with pytest.raises(ValueError), open_snapshot(cfg.db_path, cfg.db_path):
        pass
    missing = tmp_path / "missing.db"
    with pytest.raises(FileNotFoundError), open_snapshot(cfg.db_path, missing):
        pass
    assert not missing.exists()
    with open_snapshot(cfg.db_path, market_only=True) as c:
        assert c.execute("SELECT count(*) FROM items").fetchone()[0] == 0
    wal = cfg.db_path.with_name(cfg.db_path.name + "-wal")
    wal.write_bytes(b"this is not a checkpointed backup")
    with pytest.raises(ValueError, match="pending WAL"), open_snapshot(cfg.db_path, account):
        pass


def test_readiness_uses_the_same_market_history_in_all_backup_formats(
    tmp_path, monkeypatch, capsys
):
    cfg = Config(db_path=tmp_path / "market.db")
    with closing(db.connect(cfg.db_path)) as c:
        db.migrate(c)
        for ts in (retest.NEW_FROM, retest.NEEDS_5M_TO):
            db.upsert_buckets(c, "5m", ts, [(1, 105, 1, 99, 1)], fetched_at=ts + 315)
    monkeypatch.setattr(retest, "HARNESS", ())
    assert retest.main([str(cfg.db_path)]) == 0
    previous = capsys.readouterr().out
    db.initialize_storage(cfg)
    for extra in ([], ["--account-db", str(db.account_path(cfg))]):
        assert retest.main([str(cfg.db_path), *extra]) == 0
        assert capsys.readouterr().out == previous
