"""The web server initializes private storage before starting its single public writer."""

import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from ge_advisor import db, fill_record, ge_events, ingest
from ge_advisor.config import Config
from ge_advisor.web.app import create_app


def test_lifespan_separates_log_rebuild_ingest_and_account_mutations(tmp_path, monkeypatch):
    cfg = Config(db_path=tmp_path / "market.db")
    stages = []
    refresh = ge_events.refresh

    def rebuild(conn, now):
        assert conn.execute("PRAGMA main.application_id").fetchone()[0] == db.ACCOUNT_ID
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM market.items")
        conn.rollback()
        stages.append("account")
        return refresh(conn, now=now)

    def start(ing):
        assert ing.conn.execute("PRAGMA main.application_id").fetchone()[0] == db.MARKET_ID
        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            ing.conn.execute("SELECT * FROM watchlist")
        db.upsert_items(ing.conn, [(1, "Fixture", False, 20, None, None, None)], 1)
        stages.append("market")
        return []

    monkeypatch.setattr(ge_events, "refresh", rebuild)
    monkeypatch.setattr(ingest, "start", start)
    with TestClient(create_app(cfg)) as client:
        assert (
            client.post("/watchlist/1", data={"action": "add"}, follow_redirects=False).status_code
            == 303
        )
        with closing(db.account_connection(cfg)) as conn:
            assert conn.execute("SELECT item_id FROM watchlist").fetchone()[0] == 1
    assert stages == ["account", "market"]


def test_removing_the_private_store_cannot_create_empty_history_or_start_ingest(
    tmp_path, monkeypatch
):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    db.account_path(cfg).rename(tmp_path / "preserved.db")

    def unexpected(ing):
        pytest.fail("ingest started with the private store missing")

    monkeypatch.setattr(ingest, "start", unexpected)
    with pytest.raises((ValueError, sqlite3.OperationalError)), TestClient(create_app(cfg)):
        pass
    assert not db.account_path(cfg).exists()


def test_fill_record_cache_does_not_cross_two_account_paths_on_one_market(tmp_path, monkeypatch):
    cfg = Config(db_path=tmp_path / "market.db", accounts_dir=tmp_path / "first")
    db.initialize_storage(cfg)
    other = replace(cfg, accounts_dir=tmp_path / "second")
    db.initialize_storage(replace(other, db_path=tmp_path / "fixture-market.db"))
    monkeypatch.setattr(fill_record, "_cached", None)
    # Identical clocks and empty event cursors would hit the same result if keyed by market.
    with (
        closing(db.account_connection(cfg)) as first,
        closing(db.account_connection(other)) as second,
    ):
        a = fill_record.load(first, 900, cfg)
        assert fill_record.load(first, 900, cfg) is a
        assert fill_record.load(second, 900, other) is not a
