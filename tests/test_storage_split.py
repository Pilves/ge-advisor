import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from test_event_ledger import flip
from test_ge_events import NOW, batch
from test_offer_ledger import feed

from ge_advisor import bridge_views, db, event_ledger, ge_events, offer_ledger, storage_split
from ge_advisor.config import Config, load_config


def seed(cfg):
    with closing(db.connect(cfg.db_path)) as source, source:
        assert db.migrate(source) == 35
        source.execute("INSERT INTO cash_events(ts,kind,amount) VALUES(1,'opening',123)")
        source.execute("INSERT INTO settings VALUES('one','2')")
        source.execute("INSERT INTO items(item_id,name,members,updated_at) VALUES(42,'test',0,8)")
        source.execute(
            "INSERT INTO ge_bridge_events(event_id,t_ms,type,body,received_at) "
            "VALUES(1,1000,'start','{}',1)"
        )
        source.execute(
            "INSERT INTO event_offer_links(offer_id,linked_at,status,shadow_a8,shadow_a8_version,"
            "shadow_fill5,shadow_fill5_version) VALUES(1,1,'none',9,'a',0.2,'b')"
        )


def journal(cfg):
    return json.loads(cfg.db_path.with_name(cfg.db_path.name + ".split.json").read_text())


@pytest.mark.parametrize("split", [True, False])
def test_upgrade_revalues_existing_bond_trips_without_rebuilding_the_account(
    tmp_path, split, monkeypatch
):
    cfg = Config(db_path=tmp_path / "market.db")
    if split:
        db.initialize_storage(cfg)
    with closing(db.account_connection(cfg) if split else db.connect(cfg.db_path)) as conn:
        if not split:
            db.migrate(conn)
        item = 13190
        # Version 5 recorded both round trips at the gross GE spread.
        with monkeypatch.context() as patch:
            patch.setattr(event_ledger, "resale_supported", lambda item_id: None)
            patch.setattr(offer_ledger, "resale_supported", lambda item_id: None)
            ge_events.save(
                conn,
                batch(
                    flip(
                        item=item, qty=1, buy_price=1000, buy_gp=1000, sell_price=1100, sell_gp=1100
                    )
                ),
                NOW,
            )
            feed(
                conn,
                (0, {}),
                (60, {0: ("BOUGHT", item, 1000, 1, 1, 1000)}),
                (120, {}),
                (180, {1: ("SOLD", item, 1100, 1, 1, 1100)}),
            )
        with conn:
            conn.execute("ALTER TABLE recommendation_exposures DROP COLUMN forecast_json")
            conn.execute("ALTER TABLE event_offer_links DROP COLUMN forecast_json")
            conn.execute("UPDATE event_ledger_state SET version=5")
            conn.execute("PRAGMA user_version=6" if split else "PRAGMA user_version=33")
        state = conn.execute(
            "SELECT last_event_id, last_t_ms, state_json FROM event_ledger_state"
        ).fetchone()
        db.migrate(conn)
        assert tuple(
            conn.execute("SELECT cost_gp,gross_gp,tax_gp,profit_gp FROM event_trips").fetchone()
        ) == (1000, 1100, 0, None)
        assert tuple(
            conn.execute(
                "SELECT buy_cost_gp, sell_gross_gp, realised_profit_gp, min_after_tax_profit_gp "
                "FROM offer_fill_pairs"
            ).fetchone()
        ) == (1000, 1100, 100, 100)
        # Immutable snapshot records retain the original number. Both projections classify
        # this historical pair as unpriced even before the next complete event stream.
        assert offer_ledger.summary(conn)["unpriced_pairs"] == 1
        assert offer_ledger.summary(conn)["realised_profit_gp"] == 0
        # A reader that cannot vouch for the event feed falls back to the immutable pairs.
        conn.execute("UPDATE ge_bridge_event_cursor SET covered_to = NULL")
        assert not ge_events.active(conn)
        report = bridge_views.flip_profit(conn, now=NOW, tz="UTC")
        assert report["today"]["profit_gp"] == 0
        assert report["today"]["unpriced_units"] == 1
        after = conn.execute(
            "SELECT version,last_event_id,last_t_ms,state_json FROM event_ledger_state"
        ).fetchone()
        assert tuple(after) == (6, *state)


def assert_pair(cfg):
    with (
        closing(db.account_connection(cfg)) as account,
        closing(db.market_connection(cfg)) as market,
    ):
        assert db._objects(market, "main") == db.MARKET_TABLES
        assert len(db._objects(account, "main")) == 24
        assert db.pending_migrations(market) == db.pending_migrations(account) == []
        assert market.execute("PRAGMA user_version").fetchone()[0] == 1
        assert account.execute("PRAGMA user_version").fetchone()[0] == 8
        assert account.execute("SELECT name FROM items").fetchone()[0] == "test"
        assert account.execute("SELECT value_json FROM settings").fetchone()[0] == "2"
        assert tuple(
            account.execute(
                "SELECT shadow_a8,shadow_a8_version,shadow_fill5,shadow_fill5_version "
                "FROM event_offer_links"
            ).fetchone()
        ) == (9, "a", 0.2, "b")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            account.execute("UPDATE items SET name='wrong'")
        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            market.execute("SELECT * FROM settings")
        assert not account.execute("PRAGMA foreign_key_check").fetchall()


def test_convert_reopen_rollback_and_custom_directory(tmp_path):
    cfg = load_config(
        {"GE_DB_PATH": str(tmp_path / "db"), "GE_ACCOUNTS_DIR": str(tmp_path / "private")}
    )
    seed(cfg)
    inode = cfg.db_path.stat().st_ino
    db.initialize_storage(cfg)
    assert db.account_path(cfg) == tmp_path / "private/default.db"
    assert cfg.db_path.stat().st_ino == inode
    assert_pair(cfg)
    state = journal(cfg)
    assert state["phase"] == "complete"
    assert storage_split._file_digest(Path(state["rollback"])) == state["rollback_sha256"]
    with closing(db._open_file(Path(state["rollback"]), "ro")) as old:
        assert old.execute("PRAGMA user_version").fetchone()[0] == 35
        assert old.execute("SELECT amount FROM cash_events").fetchone()[0] == 123
        assert old.execute("SELECT shadow_a8 FROM event_offer_links").fetchone()[0] == 9
    account_inode = db.account_path(cfg).stat().st_ino
    db.initialize_storage(cfg)
    assert cfg.db_path.stat().st_ino == inode
    assert db.account_path(cfg).stat().st_ino == account_inode
    assert journal(cfg) == state
    assert_pair(cfg)


def test_a_combined_database_from_before_a_later_account_table_still_converts(tmp_path):
    # Version 31 predates shown_sells and cash_series (combined 0032, 0033): the split migrates it
    # first, then copies.
    cfg = load_config({"GE_DB_PATH": str(tmp_path / "db")})
    with closing(db.connect(cfg.db_path)) as source, source:
        for number, entry in db._pending(source):
            if number <= 31:
                source.executescript(entry.read_text())
                source.execute(f"PRAGMA user_version={number}")
        source.execute("INSERT INTO settings VALUES('one','2')")
        source.execute("INSERT INTO items(item_id,name,members,updated_at) VALUES(42,'test',0,8)")
    with closing(db._open_file(cfg.db_path, "ro")) as old:
        assert not {"shown_sells", "cash_series"} & db._objects(old, "main")
    db.initialize_storage(cfg)
    with closing(db.account_connection(cfg)) as account:
        assert account.execute("PRAGMA user_version").fetchone()[0] == 8
        assert account.execute("SELECT count(*) FROM shown_sells").fetchone()[0] == 0
        assert account.execute("SELECT count(*) FROM cash_series").fetchone()[0] == 0
        assert account.execute("SELECT value_json FROM settings").fetchone()[0] == "2"


@pytest.mark.parametrize(
    "point",
    [
        "rollback verified",
        "account verified",
        "market ready to commit",
        "market committed",
        "account published",
    ],
)
def test_resume_after_process_death(tmp_path, point):
    cfg = Config(db_path=tmp_path / "legacy.db")
    seed(cfg)
    script = """
import os, sys
from pathlib import Path
from ge_advisor import db, storage_split
from ge_advisor.config import Config
storage_split._stage = lambda name: os._exit(91) if name == sys.argv[2] else None
db.initialize_storage(Config(db_path=Path(sys.argv[1])))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(cfg.db_path), point],
        env=os.environ | {"PYTHONPATH": str(Path(__file__).parents[1] / "src")},
        check=False,
    )
    assert result.returncode == 91
    if point in {"rollback verified", "account verified", "market ready to commit"}:
        # A previous image can still make a trade. Recovery must copy that newer state too.
        with closing(db.connect(cfg.db_path)) as legacy, legacy:
            assert legacy.execute("SELECT amount FROM cash_events").fetchone()[0] == 123
            legacy.execute("INSERT INTO settings VALUES('during-rollback','3')")
    db.initialize_storage(cfg)
    assert_pair(cfg)
    if point in {"rollback verified", "account verified", "market ready to commit"}:
        with closing(db.account_connection(cfg)) as account:
            assert (
                account.execute(
                    "SELECT value_json FROM settings WHERE key='during-rollback'"
                ).fetchone()[0]
                == "3"
            )


def test_guard_and_independent_readonly_market(tmp_path):
    cfg = Config(db_path=tmp_path / "m.db")
    db.initialize_storage(cfg)
    with closing(db.account_connection(cfg)) as account:
        account.execute("CREATE TEMP VIEW items AS SELECT 1")
        with pytest.raises(ValueError, match="shadowed"):
            db.check_layout(account)
    with closing(db._open_file(db.account_path(cfg))) as private, private:
        private.execute("CREATE TABLE ItEmS (x)")
    with pytest.raises(ValueError, match="shadowed"):
        db.account_connection(cfg)
    with closing(db.market_connection(cfg, readonly=True)) as market:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            market.execute("DELETE FROM poll_state")


def test_unknown_table_or_failed_verification_preserves_legacy(tmp_path, monkeypatch):
    cfg = Config(db_path=tmp_path / "legacy.db")
    seed(cfg)
    with closing(db.connect(cfg.db_path)) as source:
        source.execute("CREATE TABLE important_data(id INTEGER PRIMARY KEY)")
    with pytest.raises(ValueError, match="inventory"):
        db.initialize_storage(cfg)
    with closing(db.connect(cfg.db_path)) as source:
        assert source.execute("SELECT count(*) FROM cash_events").fetchone()[0] == 1
        source.execute("DROP TABLE important_data")
    original = storage_split._content

    def corrupt(conn, table, cols):
        count, digest = original(conn, table, cols)
        filenames = [row[2] for row in conn.execute("PRAGMA database_list")]
        if table == "settings" and ".split-account-" in filenames[0]:
            return count, digest + "x"
        return count, digest

    monkeypatch.setattr(storage_split, "_content", corrupt)
    with pytest.raises(ValueError, match="content verification"):
        db.initialize_storage(cfg)
    with closing(db.connect(cfg.db_path)) as source:
        assert source.execute("SELECT count(*) FROM cash_events").fetchone()[0] == 1
    assert not db.account_path(cfg).exists()


def test_two_private_files_share_market_and_isolate_mutations(tmp_path):
    first = Config(db_path=tmp_path / "market.db", accounts_dir=tmp_path / "private-1")
    second = Config(db_path=first.db_path, accounts_dir=tmp_path / "private-2")
    db.initialize_storage(first)
    db.account_path(second).parent.mkdir()
    with (
        closing(db._open_file(db.account_path(first), "ro")) as src,
        closing(db._open_file(db.account_path(second), "rwc")) as dst,
    ):
        src.backup(dst)
    with closing(db.market_connection(first)) as market, market:
        market.execute("INSERT INTO items(item_id,name,members,updated_at) VALUES(1,'shared',0,1)")
    with closing(db.account_connection(first)) as a, closing(db.account_connection(second)) as b:
        with a:
            a.execute("INSERT INTO settings VALUES('private','one')")
        assert b.execute("SELECT value_json FROM settings").fetchone() is None
        with b:
            b.execute("INSERT INTO settings VALUES('private','two')")
        assert a.execute("SELECT value_json FROM settings").fetchone()[0] == "one"
        assert b.execute("SELECT value_json FROM settings").fetchone()[0] == "two"
        assert (
            a.execute("SELECT name FROM items").fetchone()[0]
            == b.execute("SELECT name FROM items").fetchone()[0]
            == "shared"
        )


@pytest.mark.parametrize("dirty_sidecar", [False, True])
def test_resume_rechecks_verified_link_before_marking_complete(
    tmp_path, monkeypatch, dirty_sidecar
):
    cfg = Config(db_path=tmp_path / "legacy.db")
    seed(cfg)

    def interrupt(stage):
        if stage == "account published":
            raise InterruptedError(stage)

    with monkeypatch.context() as patch:
        patch.setattr(storage_split, "_stage", interrupt)
        with pytest.raises(InterruptedError):
            db.initialize_storage(cfg)
    target = db.account_path(cfg)
    state = journal(cfg)
    assert target.samefile(state["candidate"]) and state["phase"] == "verified"
    if dirty_sidecar:
        Path(str(target) + "-wal").write_bytes(b"incomplete write")
    else:
        with closing(db._open_file(target)) as conn, conn:
            conn.execute("UPDATE settings SET value_json='changed'")
    with pytest.raises(ValueError, match="damaged"):
        db.initialize_storage(cfg)
    assert journal(cfg)["phase"] == "verified"


def test_missing_private_table_stops_startup_and_request(tmp_path):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    with closing(db._open_file(db.account_path(cfg))) as private:
        private.execute("DROP TABLE settings")
    with pytest.raises(ValueError, match="Incomplete"):
        db.account_connection(cfg)
    with pytest.raises(ValueError, match="Incomplete"):
        db.initialize_storage(cfg)


def test_secure_deletion_and_wal_checkpoint_scrub_removed_private_table_payload(
    tmp_path, monkeypatch
):
    cfg = Config(db_path=tmp_path / "market.db")
    seed(cfg)
    marker = "synthetic-private-content-for-cutover-proof"
    with closing(db.connect(cfg.db_path)) as source:
        source.execute("INSERT INTO settings VALUES(?, '1')", (marker,))
        source.commit()
        source.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert marker.encode() in cfg.db_path.read_bytes()
    original = db._open_file
    statements = []

    def force_insecure_default(path, mode="rw"):
        conn = original(path, mode)
        if path == cfg.db_path and mode != "ro":
            conn.execute("PRAGMA secure_delete=OFF")
            conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(db, "_open_file", force_insecure_default)
    db.initialize_storage(cfg)
    assert "PRAGMA secure_delete=ON" in statements
    assert "PRAGMA wal_checkpoint(TRUNCATE)" in statements
    assert marker.encode() not in cfg.db_path.read_bytes()
    wal = Path(str(cfg.db_path) + "-wal")
    assert not wal.exists() or marker.encode() not in wal.read_bytes()
    assert marker.encode() in Path(journal(cfg)["rollback"]).read_bytes()


def test_old_reader_delays_publication_until_checkpoint_can_finish(tmp_path, monkeypatch):
    cfg = Config(db_path=tmp_path / "market.db")
    seed(cfg)
    original = db._open_file

    def short_wait(path, mode="rw"):
        conn = original(path, mode)
        conn.execute("PRAGMA busy_timeout=50")
        return conn

    monkeypatch.setattr(db, "_open_file", short_wait)
    with closing(db._open_file(cfg.db_path, "ro")) as old:
        old.execute("BEGIN")
        old.execute("SELECT count(*) FROM settings").fetchone()
        with pytest.raises(RuntimeError, match="checkpoint is busy"):
            db.initialize_storage(cfg)
        assert not db.account_path(cfg).exists()
        assert journal(cfg)["phase"] == "verified"
    db.initialize_storage(cfg)
    assert_pair(cfg)


def test_resume_removes_only_the_remaining_temporary_hard_link(tmp_path, monkeypatch):
    cfg = Config(db_path=tmp_path / "market.db")
    seed(cfg)
    save = storage_split._save_state

    def crash_after_journal(path, state):
        save(path, state)
        if state.get("phase") == "complete":
            raise InterruptedError("journal persisted")

    with monkeypatch.context() as patch:
        patch.setattr(storage_split, "_save_state", crash_after_journal)
        with pytest.raises(InterruptedError):
            db.initialize_storage(cfg)
    candidate = Path(journal(cfg)["candidate"])
    assert candidate.samefile(db.account_path(cfg))
    db.initialize_storage(cfg)
    assert not candidate.exists()
    assert_pair(cfg)
