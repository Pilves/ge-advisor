from contextlib import closing

import pytest

from ge_advisor import db, storage_backup
from ge_advisor.config import Config


def test_backup_has_one_consistent_snapshot_across_every_account(tmp_path, monkeypatch):
    cfg = Config(db_path=tmp_path / "live/market.db")
    db.initialize_storage(cfg)
    with closing(db.market_connection(cfg)) as market, market:
        market.execute("INSERT INTO poll_state(endpoint,etag) VALUES('test','before')")
    with closing(db.account_connection(cfg)) as primary, primary:
        primary.execute("INSERT INTO settings VALUES('test','before')")
    primary_path = db.account_path(cfg)
    other_path = primary_path.with_name("other.db")
    with (
        closing(db._open_file(primary_path, "ro")) as src,
        closing(db._open_file(other_path, "rwc")) as other,
    ):
        src.backup(other)
    copy_file = storage_backup._write_copy

    def change_then_copy(reader, path):
        if path.name == "market.db":
            # The bulk copy runs after writer locks have been released, but on pinned snapshots.
            with closing(db.market_connection(cfg)) as market, market:
                market.execute("UPDATE poll_state SET etag='after'")
            for account in (primary_path, other_path):
                with closing(db._open_file(account)) as writer, writer:
                    writer.execute("UPDATE settings SET value_json='after'")
        copy_file(reader, path)

    monkeypatch.setattr(storage_backup, "_write_copy", change_then_copy)
    folder = tmp_path / "backup"
    storage_backup.backup(cfg, folder)
    storage_backup.verify(folder)
    with closing(db._open_file(folder / "market.db", "ro")) as market:
        assert market.execute("SELECT etag FROM poll_state").fetchone()[0] == "before"
    for path in (folder / "accounts/default.db", folder / "accounts/other.db"):
        with closing(db._open_file(path, "ro")) as old:
            assert old.execute("SELECT value_json FROM settings").fetchone()[0] == "before"
    with pytest.raises(FileExistsError):
        storage_backup.backup(cfg, folder)
    restored = Config(db_path=tmp_path / "restore/market.db")
    storage_backup.restore(restored, folder)
    with pytest.raises(FileExistsError):
        storage_backup.restore(restored, folder)
    db.initialize_storage(restored)
    with closing(db.account_connection(restored)) as account:
        assert account.execute("SELECT value_json FROM settings").fetchone()[0] == "before"
        assert account.execute("SELECT etag FROM poll_state").fetchone()[0] == "before"
    with closing(db._open_file(db.account_path(restored).with_name("other.db"), "ro")) as other:
        assert other.execute("SELECT value_json FROM settings").fetchone()[0] == "before"
    (folder / "accounts/other.db").unlink()
    with pytest.raises(ValueError, match="mismatch"):
        storage_backup.verify(folder)


def test_backup_open_files_stay_constant_as_visitor_accounts_grow(tmp_path):
    import os
    import resource
    import sqlite3

    from ge_advisor import accounts, storage_split

    cfg = Config(db_path=tmp_path / "live/market.db")
    db.initialize_storage(cfg)
    registry = accounts.Registry(accounts.registry_path(cfg))
    registry.initialize()
    template = tmp_path / "visitor.db"
    template.touch()
    storage_split._new_account(None, template, False)
    with closing(db._open_file(template)) as fresh:
        fresh.execute("PRAGMA journal_mode=WAL")
    visitors = db.account_path(cfg).parent / "visitors"
    stores = [f"{i:032x}" for i in range(150)]
    with closing(sqlite3.connect(registry.path)) as conn, conn:
        for store in stores:
            (visitors / store).mkdir(parents=True)
            (visitors / store / "default.db").write_bytes(template.read_bytes())
            conn.execute("INSERT INTO accounts VALUES(?,?,0)", (store, store * 2))
    # Far fewer descriptors than one per visitor store: holding them all open needs about five each.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (len(os.listdir("/proc/self/fd")) + 64, hard))
    try:
        storage_backup.backup(cfg, tmp_path / "backup")
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    storage_backup.verify(tmp_path / "backup")
    copied = {p.name for p in (tmp_path / "backup/accounts/visitors").iterdir()}
    assert copied == set(stores)


def test_restore_allows_a_market_below_an_empty_account_directory(tmp_path):
    source = Config(db_path=tmp_path / "live/market.db")
    db.initialize_storage(source)
    backup = tmp_path / "backup"
    storage_backup.backup(source, backup)
    root = tmp_path / "accounts"
    root.mkdir()
    restored = Config(db_path=root / "nested/quotes/market.db", accounts_dir=root)
    existing = root / "keep"
    existing.write_text("unchanged")
    with pytest.raises(FileExistsError):
        storage_backup.restore(restored, backup)
    assert existing.read_text() == "unchanged" and not restored.db_path.parent.exists()
    existing.unlink()
    storage_backup.restore(restored, backup)
    assert restored.db_path.is_file() and (root / "default.db").is_file()
    db.initialize_storage(restored)
    with closing(db.account_connection(restored)) as conn:
        assert conn.execute("PRAGMA market.application_id").fetchone()[0] == db.MARKET_ID
