"""Capture or verify a consistent offline backup set, with the online application still running."""

import argparse
import fcntl
import json
import os
import re
import shutil
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

from . import accounts, db, storage_split
from .config import Config, load_config


def _write_copy(reader: sqlite3.Connection, path: Path) -> None:
    with closing(db._open_file(path, "rwc")) as destination:
        reader.backup(destination)
        destination.execute("PRAGMA journal_mode=DELETE")
        if destination.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError(f"Backup failed SQLite quick_check for {path.name}")


def _visitors(root: Path) -> list[Path]:
    if root.is_symlink() or (root.is_dir() and any(p.is_symlink() for p in root.iterdir())):
        raise ValueError("Unrecognized visitor database layout")
    files = sorted(root.rglob("*.db"))
    for path in files:
        parts = path.relative_to(root).parts
        if (
            len(parts) != 2
            or not re.fullmatch("[0-9a-f]{32}", parts[0])
            or parts[1] != "default.db"
            or path.is_symlink()
            or path.parent.is_symlink()
        ):
            raise ValueError("Unrecognized visitor database layout")
    return files


def _writer(locks, path, app_id):
    conn = locks.enter_context(closing(db._open_file(path)))
    conn.execute("BEGIN IMMEDIATE")
    if conn.execute("PRAGMA application_id").fetchone()[0] != app_id:
        raise ValueError("Unrecognized file in active storage set")
    return conn


def backup(cfg: Config, destination: Path) -> None:
    """Freeze the registry, the visitor inventory, the market and the owner's files at one
    instant and copy them; then copy each visitor store on a snapshot of its own."""
    market = cfg.db_path.resolve()
    # A confirmed visitor erasure needs the exclusive lock until its store has been removed.
    # Keep this shared lock across the individual visitor copies as well as the frozen inventory.
    with market.with_name(market.name + ".split.lock").open("rb") as gate:
        fcntl.flock(gate, fcntl.LOCK_SH)
        _backup(cfg, destination)


def _backup(cfg: Config, destination: Path) -> None:
    market = cfg.db_path.resolve()
    primary = db.account_path(cfg)
    registry = accounts.registry_path(cfg)
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    private = destination / "accounts"
    private.mkdir(mode=0o700)
    digests = {}
    visitors = []
    with ExitStack() as snapshots:
        with ExitStack() as locks:
            public = registry.exists()
            pairs = []
            if public:
                # Enrollment holds this lock while creating the private file. Pin the registry
                # inventory first so restored credentials always have their original store.
                registered = _writer(locks, registry, accounts.REGISTRY_ID)
                visitors_dir = primary.parent / "visitors"
                visitors = _visitors(visitors_dir)
                # On an interrupted erasure, the registry already revoked the file.
                if registered.execute(
                    "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='deleted_visitors'"
                ).fetchone():
                    pending = {
                        r[0]
                        for r in registered.execute(
                            "SELECT store FROM deleted_visitors WHERE pending=1"
                        )
                    }
                    visitors = [p for p in visitors if p.parent.name not in pending]
                ids = {
                    row[0]
                    for row in registered.execute(
                        "SELECT store FROM accounts WHERE store!='default'"
                    )
                }
                if not ids <= {path.parent.name for path in visitors}:
                    raise ValueError("Registered visitor database is missing; backup cannot finish")
                pairs.append((registry, destination / "registry.db", accounts.REGISTRY_ID))
            elif _visitors(primary.parent / "visitors"):
                raise ValueError("Visitor databases have no registry; backup cannot finish")
            account_files = sorted(
                p for p in primary.parent.glob("*.db") if not p.name.startswith(".")
            )
            if primary not in account_files:
                raise ValueError("Expected the default account database")
            pairs.append((market, destination / "market.db", db.MARKET_ID))
            pairs.extend((p, private / p.name, db.ACCOUNT_ID) for p in account_files)
            readers = []
            for source, _, app_id in pairs:
                if source != registry:
                    _writer(locks, source, app_id)
            # All writers are excluded now. SQLite pins each read snapshot on its first read.
            for source, output, _ in pairs:
                reader = snapshots.enter_context(closing(db._open_file(source, "ro")))
                reader.execute("BEGIN")
                reader.execute("SELECT count(*) FROM sqlite_schema").fetchone()
                readers.append((reader, output))
            if registry.exists() != public:
                raise ValueError("Account registry changed during backup; retry")
        for reader, output in readers:
            output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            _write_copy(reader, output)
            digests[output.relative_to(destination).as_posix()] = storage_split._file_digest(output)
    # Visitor stores share nothing with each other and the inventory is the registry's, so each is
    # copied alone: open files stay constant (holding every store open at once exhausted a
    # container's 1,024 at about 210 accounts) and no upload waits on a freeze that grows with
    # the number of accounts.
    outputs = [output for _, output in readers]
    for source in visitors:
        output = private / source.relative_to(primary.parent)
        output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(db._open_file(source, "ro")) as reader:
            if reader.execute("PRAGMA application_id").fetchone()[0] != db.ACCOUNT_ID:
                raise ValueError("Unrecognized file in active storage set")
            _write_copy(reader, output)
        digests[output.relative_to(destination).as_posix()] = storage_split._file_digest(output)
        outputs.append(output)
    # Persist nested visitor directory entries before publishing the completion manifest.
    directories = {p.parent for p in outputs} | {private}
    if (private / "visitors").exists():
        directories.add(private / "visitors")
    for folder in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        storage_split._directory_sync(folder)
    storage_split._save_state(
        destination / "backup.json",
        {"version": 2 if public else 1, "primary_account": primary.name, "sha256": digests},
    )
    storage_split._directory_sync(destination.parent)


def verify(directory: Path) -> None:
    report = json.loads((directory / "backup.json").read_text())
    private = directory / "accounts"
    flat = sorted(private.glob("*.db"))
    if report.get("version") not in (1, 2) or report.get("primary_account") not in {
        p.name for p in flat
    }:
        raise ValueError("Incomplete backup set")
    files = [directory / "market.db", *flat]
    visitors = _visitors(private / "visitors")
    registry = directory / "registry.db"
    if report["version"] == 2:
        if not registry.is_file():
            raise ValueError("Backup is missing its account registry")
        with closing(db._open_file(registry, "ro")) as registered:
            ids = {
                r[0]
                for r in registered.execute("SELECT store FROM accounts WHERE store!='default'")
            }
        if not ids <= {p.parent.name for p in visitors}:
            raise ValueError("Backup is missing a registered visitor")
        files.extend([registry, *visitors])
    elif registry.exists() or visitors:
        raise ValueError("Legacy backup contains unlisted public identity data")
    actual = {p.relative_to(directory).as_posix(): storage_split._file_digest(p) for p in files}
    if actual != report.get("sha256"):
        raise ValueError("Backup file inventory or checksum mismatch")


def restore(cfg: Config, directory: Path) -> None:
    """Restore an offline backup into empty target paths, publishing the market last."""
    verify(directory)
    market = cfg.db_path.resolve()
    primary = db.account_path(cfg)
    report = json.loads((directory / "backup.json").read_text())
    if report["primary_account"] != primary.name:
        raise ValueError("The backup's primary account differs from the configured account")
    primary.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(primary.parent.iterdir()) or any(
        market.with_name(market.name + suffix).exists()
        for suffix in ("", "-wal", "-shm", "-journal", ".split.json", ".split.lock")
    ):
        raise FileExistsError("Restore requires an empty account directory and unused market path")
    # The market parent may be nested below the empty account directory.
    market.parent.mkdir(parents=True, exist_ok=True)
    pairs = [(p, primary.parent / p.name) for p in sorted((directory / "accounts").glob("*.db"))]
    registry = accounts.registry_path(cfg)
    if any(Path(str(registry) + suffix).exists() for suffix in ("", "-wal", "-shm", "-journal")):
        raise FileExistsError("Restore requires an unused account registry path")
    if report["version"] == 2:
        pairs.extend(
            (p, primary.parent / p.relative_to(directory / "accounts"))
            for p in _visitors(directory / "accounts/visitors")
        )
        pairs.append((directory / "registry.db", registry))
    pairs.append((directory / "market.db", market))
    if len({target for _, target in pairs}) != len(pairs):
        raise ValueError("Market and account restore paths conflict")
    with ExitStack() as cleanup:
        prepared = []
        for source, target in pairs:
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            stage = storage_split._temporary_database(target.parent, ".restore-")
            cleanup.callback(stage.unlink, missing_ok=True)
            shutil.copyfile(source, stage)
            if (
                storage_split._file_digest(stage)
                != report["sha256"][source.relative_to(directory).as_posix()]
            ):
                raise ValueError(f"Restored copy checksum mismatch for {source.name}")
            if target.parent.parent == primary.parent / "visitors":
                # The portable copy uses a single rollback-journal file. Resume WAL before
                # publishing it so visitor sync can write during the next online backup.
                with closing(db._open_file(stage)) as restored:
                    restored.execute("PRAGMA journal_mode=WAL")
            with stage.open("rb") as f:
                os.fsync(f.fileno())
            prepared.append((stage, target))
        for stage, target in prepared:
            os.link(stage, target)
            storage_split._directory_sync(target.parent)
            if target.parent.parent == primary.parent / "visitors":
                storage_split._directory_sync(target.parent.parent)
                storage_split._directory_sync(primary.parent)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("create", "verify", "restore"))
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    if args.operation == "create":
        backup(load_config(), args.directory)
    if args.operation == "restore":
        restore(load_config(), args.directory)
        print("Restored the verified market and account files")
    else:
        verify(args.directory)
        print(f"Verified backup set at {args.directory}")


if __name__ == "__main__":
    main()
