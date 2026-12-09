"""Single-account cutover. The combined file stays usable until its final SQLite commit."""

import fcntl
import hashlib
import json
import logging
import os
import sqlite3
import tempfile
from contextlib import closing
from importlib.resources import files
from pathlib import Path

from . import db
from .config import Config

log = logging.getLogger(__name__)
# Account tables created after the split, by the combined migration that creates them.
ADDED = {"shown_sells": 32, "cash_series": 33}
INACTIVE = {
    "offers",
    "fills",
    "recommendations",
    "cash_events",
    "fill_price_corrections",
    "import_events",
    "import_review_records",
    "import_review_events",
    "offer_reconciliations",
    "paper_active",
    "paper_outcomes",
    "paper_run_items",
    "paper_runs",
    "paper_scenarios",
    "submission_receipts",
}


def _stage(name):
    log.info("Storage split: %s", name)


def _directory_sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _save_state(path, state):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        try:
            json.dump(state, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    os.replace(f.name, path)
    _directory_sync(path.parent)


def _temporary_database(directory, prefix, suffix=".db"):
    with tempfile.NamedTemporaryFile(
        dir=directory, prefix=prefix, suffix=suffix, delete=False
    ) as f:
        return Path(f.name)


def _file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _columns(conn, table):
    return [r[1] for r in conn.execute(f"PRAGMA table_info({_quote(table)})")]


def _content(conn, table, columns):
    """Hash a stable, typed stream in primary-key order; include rows with identical payloads."""
    keys = sorted((r[5], r[1]) for r in conn.execute(f"PRAGMA table_info({_quote(table)})") if r[5])
    sort = [key for _, key in keys] or columns
    select = ", ".join(map(_quote, columns))
    order = ", ".join(map(_quote, sort))
    digest = hashlib.sha256()
    count = 0
    for row in conn.execute(f"SELECT {select} FROM {_quote(table)} ORDER BY {order}"):
        # SQLite's current tables contain INTEGER, REAL, TEXT and NULL; encode blobs distinctly
        # too. JSON strings cannot contain an unescaped newline, so row boundaries are unambiguous.
        payload = json.dumps(
            list(row), separators=(",", ":"), default=lambda blob: {"b": blob.hex()}
        )
        digest.update(payload.encode() + b"\n")
        count += 1
    return count, digest.hexdigest()


def _numbered(conn, family=None):
    root = files("ge_advisor.migrations")
    folder = root.joinpath(family) if family else root
    entries = sorted(
        (int(p.name[:4]), p) for p in folder.iterdir() if db._MIGRATION_FILE.fullmatch(p.name)
    )
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > entries[-1][0]:
        raise ValueError(f"Unsupported {family or 'combined'} database version {version}")
    for number, entry in entries:
        if number <= version:
            continue
        # executescript would commit the caller's transaction before running the DDL. Step one
        # complete SQL statement at a time, including multiline CREATE TRIGGER statements.
        statement = ""
        for line in entry.read_text().splitlines(keepends=True):
            statement += line
            if sqlite3.complete_statement(statement):
                conn.execute(statement)
                statement = ""
        if any(
            line.strip() and not line.strip().startswith("--") for line in statement.splitlines()
        ):
            raise ValueError(f"Incomplete SQL statement in {entry.name}")
        conn.execute(f"PRAGMA user_version={number}")


def _backup_original(source, market):
    original = _temporary_database(market.parent, market.name + ".before-split-", ".partial")
    # An independent reader backs up the committed SQLite snapshot while source holds its
    # writer lock. Using the writer connection itself for backup would wait on its own write.
    with closing(db._open_file(market, "ro")) as reader, closing(db._open_file(original)) as copy:
        reader.backup(copy)
        if copy.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Rollback copy failed SQLite integrity_check")
        private = db._objects(source, "main") - db.MARKET_TABLES
        for table in sorted(private):
            cols = _columns(source, table)
            if _content(source, table, cols) != _content(copy, table, cols):
                raise ValueError(f"Rollback copy failed content verification for {table}")
        copy.execute("PRAGMA journal_mode=DELETE")
    with original.open("rb") as f:
        os.fsync(f.fileno())
    verified = original.with_suffix(".db")
    os.link(original, verified)
    original.unlink()
    _directory_sync(verified.parent)
    log.info("Verified combined rollback database at %s", verified)
    return verified


def _new_account(source, candidate, combined):
    with closing(db._open_file(candidate)) as account:
        account.execute("PRAGMA synchronous=FULL")
        account.execute("PRAGMA foreign_keys=OFF")
        account.execute("BEGIN IMMEDIATE")
        _numbered(account, "account")
        tables = db._objects(account, "main")
        if combined:
            all_tables = db._objects(source, "main")
            if all_tables != tables | INACTIVE | db.MARKET_TABLES:
                raise ValueError("Unrecognized combined table inventory; the input was preserved")
            for table in sorted(tables):
                cols = _columns(source, table)
                if cols != _columns(account, table):
                    raise ValueError(f"Column mismatch converting {table}")
                names = ", ".join(map(_quote, cols))
                query = f"SELECT {names} FROM {_quote(table)}"
                placeholders = ", ".join("?" for _ in cols)
                account.executemany(
                    f"INSERT INTO {_quote(table)} ({names}) VALUES ({placeholders})",
                    source.execute(query),
                )
                if _content(source, table, cols) != _content(account, table, cols):
                    raise ValueError(f"Account copy failed content verification for {table}")
        if account.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Account copy contains an invalid foreign key")
        account.execute(f"PRAGMA application_id={db.ACCOUNT_ID}")
        account.commit()
        if account.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("Account copy failed SQLite integrity_check")
    _directory_sync(candidate.parent)
    return tables


def _publish(target, journal, state):
    if state["account"] != str(target):
        raise ValueError("Incomplete storage split belongs to a different account path")
    candidate = Path(state["candidate"])
    if candidate.parent != target.parent or not candidate.name.startswith(".split-account-"):
        raise ValueError("Invalid pending account path")
    occupied = target.exists()
    if occupied and (not candidate.is_file() or not target.samefile(candidate)):
        raise ValueError("An unrelated account file already occupies the pending target")
    # A crash after linking exposes both names for the same inode. Verify its contents again,
    # including the absence of pending SQLite writes under either name, before marking complete.
    sidecars = (
        Path(str(p) + suffix) for p in (candidate, target) for suffix in ("-wal", "-journal")
    )
    if (
        any(p.exists() and p.stat().st_size for p in sidecars)
        or not candidate.is_file()
        or _file_digest(candidate) != state["sha256"]
    ):
        raise ValueError("Verified pending account is damaged; restore the combined backup")
    if not occupied:
        # Same filesystem, atomic, and cannot overwrite a pre-existing account.
        os.link(candidate, target)
        _directory_sync(target.parent)
    _stage("account published")
    state["phase"] = "complete"
    _save_state(journal, state)
    candidate.unlink()
    _directory_sync(target.parent)


def _checkpoint(source):
    if source.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
        raise RuntimeError("Market checkpoint is busy; close old readers and restart to resume")


def _cutover(source, market, target, journal):
    old = json.loads(journal.read_text()) if journal.exists() else None
    if target.exists() or (old and old.get("phase") == "complete"):
        raise ValueError(
            "Combined database and existing account state conflict; restore a matched set"
        )
    # The original file is authoritative until the following transaction commits. If an older
    # binary resumed after an interruption, this run makes fresh copies of its latest state.
    source.execute("PRAGMA foreign_keys=OFF")
    deletion = source.execute("PRAGMA secure_delete=ON").fetchone()
    if deletion is None or deletion[0] != 1:
        raise RuntimeError("SQLite secure deletion is unavailable; conversion stopped")
    source.execute("BEGIN IMMEDIATE")
    objects = db._objects(source, "main")
    original = None
    if objects:
        version = source.execute("PRAGMA user_version").fetchone()[0]
        if not db.MARKET_TABLES <= objects or not 1 <= version <= 35:
            raise ValueError("Expected a supported combined database; input was preserved")
        known = db.MARKET_TABLES | db.ACCOUNT_TABLES | INACTIVE
        # Tables a later combined migration creates are absent before it; _numbered adds them.
        expected = known - {t for t, number in ADDED.items() if version < number}
        if objects - known or (version >= 28 and objects != expected):
            raise ValueError("Unrecognized combined table inventory; the input was preserved")
        original = _backup_original(source, market)
        _stage("rollback verified")
        _numbered(source)
    elif source.execute("PRAGMA user_version").fetchone()[0] != 0:
        raise ValueError("Empty database has an unexpected schema version")
    candidate = _temporary_database(target.parent, ".split-account-")
    try:
        tables = _new_account(source, candidate, bool(objects))
        state = {
            "phase": "verified",
            "account": str(target),
            "candidate": str(candidate),
            "sha256": _file_digest(candidate),
            "rollback": str(original) if original else None,
            "rollback_sha256": _file_digest(original) if original else None,
        }
        _save_state(journal, state)
        _stage("account verified")
        if objects:
            for table in sorted(tables | INACTIVE):
                source.execute(f"DROP TABLE {_quote(table)}")
            source.execute("PRAGMA user_version=1")
        _numbered(source, "market")
        source.execute(f"PRAGMA application_id={db.MARKET_ID}")
        _stage("market ready to commit")
        source.commit()
    except BaseException:
        source.rollback()
        # On ordinary errors or process death, copies of the verified original remain. An
        # ambiguous I/O error on COMMIT must also leave the staged account available to resume.
        raise
    _stage("market committed")
    _checkpoint(source)
    _publish(target, journal, state)
    if old and old.get("account") == str(target) and old.get("candidate"):
        prior = Path(old["candidate"])
        if prior.parent == target.parent and prior.name.startswith(".split-account-"):
            prior.unlink(missing_ok=True)


def initialize(cfg: Config):
    market, target = cfg.db_path.resolve(), db.account_path(cfg)
    if market == target or (market.exists() and target.exists() and market.samefile(target)):
        raise ValueError("Market and account paths must be distinct")
    market.parent.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    journal = market.with_name(market.name + ".split.json")
    # Serialize concurrent app starts including the interval between SQLite commit and link.
    with market.with_name(market.name + ".split.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with closing(db._open_file(market, "rwc")) as source:
            source.execute("PRAGMA journal_mode=WAL")
            source.execute("PRAGMA synchronous=FULL")
            app_id = source.execute("PRAGMA application_id").fetchone()[0]
            if app_id == 0:
                _cutover(source, market, target, journal)
            elif app_id == db.MARKET_ID:
                state = json.loads(journal.read_text()) if journal.exists() else {}
                if state.get("phase") == "verified":
                    _checkpoint(source)
                    _publish(target, journal, state)
                if state.get("phase") == "complete" and state.get("account") == str(target):
                    # Power may have failed between recording completion and unlinking the
                    # temporary hard link. Remove only the recorded name of this very inode.
                    prior = Path(state["candidate"])
                    if (
                        prior.parent == target.parent
                        and prior.name.startswith(".split-account-")
                        and prior.is_file()
                        and target.is_file()
                        and prior.samefile(target)
                    ):
                        prior.unlink()
                        _directory_sync(target.parent)
                if not target.is_file():
                    raise ValueError(
                        "Missing account for initialized market; restore a matched set"
                    )
                if not db._owns_tables(source, "main", db.MARKET_TABLES):
                    raise ValueError("Invalid market schema")
                with source:
                    source.execute("BEGIN IMMEDIATE")
                    _numbered(source, "market")
            else:
                raise ValueError("Unexpected SQLite application_id on market file")
        with closing(db._open_file(target)) as account:
            if account.execute("PRAGMA application_id").fetchone()[0] != db.ACCOUNT_ID:
                raise ValueError("Invalid account file")
            account.execute("PRAGMA journal_mode=WAL")
            with account:
                account.execute("BEGIN IMMEDIATE")
                _numbered(account, "account")
