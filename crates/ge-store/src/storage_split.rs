//! Initial setup and crash-safe conversion of the legacy, combined database.
//! A candidate account and a verified rollback copy are durable before dropping
//! any account tables. A verified journal can be resumed by either runtime.
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::Duration;

use rusqlite::{Connection, backup::Backup, params_from_iter, types::Value};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::{Builder, NamedTempFile};

use crate::config::Config;
use crate::db::{self, ACCOUNT_ID, ACCOUNT_TABLES, MARKET_ID, MARKET_TABLES};
use crate::{Error, Result};

const INACTIVE: &[&str] = &[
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
];

#[derive(Debug, Serialize, Deserialize)]
struct State {
    phase: String,
    account: PathBuf,
    candidate: PathBuf,
    sha256: String,
    rollback: Option<PathBuf>,
    rollback_sha256: Option<String>,
}

pub(crate) fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(suffix);
    PathBuf::from(name)
}

pub(crate) fn ensure_private_dir(path: &Path) -> Result<()> {
    fs::DirBuilder::new()
        .mode(0o700)
        .recursive(true)
        .create(path)?;
    Ok(())
}

pub(crate) fn sync_dir(path: &Path) -> Result<()> {
    File::open(path)?.sync_all()?;
    Ok(())
}
pub(crate) fn file_digest(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(hex::encode(hash.finalize()))
}

pub(crate) fn save_state(path: &Path, state: &impl Serialize) -> Result<()> {
    let dir = path
        .parent()
        .ok_or_else(|| Error::invalid("Missing state directory"))?;
    let mut f = NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut f, state)?;
    f.flush()?;
    f.as_file().sync_all()?;
    f.persist(path).map_err(|e| e.error)?;
    sync_dir(dir)
}

fn same(a: &Path, b: &Path) -> Result<bool> {
    let (a, b) = (fs::metadata(a)?, fs::metadata(b)?);
    Ok(a.dev() == b.dev() && a.ino() == b.ino())
}

pub(crate) fn copy_snapshot(reader: &Connection, destination: &Path, full: bool) -> Result<()> {
    let mut copy = db::open(destination, false, true)?;
    Backup::new(reader, &mut copy)?.run_to_completion(512, Duration::from_millis(5), None)?;
    copy.pragma_update(None, "journal_mode", "DELETE")?;
    check(&copy, full)?;
    drop(copy);
    File::open(destination)?.sync_all()?;
    Ok(())
}
fn check(conn: &Connection, full: bool) -> Result<()> {
    let pragma = if full {
        "PRAGMA integrity_check"
    } else {
        "PRAGMA quick_check"
    };
    if conn.query_row(pragma, [], |r| r.get::<_, String>(0))? != "ok" {
        return Err(Error::invalid(format!("Backup failed {pragma}")));
    }
    Ok(())
}

fn columns(conn: &Connection, table: &str) -> Result<Vec<String>> {
    Ok(conn
        .prepare("SELECT name FROM pragma_table_info(?) ORDER BY cid")?
        .query_map([table], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?)
}

// Table names come only from the fixed inventory. Compare each SQLite value
// directly, including duplicates and NULLs, before permitting a cutover.
fn transfer(source: &Connection, target: &Connection, table: &str, copy: bool) -> Result<()> {
    let cols = columns(source, table)?;
    if cols.is_empty() || cols != columns(target, table)? {
        return Err(Error::invalid(format!(
            "Column mismatch converting {table}"
        )));
    }
    let n = cols.len();
    let mut source_stmt = source.prepare(&format!("SELECT * FROM \"{table}\""))?;
    if copy {
        let placeholders = vec!["?"; n].join(",");
        let mut stmt =
            target.prepare(&format!("INSERT INTO \"{table}\" VALUES({placeholders})"))?;
        let mut rows = source_stmt.query([])?;
        while let Some(row) = rows.next()? {
            let values = (0..n)
                .map(|i| row.get::<_, Value>(i))
                .collect::<rusqlite::Result<Vec<_>>>()?;
            stmt.execute(params_from_iter(values))?;
        }
    }
    let order = (1..=n).map(|i| i.to_string()).collect::<Vec<_>>().join(",");
    let query = format!("SELECT * FROM \"{table}\" ORDER BY {order}");
    let (mut a, mut b) = (source.prepare(&query)?, target.prepare(&query)?);
    let (mut a, mut b) = (a.query([])?, b.query([])?);
    loop {
        match (a.next()?, b.next()?) {
            (None, None) => return Ok(()),
            (Some(x), Some(y)) if (0..n).all(|i| x.get_ref(i).ok() == y.get_ref(i).ok()) => {
                continue;
            }
            _ => {
                return Err(Error::invalid(format!(
                    "Account copy failed content verification for {table}"
                )));
            }
        }
    }
}

fn backup(source: &Connection, market: &Path, private: &BTreeSet<String>) -> Result<PathBuf> {
    let dir = market.parent().unwrap();
    let stage = Builder::new()
        .prefix("market.before-split-")
        .suffix(".partial")
        .tempfile_in(dir)?;
    let reader = db::open(market, true, false)?;
    copy_snapshot(&reader, stage.path(), true)?;
    let copy = db::open(stage.path(), true, false)?;
    for table in private {
        transfer(source, &copy, table, false)?;
    }
    drop(copy);
    let verified = stage.path().with_extension("db");
    stage.persist_noclobber(&verified).map_err(|e| e.error)?;
    sync_dir(dir)?;
    Ok(verified)
}

fn valid_candidate(path: &Path, target: &Path) -> bool {
    path.parent() == target.parent()
        && path
            .file_name()
            .is_some_and(|s| s.as_encoded_bytes().starts_with(b".split-account-"))
}
fn publish(state: &mut State, target: &Path, journal: &Path) -> Result<()> {
    if state.account != target || !valid_candidate(&state.candidate, target) {
        return Err(Error::invalid("Invalid pending account path"));
    }
    let candidate = &state.candidate;
    if target.try_exists()? && (!candidate.is_file() || !same(candidate, target)?) {
        return Err(Error::invalid(
            "An unrelated account file already occupies the pending target",
        ));
    }
    for path in [candidate.as_path(), target] {
        for ext in ["-wal", "-journal"] {
            let sidecar = sibling(path, ext);
            if sidecar.try_exists()? && fs::metadata(sidecar)?.len() > 0 {
                return Err(Error::invalid(
                    "Verified pending account is damaged; restore the combined backup",
                ));
            }
        }
    }
    if !candidate.is_file() || candidate.is_symlink() || file_digest(candidate)? != state.sha256 {
        return Err(Error::invalid(
            "Verified pending account is damaged; restore the combined backup",
        ));
    }
    if !target.try_exists()? {
        fs::hard_link(candidate, target)?;
        sync_dir(target.parent().unwrap())?;
    }
    state.phase = "complete".into();
    save_state(journal, state)?;
    fs::remove_file(candidate)?;
    sync_dir(target.parent().unwrap())
}

fn checkpoint(conn: &Connection) -> Result<()> {
    if conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |r| {
        r.get::<_, i64>(0)
    })? != 0
    {
        return Err(Error::invalid(
            "Market checkpoint is busy; close old readers and restart to resume",
        ));
    }
    Ok(())
}

fn cutover(
    source: &Connection,
    market: &Path,
    target: &Path,
    journal: &Path,
    prior: Option<&State>,
) -> Result<()> {
    if target.try_exists()? || prior.is_some_and(|s| s.phase == "complete") {
        return Err(Error::invalid(
            "Combined database and existing account state conflict; restore a matched set",
        ));
    }
    source.pragma_update(None, "foreign_keys", false)?;
    if !source.query_row("PRAGMA secure_delete=ON", [], |row| row.get::<_, bool>(0))? {
        return Err(Error::invalid("SQLite secure deletion is unavailable"));
    }
    let tx = db::immediate(source)?;
    let objects = db::objects(&tx, "main")?;
    let version = db::version(&tx)?;
    let mut rollback = None;
    let combined = !objects.is_empty();
    if combined {
        let public: BTreeSet<_> = MARKET_TABLES.iter().map(|s| s.to_string()).collect();
        let known: BTreeSet<_> = ACCOUNT_TABLES
            .iter()
            .chain(INACTIVE)
            .chain(MARKET_TABLES)
            .map(|s| s.to_string())
            .collect();
        let mut expected = known.clone();
        if version < 32 {
            expected.remove("shown_sells");
        }
        if version < 33 {
            expected.remove("cash_series");
        }
        if !public.is_subset(&objects)
            || !(1..=35).contains(&version)
            || !objects.is_subset(&known)
            || (version >= 28 && objects != expected)
        {
            return Err(Error::invalid(
                "Unrecognized combined table inventory; the input was preserved",
            ));
        }
        rollback = Some(backup(
            &tx,
            market,
            &objects.difference(&public).cloned().collect(),
        )?);
        db::migrate_in_tx(&tx, 0)?;
        if db::objects(&tx, "main")? != known {
            return Err(Error::invalid("Unrecognized migrated table inventory"));
        }
    } else if version != 0 {
        return Err(Error::invalid(
            "Empty database has an unexpected schema version",
        ));
    }
    let dir = target.parent().unwrap();
    let candidate = Builder::new()
        .prefix(".split-account-")
        .suffix(".db")
        .tempfile_in(dir)?;
    {
        let account = db::open(candidate.path(), false, false)?;
        account.execute_batch("PRAGMA synchronous=FULL; PRAGMA foreign_keys=OFF;")?;
        let atx = db::immediate(&account)?;
        db::migrate_in_tx(&atx, ACCOUNT_ID)?;
        if combined {
            for table in ACCOUNT_TABLES {
                transfer(&tx, &atx, table, true)?;
            }
        }
        if atx.prepare("PRAGMA foreign_key_check")?.exists([])? {
            return Err(Error::invalid(
                "Account copy contains an invalid foreign key",
            ));
        }
        atx.pragma_update(None, "application_id", ACCOUNT_ID)?;
        atx.commit()?;
        check(&account, true)?;
    }
    candidate.as_file().sync_all()?;
    sync_dir(dir)?;
    let mut state = State {
        phase: "verified".into(),
        account: target.into(),
        candidate: candidate.path().to_owned(),
        sha256: file_digest(candidate.path())?,
        rollback_sha256: rollback.as_deref().map(file_digest).transpose()?,
        rollback,
    };
    candidate.keep().map_err(|e| e.error)?;
    save_state(journal, &state)?;
    if combined {
        for table in ACCOUNT_TABLES.iter().chain(INACTIVE) {
            tx.execute_batch(&format!("DROP TABLE \"{table}\""))?;
        }
        tx.pragma_update(None, "user_version", 1)?;
    }
    db::migrate_in_tx(&tx, MARKET_ID)?;
    tx.pragma_update(None, "application_id", MARKET_ID)?;
    tx.commit()?;
    checkpoint(source)?;
    publish(&mut state, target, journal)?;
    if let Some(old) = prior
        && old.account == target
        && valid_candidate(&old.candidate, target)
        && old.candidate.is_file()
    {
        fs::remove_file(&old.candidate)?;
    }
    Ok(())
}

/// Only the private process may create the market or resume a split.
pub fn initialize(cfg: &Config) -> Result<()> {
    let market = std::path::absolute(&cfg.db_path)?;
    let target = db::account_path(cfg);
    let market_name = market
        .file_name()
        .ok_or_else(|| Error::invalid("Missing market filename"))?;
    let market_dir = market.parent().unwrap();
    let account_dir = target.parent().unwrap();
    fs::create_dir_all(market_dir)?;
    ensure_private_dir(account_dir)?;
    // Match Python's resolved journal paths even before the account exists.
    // Resolve only configured directories, never names supplied by a journal.
    let market = market_dir.canonicalize()?.join(market_name);
    let target = account_dir
        .canonicalize()?
        .join(target.file_name().unwrap());
    if market == target || (market.exists() && target.exists() && same(&market, &target)?) {
        return Err(Error::invalid("Market and account paths must be distinct"));
    }
    let journal = sibling(&market, ".split.json");
    let gate = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(sibling(&market, ".split.lock"))?;
    gate.lock()?;
    let mut state: Option<State> = if journal.try_exists()? {
        Some(serde_json::from_slice(&fs::read(&journal)?)?)
    } else {
        None
    };
    let conn = db::open(&market, false, true)?;
    let id = db::application_id(&conn)?;
    if id != 0 && id != MARKET_ID {
        return Err(Error::invalid(
            "Unexpected SQLite application_id on market file",
        ));
    }
    conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL")?;
    if id == 0 {
        cutover(&conn, &market, &target, &journal, state.as_ref())?;
    } else {
        if let Some(s) = state.as_mut() {
            if s.phase == "verified" {
                checkpoint(&conn)?;
                publish(s, &target, &journal)?;
            } else if s.phase == "complete"
                && s.account == target
                && valid_candidate(&s.candidate, &target)
                && s.candidate.is_file()
                && target.is_file()
                && same(&target, &s.candidate)?
            {
                fs::remove_file(&s.candidate)?;
                sync_dir(target.parent().unwrap())?;
            }
        }
        if !target.is_file() {
            return Err(Error::invalid(
                "Missing account for initialized market; restore a matched set",
            ));
        }
        if !db::owns(&conn, "main", MARKET_TABLES)? {
            return Err(Error::invalid("Invalid market schema"));
        }
        let tx = db::immediate(&conn)?;
        db::migrate_in_tx(&tx, MARKET_ID)?;
        tx.commit()?;
    }
    drop(conn);
    db::initialize_account(&target, false)?;
    db::account_connection(cfg)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fresh_and_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config {
            db_path: dir.path().join("market.db"),
            ..Config::default()
        };
        initialize(&cfg).unwrap();
        let inode = fs::metadata(db::account_path(&cfg)).unwrap().ino();
        initialize(&cfg).unwrap();
        assert_eq!(fs::metadata(db::account_path(&cfg)).unwrap().ino(), inode);
        assert!(
            db::pending_migrations(&db::account_connection(&cfg).unwrap())
                .unwrap()
                .is_empty()
        );
        fs::remove_file(db::account_path(&cfg)).unwrap();
        assert!(initialize(&cfg).is_err());
    }

    #[test]
    fn resume_verified_split_via_aliased_parent() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().canonicalize()?;
        let storage = root.join("storage");
        let cfg = Config {
            db_path: storage.join("market.db"),
            ..Config::default()
        };
        initialize(&cfg)?;
        // Recreate a stop after committing the market and before linking
        // default.db. Python records resolved paths in the verified journal.
        let journal = sibling(&cfg.db_path, ".split.json");
        let mut state: State = serde_json::from_slice(&fs::read(&journal)?)?;
        fs::rename(&state.account, &state.candidate)?;
        let inode = fs::metadata(&state.candidate)?.ino();
        state.phase = "verified".into();
        state.sha256 = file_digest(&state.candidate)?;
        save_state(&journal, &state)?;

        let nested = storage.join("nested");
        fs::create_dir(&nested)?;
        std::os::unix::fs::symlink(nested, root.join("alias"))?;
        let aliased = Config {
            db_path: root.join("alias/../market.db"),
            ..Config::default()
        };
        fs::write(&state.account, b"unrelated")?;
        assert!(initialize(&aliased).is_err());
        assert_eq!(fs::read(&state.account)?, b"unrelated");
        assert_eq!(file_digest(&state.candidate)?, state.sha256);
        fs::remove_file(&state.account)?;

        initialize(&aliased)?;
        assert_eq!(fs::metadata(db::account_path(&aliased))?.ino(), inode);
        assert!(!state.candidate.try_exists()?);
        let done: State = serde_json::from_slice(&fs::read(&journal)?)?;
        assert_eq!(done.phase, "complete");
        assert_eq!(done.account, state.account);
        assert!(!root.join("market.db").try_exists()?);
        Ok(())
    }

    #[test]
    fn split_preserves_private_rows_and_rollback() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config {
            db_path: dir.path().join("market.db"),
            ..Config::default()
        };
        let conn = db::connect(&cfg.db_path).unwrap();
        db::migrate(&conn).unwrap();
        conn.execute_batch("INSERT INTO settings VALUES ('synthetic-private','2'); INSERT INTO cash_events(ts,kind,amount) VALUES(1,'opening',123);CREATE TABLE extra(id INTEGER);").unwrap();
        assert!(initialize(&cfg).is_err());
        conn.execute_batch("DROP TABLE extra;").unwrap();
        drop(conn);
        initialize(&cfg).unwrap();
        let account = db::account_connection(&cfg).unwrap();
        assert_eq!(
            account
                .query_row(
                    "SELECT value_json FROM settings WHERE key='synthetic-private'",
                    [],
                    |r| r.get::<_, String>(0)
                )
                .unwrap(),
            "2"
        );
        let s: State =
            serde_json::from_slice(&fs::read(sibling(&cfg.db_path, ".split.json")).unwrap())
                .unwrap();
        let rollback = s.rollback.unwrap();
        assert_eq!(s.rollback_sha256.unwrap(), file_digest(&rollback).unwrap());
        assert_eq!(
            db::version(&db::open(&rollback, true, false).unwrap()).unwrap(),
            35
        );
        assert!(
            !fs::read(&cfg.db_path)
                .unwrap()
                .windows(17)
                .any(|w| w == b"synthetic-private")
        );
        initialize(&cfg).unwrap();
    }
}
