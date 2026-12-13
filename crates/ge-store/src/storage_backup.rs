//! Online snapshots compatible with the original v1 and v2 backup manifests.
//! Pin owner, market and credential reads together, then copy each independent
//! visitor on its own snapshot so the open file count stays bounded.
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};

use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use tempfile::Builder;

use crate::accounts::{self, REGISTRY_ID};
use crate::config::Config;
use crate::db::{self, ACCOUNT_ID, MARKET_ID};
use crate::storage_split::{
    copy_snapshot, ensure_private_dir, file_digest, save_state, sibling, sync_dir,
};
use crate::{Error, Result};

#[derive(Serialize, Deserialize)]
struct Report {
    version: i64,
    primary_account: String,
    sha256: BTreeMap<PathBuf, String>,
}

fn flat(root: &Path) -> Result<Vec<PathBuf>> {
    if root.is_symlink() {
        return Err(Error::invalid("Unrecognized account directory"));
    }
    let mut files = vec![];
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "db")
            && !entry.file_name().as_encoded_bytes().starts_with(b".")
        {
            if !entry.file_type()?.is_file() {
                return Err(Error::invalid("Invalid account database file"));
            }
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn visitors(root: &Path) -> Result<BTreeMap<String, PathBuf>> {
    let mut out = BTreeMap::new();
    if root.is_symlink() {
        return Err(Error::invalid("Unrecognized visitor database layout"));
    }
    if !root.try_exists()? {
        return Ok(out);
    }
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let id = entry.file_name().to_string_lossy().to_string();
        if !entry.file_type()?.is_dir() || !accounts::visitor(&id) {
            return Err(Error::invalid("Unrecognized visitor database layout"));
        }
        let dir = entry.path();
        for file in fs::read_dir(&dir)? {
            let file = file?;
            if !file.file_type()?.is_file()
                || (file.path().extension().is_some_and(|ext| ext == "db")
                    && file.file_name() != "default.db")
            {
                return Err(Error::invalid("Unrecognized visitor database layout"));
            }
        }
        let path = dir.join("default.db");
        if path.is_file() {
            out.insert(id, path);
        }
    }
    Ok(out)
}

fn check_registered(conn: &Connection, files: &BTreeMap<String, PathBuf>) -> Result<()> {
    let mut stmt = conn.prepare("SELECT store FROM accounts WHERE store!='default'")?;
    for id in stmt.query_map([], |r| r.get::<_, String>(0))? {
        if !files.contains_key(&id?) {
            return Err(Error::invalid("Backup is missing a registered visitor"));
        }
    }
    Ok(())
}

/// An updater running as root must not follow aliases in the live volume.
/// Inspect just the selected files, when they are actually opened under
/// the split/erase lock. Old rollback files and backups are not inputs.
#[derive(Clone, Copy)]
enum Source<'a> {
    Local,
    Volume(&'a Path, u64),
}

impl Source<'_> {
    fn check(&self, path: &Path) -> Result<()> {
        let Self::Volume(root, device) = self else {
            return Ok(());
        };
        let invalid = || Error::invalid("Unsafe file or directory in active storage set");
        let relative = path.strip_prefix(root).map_err(|_| invalid())?;
        let mut current = root.to_path_buf();
        let mut names = relative.components().peekable();
        while let Some(part) = names.next() {
            let Component::Normal(name) = part else {
                return Err(invalid());
            };
            current.push(name);
            let meta = match fs::symlink_metadata(&current) {
                // Optional registry and transient SQLite sidecars can be absent.
                Err(e) if names.peek().is_none() && e.kind() == std::io::ErrorKind::NotFound => {
                    return Ok(());
                }
                other => other?,
            };
            let valid = if names.peek().is_some() {
                meta.is_dir()
            } else {
                meta.is_file() && meta.nlink() == 1
            };
            if meta.dev() != *device || !valid {
                return Err(invalid());
            }
        }
        Ok(())
    }

    fn open(&self, path: &Path, readonly: bool) -> Result<Connection> {
        if matches!(self, Self::Local) {
            return db::open(path, readonly, false);
        }
        for ext in ["", "-wal", "-shm", "-journal"] {
            self.check(&sibling(path, ext))?;
        }
        db::open_with_flags(path, readonly, false, OpenFlags::SQLITE_OPEN_NOFOLLOW)
    }

    fn writer(&self, path: &Path, id: i64) -> Result<Connection> {
        let conn = self.open(path, false)?;
        conn.execute_batch("BEGIN IMMEDIATE")?;
        if db::application_id(&conn)? != id {
            return Err(Error::invalid("Unrecognized file in active storage set"));
        }
        Ok(conn)
    }
}

pub fn backup(cfg: &Config, destination: &Path) -> Result<()> {
    snapshot(cfg, destination, Source::Local)
}

/// As for `backup`, confined to active DBs and sidecars on one volume.
pub fn backup_confined(cfg: &Config, destination: &Path, volume: &Path) -> Result<()> {
    let root = fs::symlink_metadata(volume)?;
    if !root.is_dir() || !volume.is_absolute() {
        return Err(Error::invalid("Invalid source volume"));
    }
    snapshot(cfg, destination, Source::Volume(volume, root.dev()))
}

fn snapshot(cfg: &Config, destination: &Path, source: Source<'_>) -> Result<()> {
    let destination = std::path::absolute(destination)?;
    let gate_path = sibling(&cfg.db_path, ".split.lock");
    source.check(&gate_path)?;
    let mut options = File::options();
    if matches!(source, Source::Volume(..)) {
        let flags = rustix::fs::OFlags::NOFOLLOW | rustix::fs::OFlags::NONBLOCK;
        options.custom_flags(flags.bits() as i32);
    }
    let gate = options.read(true).open(gate_path)?;
    gate.lock_shared()?;
    ensure_private_dir(destination.parent().unwrap())?;
    fs::DirBuilder::new().mode(0o700).create(&destination)?;
    let out = destination.join("accounts");
    ensure_private_dir(&out)?;
    let primary = db::account_path(cfg);
    let account_dir = primary.parent().unwrap();
    let registry = accounts::registry_path(cfg);
    source.check(&primary)?;
    source.check(&registry)?;
    let public = registry.try_exists()?;
    let mut visitor_files;
    let mut snapshots = Vec::new();
    {
        let mut locks = vec![];
        let mut pairs = vec![];
        if public {
            let conn = source.writer(&registry, REGISTRY_ID)?;
            visitor_files = visitors(&account_dir.join("visitors"))?;
            if conn
                .prepare(
                    "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='deleted_visitors'",
                )?
                .exists([])?
            {
                for id in conn
                    .prepare("SELECT store FROM deleted_visitors WHERE pending=1")?
                    .query_map([], |r| r.get::<_, String>(0))?
                {
                    visitor_files.remove(&id?);
                }
            }
            check_registered(&conn, &visitor_files)?;
            locks.push(conn);
            pairs.push((registry.clone(), destination.join("registry.db")));
        } else {
            visitor_files = visitors(&account_dir.join("visitors"))?;
            if !visitor_files.is_empty() {
                return Err(Error::invalid(
                    "Visitor databases have no registry; backup cannot finish",
                ));
            }
        }
        let private = flat(account_dir)?;
        if !private.contains(&primary) {
            return Err(Error::invalid("Expected the default account database"));
        }
        locks.push(source.writer(&cfg.db_path, MARKET_ID)?);
        pairs.push((cfg.db_path.clone(), destination.join("market.db")));
        for path in private {
            locks.push(source.writer(&path, ACCOUNT_ID)?);
            let target = out.join(path.file_name().unwrap());
            pairs.push((path, target));
        }
        // Pin a separate read transaction for every file while all writers are excluded.
        for (src, dst) in pairs {
            let conn = source.open(&src, true)?;
            conn.execute_batch("BEGIN; SELECT count(*) FROM sqlite_schema;")?;
            snapshots.push((conn, dst));
        }
        if registry.try_exists()? != public {
            return Err(Error::invalid(
                "Account registry changed during backup; retry",
            ));
        }
        drop(locks);
    }
    let mut digests = BTreeMap::new();
    let mut dirs = BTreeSet::from([out.clone()]);
    let mut copy = |conn: &Connection, path: &Path| -> Result<()> {
        copy_snapshot(conn, path, false)?;
        digests.insert(
            path.strip_prefix(&destination).unwrap().to_owned(),
            file_digest(path)?,
        );
        Ok(())
    };
    for (reader, path) in snapshots {
        copy(&reader, &path)?;
    }
    for (store, path) in visitor_files {
        let folder = out.join("visitors").join(store);
        ensure_private_dir(&folder)?;
        let reader = source.open(&path, true)?;
        if db::application_id(&reader)? != ACCOUNT_ID {
            return Err(Error::invalid("Unrecognized file in active storage set"));
        }
        copy(&reader, &folder.join("default.db"))?;
        dirs.insert(folder.parent().unwrap().to_owned());
        dirs.insert(folder);
    }
    for folder in dirs.into_iter().rev() {
        sync_dir(&folder)?;
    }
    save_state(
        &destination.join("backup.json"),
        &Report {
            version: if public { 2 } else { 1 },
            primary_account: "default.db".into(),
            sha256: digests,
        },
    )?;
    sync_dir(destination.parent().unwrap())?;
    verify(&destination)
}

fn read_report(directory: &Path) -> Result<Report> {
    Ok(serde_json::from_slice(&fs::read(
        directory.join("backup.json"),
    )?)?)
}

pub fn verify(directory: &Path) -> Result<()> {
    let report = read_report(directory)?;
    let private = directory.join("accounts");
    let mut files = flat(&private)?;
    if !matches!(report.version, 1 | 2)
        || !files
            .iter()
            .any(|p| p.file_name().unwrap() == report.primary_account.as_str())
    {
        return Err(Error::invalid("Incomplete backup set"));
    }
    files.push(directory.join("market.db"));
    let visitors = visitors(&private.join("visitors"))?;
    let registry = directory.join("registry.db");
    if report.version == 2 {
        if !registry.is_file() || registry.is_symlink() {
            return Err(Error::invalid("Backup is missing its account registry"));
        }
        let conn = db::open(&registry, true, false)?;
        check_registered(&conn, &visitors)?;
        files.push(registry);
        files.extend(visitors.into_values());
    } else if registry.try_exists()? || !visitors.is_empty() {
        return Err(Error::invalid(
            "Legacy backup contains unlisted public identity data",
        ));
    }
    let mut actual = BTreeMap::new();
    for file in files {
        if file.is_symlink() || !file.is_file() {
            return Err(Error::invalid("Invalid backup file"));
        }
        actual.insert(
            file.strip_prefix(directory).unwrap().to_owned(),
            file_digest(&file)?,
        );
    }
    if actual != report.sha256 {
        return Err(Error::invalid("Backup file inventory or checksum mismatch"));
    }
    Ok(())
}

fn unused(path: &Path) -> Result<()> {
    for ext in ["", "-wal", "-shm", "-journal", ".split.json", ".split.lock"] {
        let other = sibling(path, ext);
        if other.try_exists()? || other.is_symlink() {
            return Err(Error::invalid("Restore requires unused database paths"));
        }
    }
    Ok(())
}

/// Restore exclusively to empty locations, publishing the market file last.
pub fn restore(cfg: &Config, directory: &Path) -> Result<()> {
    verify(directory)?;
    let market = std::path::absolute(&cfg.db_path)?;
    let primary = db::account_path(cfg);
    let accounts = primary.parent().unwrap();
    let report = read_report(directory)?;
    if primary.file_name().unwrap() != report.primary_account.as_str() {
        return Err(Error::invalid(
            "The backup's primary account differs from the configured account",
        ));
    }
    ensure_private_dir(accounts)?;
    if accounts.is_symlink() || fs::read_dir(accounts)?.next().is_some() {
        return Err(Error::invalid(
            "Restore requires an empty account directory",
        ));
    }
    // A configured market subdirectory may itself live under the
    // account root. Check emptiness before creating that directory.
    ensure_private_dir(market.parent().unwrap())?;
    let registry = accounts::registry_path(cfg);
    unused(&market)?;
    unused(&registry)?;
    let mut files = Vec::new();
    let private = directory.join("accounts");
    for source in flat(&private)?
        .into_iter()
        .chain(visitors(&private.join("visitors"))?.into_values())
    {
        let target = accounts.join(source.strip_prefix(&private).unwrap());
        files.push((source, target));
    }
    if report.version == 2 {
        files.push((directory.join("registry.db"), registry));
    }
    files.push((directory.join("market.db"), market));
    let mut prepared = Vec::new();
    let mut targets = BTreeSet::new();
    for (src, dst) in files {
        if !targets.insert(dst.clone()) {
            return Err(Error::invalid("Market and account restore paths conflict"));
        }
        let parent = dst.parent().unwrap();
        ensure_private_dir(parent)?;
        let stage = Builder::new().prefix(".restore-").tempfile_in(parent)?;
        fs::copy(&src, stage.path())?;
        let relative = src.strip_prefix(directory).unwrap();
        if report.sha256.get(relative) != Some(&file_digest(stage.path())?) {
            return Err(Error::invalid("Restored copy checksum mismatch"));
        }
        if relative.starts_with("accounts/visitors") {
            let conn = db::open(stage.path(), false, false)?;
            conn.pragma_update(None, "journal_mode", "WAL")?;
        }
        stage.as_file().sync_all()?;
        prepared.push((stage, dst));
    }
    for (stage, target) in prepared {
        stage.persist_noclobber(&target).map_err(|e| e.error)?;
        let parent = target.parent().unwrap();
        sync_dir(parent)?;
        if parent.parent() == Some(accounts.join("visitors").as_path()) {
            sync_dir(parent.parent().unwrap())?;
            sync_dir(accounts)?;
        }
    }
    Ok(())
}
