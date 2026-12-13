//! Privileged updater mode. Never recursively chown a supplied path. Build in
//! a private staging directory on the destination filesystem, transfer only
//! the objects created there, then publish with no-replace renames.
use super::Backup;
use anyhow::{Context, Result, bail, ensure};
use ge_store::{config::Config, storage_backup};
use rustix::{
    fs::{self, AtFlags, Dir, FileType, Mode, OFlags, RenameFlags},
    process::{Gid, Uid, geteuid},
};
use std::fs::Permissions;
use std::os::{fd::OwnedFd, unix::fs::PermissionsExt};
use std::path::{Component, Path};
use std::str::FromStr;
use tempfile::{Builder, TempDir};

#[derive(Clone, Copy)]
pub struct Owner(Uid, Gid);

impl FromStr for Owner {
    type Err = &'static str;
    fn from_str(text: &str) -> std::result::Result<Self, Self::Err> {
        const INVALID: &str = "expected numeric UID:GID";
        let (uid, gid) = text.split_once(':').ok_or(INVALID)?;
        let parse = |s: &str| {
            s.parse::<u32>()
                .ok()
                .filter(|n| *n != u32::MAX && s.bytes().all(|c| c.is_ascii_digit()))
                .ok_or(INVALID)
        };
        Ok(Self(Uid::from_raw(parse(uid)?), Gid::from_raw(parse(gid)?)))
    }
}

fn directory(path: &Path) -> Result<OwnedFd> {
    Ok(fs::open(
        path,
        OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::DIRECTORY,
        Mode::empty(),
    )?)
}

fn stage(parent: &Path) -> Result<(TempDir, OwnedFd)> {
    let dir = Builder::new()
        .prefix(".ge-")
        .permissions(Permissions::from_mode(0o700))
        .tempdir_in(parent)?;
    let fd = directory(dir.path())?;
    let stat = fs::fstat(&fd)?;
    ensure!(
        stat.st_uid == geteuid().as_raw() && stat.st_mode & 0o077 == 0,
        "invalid private staging directory"
    );
    Ok((dir, fd))
}

fn handoff(fd: &OwnedFd, owner: Owner, dir: bool) -> Result<()> {
    fs::fchmod(
        fd,
        if dir {
            Mode::RWXU
        } else {
            Mode::RUSR | Mode::WUSR
        },
    )?;
    fs::fchown(fd, Some(owner.0), Some(owner.1))?;
    Ok(())
}

/// Refuse links, mount boundaries and anything except ordinary private files
/// and directories. Use the same descriptor for validation and chown. Passing
/// None only inspects an input tree and makes no ownership changes.
fn walk(root: &OwnedFd, owner: Option<Owner>, remaining: usize) -> Result<()> {
    let device = fs::fstat(root)?.st_dev;
    for entry in Dir::read_from(root)? {
        let entry = entry?;
        let name = entry.file_name();
        if matches!(name.to_bytes(), b"." | b"..") {
            continue;
        }
        let stat = fs::statat(root, name, AtFlags::SYMLINK_NOFOLLOW)?;
        ensure!(stat.st_dev == device, "unexpected mount in storage tree");
        let dir = match FileType::from_raw_mode(stat.st_mode) {
            FileType::Directory => true,
            FileType::RegularFile if stat.st_nlink == 1 => false,
            _ => bail!("refusing link or special file in storage tree"),
        };
        if !dir && owner.is_none() {
            continue;
        }
        let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC | OFlags::NONBLOCK;
        let child = fs::openat(root, name, flags, Mode::empty())?;
        let opened = fs::fstat(&child)?;
        ensure!(
            opened.st_dev == device
                && opened.st_ino == stat.st_ino
                && (dir || opened.st_nlink == 1),
            "storage entry changed during traversal"
        );
        if dir {
            ensure!(remaining > 0, "unexpected nested storage directory");
            walk(&child, owner, remaining - 1)?;
        }
        if let Some(owner) = owner {
            handoff(&child, owner, dir)?;
        }
    }
    Ok(())
}

pub(super) fn run(operation: Backup, set: &Path, owner: Owner) -> Result<()> {
    ensure!(geteuid().is_root(), "--owner requires root");
    ensure!(
        set == Path::new("/backup/set"),
        "--owner requires /backup/set"
    );
    transfer(
        &Config::from_env()?,
        operation,
        Path::new("/data"),
        Path::new("/backup"),
        owner,
    )
}

fn relative<'a>(path: &'a Path, root: &Path) -> Result<&'a Path> {
    let relative = path
        .strip_prefix(root)
        .context("--owner requires storage inside /data")?;
    ensure!(
        path.is_absolute()
            && relative
                .components()
                .all(|c| matches!(c, Component::Normal(_))),
        "--owner requires storage inside /data"
    );
    Ok(relative)
}

fn transfer(
    cfg: &Config,
    operation: Backup,
    data: &Path,
    backup: &Path,
    owner: Owner,
) -> Result<()> {
    let market = relative(&cfg.db_path, data)?;
    let default_accounts = cfg.db_path.with_file_name("accounts");
    let accounts = relative(
        cfg.accounts_dir.as_deref().unwrap_or(&default_accounts),
        data,
    )?;
    let Some(market_root) = market.iter().next() else {
        bail!("missing market file name")
    };
    // The private account inventory includes every non-hidden *.db
    // directly inside the account root, even if it is the market.
    let would_be_account = market.parent() == Some(accounts)
        && market.extension().is_some_and(|ext| ext == "db")
        && market
            .file_name()
            .is_some_and(|name| !name.as_encoded_bytes().starts_with(b"."));
    if accounts.starts_with(market)
        || market.starts_with(accounts.join("visitors"))
        || would_be_account
    {
        bail!("market and account paths conflict");
    }
    let source = backup.join("set");
    let data_fd = directory(data)?;
    let backup_fd = directory(backup)?;
    match operation {
        Backup::Create => {
            ensure!(
                !source.is_symlink() && !source.try_exists()?,
                "backup already exists"
            );
            let (stage, staged_fd) = stage(backup)?;
            let set = stage.path().join("set");
            let result = storage_backup::backup_confined(cfg, &set, data);
            if set.try_exists()? {
                // Incomplete snapshots must also be removable by the operator.
                // set/accounts/visitors/<id> is the deepest backup directory.
                walk(&staged_fd, Some(owner), 4)?;
                fs::renameat_with(&staged_fd, "set", &backup_fd, "set", RenameFlags::NOREPLACE)?;
                fs::fsync(&backup_fd)?;
            }
            result?;
        }
        Backup::Restore => {
            ensure!(
                data.read_dir()?.next().is_none(),
                "restore requires a new empty /data volume"
            );
            walk(&directory(&source)?, None, 3)?;
            let (stage, staged_fd) = stage(data)?;
            let local = Config {
                db_path: stage.path().join(market),
                accounts_dir: Some(stage.path().join(accounts)),
                ..cfg.clone()
            };
            storage_backup::restore(&local, &source)?;
            let depth = market
                .iter()
                .count()
                .saturating_sub(1)
                .max(accounts.iter().count() + 2);
            walk(&staged_fd, Some(owner), depth)?;
            // Publish the market's entire top-level component last. The
            // account files may share that directory or live elsewhere.
            let mut entries = stage
                .path()
                .read_dir()?
                .map(|entry| entry.map(|e| e.file_name()))
                .collect::<std::io::Result<Vec<_>>>()?;
            entries.sort_by_key(|name| name == market_root);
            for entry in data.read_dir()? {
                ensure!(
                    entry?.path() == stage.path(),
                    "restore requires a new empty /data volume"
                );
            }
            for name in entries {
                fs::renameat_with(&staged_fd, &name, &data_fd, &name, RenameFlags::NOREPLACE)?;
            }
            stage.close()?;
            handoff(&data_fd, owner, true)?;
            fs::fsync(&data_fd)?;
        }
        Backup::Verify => bail!("--owner requires backup create or restore"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ge_store::{accounts, db};
    use std::fs::{create_dir, hard_link, metadata, read, remove_file, write};
    use std::os::unix::fs::{MetadataExt, symlink};
    use tempfile::tempdir;

    fn owner() -> Owner {
        Owner(geteuid(), rustix::process::getegid())
    }

    fn config(data: &Path) -> Config {
        Config {
            db_path: data.join("ge-advisor.db"),
            min_free_disk_bytes: 0,
            ..Config::default()
        }
    }

    #[test]
    fn exclusive_snapshot_and_private_restore_preserve_accounts() {
        let data = tempdir().unwrap();
        let backup = tempdir().unwrap();
        let restored = tempdir().unwrap();
        let cfg = config(data.path());
        db::initialize_storage(&cfg).unwrap();
        let reg = accounts::Registry::initialize(&accounts::registry_path(&cfg)).unwrap();
        let session = reg
            .connect(&cfg, &"a".repeat(64), "", "", None, 1000)
            .unwrap()
            .session
            .unwrap();
        let store = reg.device(&session, 1000).unwrap().unwrap();
        // A root updater can be the first opener after checkpoint. In
        // the root CI container exercise a distinct service UID/GID.
        let paths = [
            cfg.db_path.clone(),
            accounts::registry_path(&cfg),
            db::account_path(&cfg),
            db::account_path(&accounts::account_config(&cfg, &store).unwrap()),
        ];
        let journals = |file: &Path| {
            ["-wal", "-shm"].map(|suffix| {
                let mut path = file.as_os_str().to_os_string();
                path.push(suffix);
                std::path::PathBuf::from(path)
            })
        };
        for file in &paths {
            db::connect(file)
                .unwrap()
                .execute_batch("PRAGMA wal_checkpoint(TRUNCATE)")
                .unwrap();
            assert!(journals(file).iter().all(|sidecar| !sidecar.exists()));
            if geteuid().is_root() {
                std::os::unix::fs::chown(file, Some(10001), Some(10001)).unwrap();
            }
        }
        let parent_mode = metadata(backup.path()).unwrap().mode();
        let make = || transfer(&cfg, Backup::Create, data.path(), backup.path(), owner());
        make().unwrap();
        // SQLite's final read-only connection can leave both sidecars.
        // They must stay writable by the service after transfer.
        for file in paths {
            let main = metadata(&file).unwrap();
            for journal in journals(&file) {
                if journal.exists() {
                    let meta = metadata(journal).unwrap();
                    assert_eq!((meta.uid(), meta.gid()), (main.uid(), main.gid()));
                    assert_ne!(meta.mode() & 0o200, 0);
                }
            }
        }
        assert_eq!(metadata(backup.path()).unwrap().mode(), parent_mode);
        let set = backup.path().join("set");
        assert_eq!(metadata(&set).unwrap().mode() & 0o777, 0o700);
        assert_eq!(
            metadata(set.join("market.db")).unwrap().mode() & 0o777,
            0o600
        );
        assert!(make().is_err());
        storage_backup::verify(&set).unwrap();
        let copy = config(restored.path());
        let restore = || {
            transfer(
                &copy,
                Backup::Restore,
                restored.path(),
                backup.path(),
                owner(),
            )
        };
        let prior = restored.path().join("unrelated");
        write(&prior, "existing").unwrap();
        assert!(restore().is_err());
        assert_eq!(read(&prior).unwrap(), b"existing");
        remove_file(prior).unwrap();
        restore().unwrap();
        assert!(restore().is_err());
        assert_eq!(metadata(restored.path()).unwrap().mode() & 0o777, 0o700);
        let reg = accounts::Registry::initialize(&accounts::registry_path(&copy)).unwrap();
        assert_eq!(
            reg.device(&session, 1001).unwrap().as_deref(),
            Some(store.as_str())
        );
        let visitor = accounts::account_config(&copy, &store).unwrap();
        db::account_connection(&visitor).unwrap();
    }

    #[test]
    fn configured_layout_survives_without_touching_archived_sets() {
        for (market, accounts) in [
            ("prices/v2/history/market.sqlite", None),
            ("shared/market/prices", Some("shared/private/users")),
            ("prices/ge.db", Some("stores/other/private/group/v2/users")),
            ("prices/ge.db", Some("")),
        ] {
            let data = tempdir().unwrap();
            let backup = tempdir().unwrap();
            let restored = tempdir().unwrap();
            let layout = |root: &Path| Config {
                db_path: root.join(market),
                accounts_dir: accounts.map(|dir| root.join(dir)),
                ..config(root)
            };
            let cfg = layout(data.path());
            if accounts.is_none() {
                // A former combined database leaves a rollback copy
                // and journal next to the newly split active market.
                let combined = db::connect(&cfg.db_path).unwrap();
                db::migrate(&combined).unwrap();
                combined
                    .execute_batch("INSERT INTO settings VALUES ('legacy','true')")
                    .unwrap();
            }
            db::initialize_storage(&cfg).unwrap();
            let reg = accounts::Registry::for_public(&cfg, 5000).unwrap();
            let session = reg
                .connect(&cfg, &"a".repeat(64), "", "", None, 5000)
                .unwrap()
                .session
                .unwrap();
            let store = reg.device(&session, 5000).unwrap().unwrap();
            let old = data
                .path()
                .join("archive/jobs/2025/set/accounts/visitors/old");
            std::fs::create_dir_all(&old).unwrap();
            let original = old.join("market.before-split-legacy.db");
            write(&original, "old").unwrap();
            hard_link(&original, old.join("copy")).unwrap();
            symlink(&original, old.join("latest")).unwrap();
            let mode = metadata(&original).unwrap().mode();
            transfer(&cfg, Backup::Create, data.path(), backup.path(), owner()).unwrap();
            assert_eq!(read(&original).unwrap(), b"old");
            assert_eq!(metadata(&original).unwrap().mode(), mode);
            let copy = layout(restored.path());
            transfer(
                &copy,
                Backup::Restore,
                restored.path(),
                backup.path(),
                owner(),
            )
            .unwrap();
            assert!(!restored.path().join("archive").exists());
            for path in [
                &copy.db_path,
                &db::account_path(&copy),
                &accounts::registry_path(&copy),
            ] {
                assert_eq!(metadata(path).unwrap().mode() & 0o777, 0o600);
                for dir in path
                    .ancestors()
                    .skip(1)
                    .take_while(|dir| dir.starts_with(restored.path()))
                {
                    assert_eq!(metadata(dir).unwrap().mode() & 0o777, 0o700);
                }
            }
            db::initialize_storage(&copy).unwrap();
            if accounts.is_none() {
                let legacy = db::account_connection(&copy)
                    .unwrap()
                    .query_row(
                        "SELECT value_json FROM settings WHERE key='legacy'",
                        [],
                        |r| r.get::<_, String>(0),
                    )
                    .unwrap();
                assert_eq!(legacy, "true");
            }
            let registry = accounts::Registry::for_public(&copy, 5001).unwrap();
            assert_eq!(
                registry.device(&session, 5001).unwrap(),
                Some(store.clone())
            );
            db::account_connection(&accounts::account_config(&copy, &store).unwrap()).unwrap();
        }
    }

    #[test]
    fn split_gate_precedes_inspection_of_transient_account_links() {
        use std::{sync::mpsc, thread, time::Duration};
        let data = tempdir().unwrap();
        let backup = tempdir().unwrap();
        let cfg = config(data.path());
        db::initialize_storage(&cfg).unwrap();
        let lock = std::fs::File::open(data.path().join("ge-advisor.db.split.lock")).unwrap();
        lock.lock().unwrap();
        let candidate = data.path().join("accounts/.split-account-pending");
        hard_link(db::account_path(&cfg), &candidate).unwrap();
        thread::scope(|scope| {
            let (send, recv) = mpsc::channel();
            let work = || transfer(&cfg, Backup::Create, data.path(), backup.path(), owner());
            scope.spawn(move || send.send(work()).unwrap());
            assert!(matches!(
                recv.recv_timeout(Duration::from_millis(100)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ));
            remove_file(candidate).unwrap();
            lock.unlock().unwrap();
            recv.recv_timeout(Duration::from_secs(10)).unwrap().unwrap();
        });
        storage_backup::verify(&backup.path().join("set")).unwrap();
    }

    #[test]
    fn invalid_paths_and_links_in_the_active_storage_set_are_refused() {
        let data = tempdir().unwrap();
        let outside = tempdir().unwrap();
        let cfg = config(data.path());
        db::initialize_storage(&cfg).unwrap();
        let secret = outside.path().join("secret");
        write(&secret, "untouched").unwrap();
        let mode = metadata(&secret).unwrap().mode();
        let reject = |settings: &Config| {
            let backup = tempdir().unwrap();
            assert!(
                transfer(
                    settings,
                    Backup::Create,
                    data.path(),
                    backup.path(),
                    owner()
                )
                .is_err()
            );
            assert!(!backup.path().join("set/backup.json").exists());
        };
        for path in [
            outside.path().to_owned(),
            data.path().join("nested/../accounts"),
            "relative".into(),
        ] {
            let bad = Config {
                accounts_dir: Some(path.clone()),
                ..cfg.clone()
            };
            let backup = tempdir().unwrap();
            let restored = tempdir().unwrap();
            transfer(&cfg, Backup::Create, data.path(), backup.path(), owner()).unwrap();
            let copy = Config {
                accounts_dir: Some(path),
                ..config(restored.path())
            };
            assert!(
                transfer(
                    &copy,
                    Backup::Restore,
                    restored.path(),
                    backup.path(),
                    owner()
                )
                .is_err()
            );
            assert!(restored.path().read_dir().unwrap().next().is_none());
            reject(&bad);
        }
        let alias = data.path().join("alias");
        symlink(data.path(), &alias).unwrap();
        reject(&config(&alias));
        reject(&Config {
            accounts_dir: Some(alias.join("accounts")),
            ..cfg.clone()
        });
        for name in [
            "ge-advisor.db-wal",
            "ge-advisor.db-shm",
            "accounts/default.db-journal",
            "account-registry.db",
        ] {
            let entry = data.path().join(name);
            if entry.exists() {
                remove_file(&entry).unwrap();
            }
            symlink(&secret, &entry).unwrap();
            reject(&cfg);
            remove_file(&entry).unwrap();
            hard_link(&secret, &entry).unwrap();
            reject(&cfg);
            remove_file(&entry).unwrap();
        }
        let lock = data.path().join("ge-advisor.db.split.lock");
        remove_file(&lock).unwrap();
        symlink(&secret, &lock).unwrap();
        reject(&cfg);
        assert_eq!(metadata(&secret).unwrap().mode(), mode);
        assert_eq!(read(&secret).unwrap(), b"untouched");
    }

    #[test]
    fn incomplete_creation_is_private_and_removable() {
        let data = tempdir().unwrap();
        let backup = tempdir().unwrap();
        let cfg = config(data.path());
        db::initialize_storage(&cfg).unwrap();
        remove_file(db::account_path(&cfg)).unwrap();
        assert!(transfer(&cfg, Backup::Create, data.path(), backup.path(), owner()).is_err());
        let set = backup.path().join("set");
        assert!(set.join("accounts").is_dir());
        assert_eq!(metadata(&set).unwrap().mode() & 0o777, 0o700);
        assert!(!set.join("backup.json").exists());
    }

    #[test]
    fn links_never_redirect_ownership_or_restore() {
        let data = tempdir().unwrap();
        let backup = tempdir().unwrap();
        let outside = tempdir().unwrap();
        let cfg = config(data.path());
        let secret = outside.path().join("outside");
        write(&secret, "keep").unwrap();
        let mode = metadata(&secret).unwrap().mode();
        let set = backup.path().join("set");
        symlink(outside.path(), &set).unwrap();
        for operation in [Backup::Create, Backup::Restore] {
            assert!(transfer(&cfg, operation, data.path(), backup.path(), owner()).is_err());
        }
        remove_file(&set).unwrap();
        create_dir(&set).unwrap();
        let entry = set.join("market.db");
        symlink(&secret, &entry).unwrap();
        assert!(walk(&directory(&set).unwrap(), Some(owner()), 0).is_err());
        remove_file(&entry).unwrap();
        hard_link(&secret, &entry).unwrap();
        assert!(walk(&directory(&set).unwrap(), Some(owner()), 0).is_err());
        assert_eq!(metadata(&secret).unwrap().mode(), mode);
        assert_eq!(read(&secret).unwrap(), b"keep");
        assert!(data.path().read_dir().unwrap().next().is_none());
    }
}
