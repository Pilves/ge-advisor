//! Public credentials and account-local storage. The registry stores only
//! domain-separated token digests. Account data never enters the registry.
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use rand::Rng;
use rusqlite::{Connection, OptionalExtension, params};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::{Error, Result, config::Config, db, storage_split};

pub const REGISTRY_ID: i64 = 0x47455231;
pub const DEVICE_COOKIE: &str = "__Host-ge-device";
pub const DEVICE_SECONDS: i64 = 90 * 86400;
pub const RENEW_AFTER_SECONDS: i64 = 86400;
const ALPHABET: &[u8] = b"23456789ABCDEFGHJKMNPQRSTUVWXYZ";
pub const STORE_FULL: &str =
    "This account has reached its storage limit, so new game data is not being saved.";
pub const SERVER_FULL: &str = "The server is short of storage space, so new game data is not being saved. Saving resumes once space is freed.";
const SIGNUP_FULL: &str =
    "New accounts are paused while the server is short of storage space. Try again later.";

pub fn registry_path(cfg: &Config) -> PathBuf {
    cfg.db_path.with_file_name("account-registry.db")
}

fn deny(status: u16, message: &str) -> Error {
    Error::Access {
        status,
        message: message.into(),
    }
}

pub fn validate_folder_digest(digest: &str) -> Result<()> {
    if !lower_hex(digest, 64) {
        return Err(deny(400, "Choose a GE Bridge account folder."));
    }
    Ok(())
}

fn key(kind: &str, value: &str) -> Option<[u8; 32]> {
    if !(1..=100).contains(&value.len()) || !value.is_ascii() {
        return None;
    }
    let mut digest = Sha256::new();
    digest.update(kind.as_bytes());
    digest.update(b"/");
    if kind == "pair" {
        digest.update(value.replace('-', "").to_ascii_uppercase())
    } else {
        digest.update(value)
    }
    Some(digest.finalize().into())
}
fn lower_hex(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|c| c.is_ascii_digit() || matches!(c, b'a'..=b'f'))
}
pub fn visitor(store: &str) -> bool {
    lower_hex(store, 32)
}

pub fn account_config(cfg: &Config, store: &str) -> Result<Config> {
    if store == "default" {
        return Ok(cfg.clone());
    }
    if !visitor(store) {
        return Err(Error::invalid("Invalid registry store"));
    }
    Ok(Config {
        accounts_dir: Some(visitors_dir(cfg).join(store)),
        ..cfg.clone()
    })
}
pub fn visitors_dir(cfg: &Config) -> PathBuf {
    db::account_path(cfg).with_file_name("visitors")
}
pub fn checkins_enabled(cfg: &Config, store: &str) -> bool {
    cfg.checkin_dir.as_ref().is_some_and(|dir| {
        let fingerprint = hex::encode(Sha256::digest(format!("check-ins/v1/{store}")));
        dir.join("accounts").join(fingerprint).is_file()
    })
}

pub fn store_bytes(folder: &Path) -> Result<u64> {
    let mut n = 0;
    for name in ["default.db", "default.db-wal"] {
        match fs::metadata(folder.join(name)) {
            Ok(meta) => n += meta.len(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
    }
    Ok(n)
}
pub fn visitor_bytes(cfg: &Config) -> Result<u64> {
    let folder = visitors_dir(cfg);
    if !folder.try_exists()? {
        return Ok(0);
    }
    let mut total = 0;
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            total += store_bytes(&entry.path())?;
        }
    }
    Ok(total)
}
pub fn short_of_space(cfg: &Config, used: u64) -> Result<bool> {
    let disk = rustix::fs::statvfs(db::account_path(cfg).parent().unwrap())
        .map_err(std::io::Error::from)?;
    Ok(
        disk.f_bavail.saturating_mul(disk.f_frsize) < cfg.min_free_disk_bytes as u64
            || used >= cfg.visitor_budget_bytes as u64,
    )
}

fn provision(cfg: &Config, store: &str) -> Result<()> {
    let private = account_config(cfg, store)?;
    if !visitor(store) {
        return Err(Error::invalid("Historical account must already exist"));
    }
    let path = db::account_path(&private);
    let folder = path.parent().unwrap();
    let visitors = folder.parent().unwrap();
    storage_split::ensure_private_dir(visitors)?;
    if visitors.is_symlink() {
        return Err(Error::invalid("Invalid visitor directory"));
    }
    if short_of_space(cfg, visitor_bytes(cfg)?)? {
        return Err(deny(507, SIGNUP_FULL));
    }
    fs::DirBuilder::new().mode(0o700).create(folder)?;
    let result = (|| -> Result<()> {
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&path)?;
        db::initialize_account(&path, true)?;
        db::account_connection(&private)?;
        storage_split::sync_dir(folder)?;
        storage_split::sync_dir(visitors)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(folder);
    }
    result
}

#[derive(Default)]
pub struct Credentials {
    pub session: Option<String>,
    pub recovery: Option<String>,
}

pub struct Registry {
    path: PathBuf,
    signups: Mutex<BTreeMap<String, Vec<i64>>>,
    pub allow_registration: bool,
    pub max_accounts: Option<i64>,
}

fn lookup(conn: &Connection, kind: &str, token: &str, now: i64) -> Result<Option<String>> {
    let Some(k) = key(kind, token) else {
        return Ok(None);
    };
    Ok(conn.query_row("SELECT store FROM credentials WHERE token=? AND kind=? AND (expires IS NULL OR expires>?)",params![k,kind,now],|row|row.get(0)).optional()?)
}
fn issue(conn: &Connection, kind: &str, store: &str, now: i64) -> Result<String> {
    if kind == "device" {
        conn.execute("DELETE FROM credentials WHERE token IN (SELECT token FROM credentials WHERE store=? AND kind='device' ORDER BY created DESC,rowid DESC LIMIT -1 OFFSET 15)",[store])?;
    } else {
        conn.execute(
            "DELETE FROM credentials WHERE store=? AND kind=?",
            params![store, kind],
        )?;
    }
    let expires = match kind {
        "device" => Some(now + DEVICE_SECONDS),
        "pair" => Some(now + 300),
        "claim" => Some(now + 1800),
        _ => None,
    };
    let mut rng = rand::rng();
    let token = if kind == "pair" {
        let mut code: String = (0..8)
            .map(|_| ALPHABET[rng.random_range(0..ALPHABET.len())] as char)
            .collect();
        code.insert(4, '-');
        code
    } else {
        URL_SAFE_NO_PAD.encode(rng.random::<[u8; 32]>())
    };
    conn.execute(
        "INSERT INTO credentials VALUES(?,?,?,?,?)",
        params![key(kind, &token), kind, store, expires, now],
    )?;
    Ok(token)
}

fn new_device(conn: &Connection, store: &str, recover: bool, now: i64) -> Result<Credentials> {
    Ok(Credentials {
        session: Some(issue(conn, "device", store, now)?),
        recovery: recover
            .then(|| issue(conn, "recovery", store, now))
            .transpose()?,
    })
}

impl Registry {
    pub fn initialize(path: &Path) -> Result<Self> {
        storage_split::ensure_private_dir(path.parent().unwrap())?;
        OpenOptions::new()
            .create(true)
            .truncate(false)
            .mode(0o600)
            .write(true)
            .open(path)?;
        let conn = db::open(path, false, false)?;
        if !matches!(db::application_id(&conn)?, 0 | REGISTRY_ID) {
            return Err(Error::invalid("Expected a public account registry"));
        }
        conn.pragma_update(None, "journal_mode", "WAL")?;
        let tx = db::immediate(&conn)?;
        match db::application_id(&tx)? {
            REGISTRY_ID if db::version(&tx)? == 1 => (),
            0 if !tx
                .prepare("SELECT 1 FROM sqlite_schema LIMIT 1")?
                .exists([])? =>
            {
                tx.execute_batch("CREATE TABLE accounts (store TEXT PRIMARY KEY, folder_digest TEXT UNIQUE,created INTEGER NOT NULL) STRICT;
                    CREATE TABLE credentials (token BLOB PRIMARY KEY,kind TEXT NOT NULL,store TEXT NOT NULL REFERENCES accounts,expires INTEGER,created INTEGER NOT NULL) STRICT;
                    CREATE INDEX credentials_store ON credentials(store,kind,created);
                    INSERT INTO accounts VALUES ('default',NULL,0); PRAGMA user_version=1;")?;
                tx.pragma_update(None, "application_id", REGISTRY_ID)?;
            }
            _ => return Err(Error::invalid("Expected a public account registry")),
        }
        tx.execute_batch("CREATE TABLE IF NOT EXISTS deleted_visitors (store TEXT PRIMARY KEY, created INTEGER NOT NULL, pending INTEGER NOT NULL) STRICT")?;
        tx.commit()?;
        Ok(Self {
            path: path.to_owned(),
            signups: Mutex::default(),
            allow_registration: true,
            max_accounts: None,
        })
    }

    pub fn for_public(cfg: &Config, now: i64) -> Result<Self> {
        db::market_connection(cfg, true)?;
        let path = registry_path(cfg);
        let visitors = visitors_dir(cfg);
        if visitors.is_symlink() {
            return Err(Error::invalid("Invalid visitor directory"));
        }
        if !path.try_exists()? && visitors.try_exists()? {
            for entry in fs::read_dir(visitors)? {
                if entry?.path().join("default.db").try_exists()? {
                    return Err(Error::invalid(
                        "Missing registry for existing visitor accounts",
                    ));
                }
            }
        }
        let reg = Self::initialize(&path)?;
        for store in reg.pending_deletions()? {
            reg.erase(cfg, &store, now)?;
        }
        Ok(reg)
    }

    fn write<T>(&self, now: i64, f: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
        let conn = db::open(&self.path, false, false)?;
        let tx = db::immediate(&conn)?;
        tx.execute("DELETE FROM credentials WHERE expires<=?", [now])?;
        let value = f(&tx)?;
        tx.execute(
            "DELETE FROM deleted_visitors WHERE pending=0 AND created<=?",
            [now - 3600],
        )?;
        tx.commit()?;
        Ok(value)
    }

    fn resolve(&self, kind: &str, value: &str, now: i64) -> Result<Option<String>> {
        if value.is_empty() {
            return Ok(None);
        }
        lookup(&db::open(&self.path, true, false)?, kind, value, now)
    }
    pub fn device(&self, token: &str, now: i64) -> Result<Option<String>> {
        self.resolve("device", token, now)
    }
    pub fn collector(&self, token: &str, now: i64) -> Result<Option<String>> {
        self.resolve("collector", token, now)
    }
    pub fn session(&self, token: &str, now: i64) -> Result<Option<(String, bool)>> {
        let Some(k) = key("device", token) else {
            return Ok(None);
        };
        let conn = db::open(&self.path, true, false)?;
        Ok(conn.query_row("SELECT store,expires FROM credentials WHERE token=? AND kind='device' AND expires>?",params![k,now],
            |r|Ok((r.get(0)?,r.get::<_,i64>(1)?-now<=DEVICE_SECONDS-RENEW_AFTER_SECONDS))).optional()?)
    }

    pub fn renew(&self, token: &str, now: i64) -> Result<bool> {
        let Some(k) = key("device", token) else {
            return Ok(false);
        };
        self.write(now,|conn|Ok(conn.execute("UPDATE credentials SET expires=? WHERE token=? AND kind='device' AND expires>? AND expires<=?",
            params![now+DEVICE_SECONDS,k,now,now+DEVICE_SECONDS-RENEW_AFTER_SECONDS])?==1))
    }

    pub fn use_device(&self, token: &str, now: i64) -> Result<(Option<String>, bool)> {
        let Some((store, due)) = self.session(token, now)? else {
            return Ok((None, false));
        };
        if due && !self.renew(token, now)? {
            return Ok((self.device(token, now)?, false));
        }
        Ok((Some(store), due))
    }
    pub fn matches(&self, store: &str, digest: &str) -> Result<bool> {
        if !lower_hex(digest, 64) {
            return Ok(false);
        }
        let conn = db::open(&self.path, true, false)?;
        Ok(conn
            .prepare("SELECT 1 FROM accounts WHERE store=? AND folder_digest=?")?
            .exists(params![store, digest])?)
    }

    pub fn owner_claim(&self, now: i64) -> Result<String> {
        self.write(now, |conn| {
            if conn
                .prepare(
                    "SELECT 1 FROM accounts WHERE store='default' AND folder_digest IS NOT NULL",
                )?
                .exists([])?
            {
                return Err(deny(409, "The historical account has already been linked."));
            }
            issue(conn, "claim", "default", now)
        })
    }

    pub fn owner_recovery(&self, now: i64) -> Result<String> {
        self.write(now, |conn| {
            if !conn
                .prepare(
                    "SELECT 1 FROM accounts WHERE store='default' AND folder_digest IS NOT NULL",
                )?
                .exists([])?
            {
                return Err(deny(
                    409,
                    "Link the historical account before recovering it.",
                ));
            }
            issue(conn, "recovery", "default", now)
        })
    }

    pub fn connect(
        &self,
        cfg: &Config,
        digest: &str,
        device: &str,
        claim: &str,
        client: Option<&str>,
        now: i64,
    ) -> Result<Credentials> {
        validate_folder_digest(digest)?;
        self.write(now,|conn|{
            let found:Option<String>=conn.query_row("SELECT store FROM accounts WHERE folder_digest=?",[digest],|r|r.get(0)).optional()?;
            let known=lookup(conn,"device",device,now)?;
            if !claim.is_empty(){
                if lookup(conn,"claim",claim,now)?.as_deref()!=Some("default"){
                    return Err(deny(403,"The owner setup link is invalid or has expired."))
                }
                // A visitor who used this folder before the claim keeps their own store.
                conn.execute("UPDATE accounts SET folder_digest=NULL WHERE folder_digest=?",[digest])?;
                conn.execute("UPDATE accounts SET folder_digest=? WHERE store='default'",[digest])?;
                conn.execute("DELETE FROM credentials WHERE kind='claim'",[])?;
                return new_device(conn,"default",true,now)
            }
            if found.is_some(){
                if known==found{return Ok(Credentials::default())}
                return Err(deny(403,"This folder is already linked. Use a pairing code or recovery key."))
            }
            if known.is_some(){return Err(deny(409,"This browser is linked to another account. Sign out first."))}
            let (count,recent):(i64,i64)=conn.query_row("SELECT count(*), count(*) FILTER (WHERE created>?1) + (SELECT count(*) FROM deleted_visitors WHERE created>?1) FROM accounts WHERE store!='default'",[now-3600],|r|Ok((r.get(0)?,r.get(1)?)))?;
            if !self.allow_registration || self.max_accounts.is_some_and(|cap|count>=cap) || recent>=if client.is_some(){30}else{10}{
                return Err(deny(429,"New accounts are temporarily unavailable."))
            }
            let mut signups=self.signups.lock().unwrap_or_else(|e|e.into_inner());
            signups.retain(|_,times|{times.retain(|&t|t>now-3600);!times.is_empty()});
            if client.is_some_and(|addr|signups.get(addr).is_some_and(|times| times.len()>=3)){
                return Err(deny(429,"Too many new accounts from your network in the last hour. Try again later."))
            }
            let store=hex::encode(rand::random::<[u8;16]>());
            conn.execute("INSERT INTO accounts VALUES(?,?,?)",params![store,digest,now])?;
            provision(cfg,&store)?;
            let credentials=new_device(conn,&store,true,now)?;
            if let Some(addr)=client{signups.entry(addr.into()).or_default().push(now)}
            Ok(credentials)
        })
    }

    pub fn issue(&self, device: &str, kind: &str, now: i64) -> Result<String> {
        if !matches!(kind, "pair" | "collector" | "recovery") {
            return Err(Error::invalid("Unknown credential kind"));
        }
        self.write(now, |conn| {
            let store = lookup(conn, "device", device, now)?
                .ok_or_else(|| deny(401, "Connect this browser first."))?;
            issue(conn, kind, &store, now)
        })
    }
    pub fn redeem(&self, code: &str, kind: &str, now: i64) -> Result<Credentials> {
        if !matches!(kind, "pair" | "recovery") {
            return Err(Error::invalid("Unknown credential kind"));
        }
        self.write(now,|conn|{
            let store=lookup(conn,kind,code,now)?.ok_or_else(||deny(403,"The code or recovery key is invalid or has expired."))?;
            conn.execute("DELETE FROM credentials WHERE token=?",[key(kind,code)])?;
            if kind=="recovery"{
                conn.execute("DELETE FROM credentials WHERE store=? AND kind IN ('device','pair','collector')",[&store])?;
            }
            new_device(conn,&store,kind=="recovery",now)
        })
    }

    pub fn logout(&self, device: &str, now: i64) -> Result<()> {
        self.write(now, |conn| {
            conn.execute(
                "DELETE FROM credentials WHERE token=? AND kind='device'",
                [key("device", device)],
            )?;
            Ok(())
        })
    }
    pub fn revoke_collector(&self, device: &str, now: i64) -> Result<()> {
        self.write(now, |conn| {
            let store = lookup(conn, "device", device, now)?
                .ok_or_else(|| deny(401, "Connect this browser first."))?;
            conn.execute(
                "DELETE FROM credentials WHERE store=? AND kind='collector'",
                [store],
            )?;
            Ok(())
        })
    }

    pub fn delete_visitor(&self, device: &str, store: &str, now: i64) -> Result<()> {
        self.write(now, |conn| {
            if lookup(conn, "device", device, now)?.as_deref() != Some(store) {
                return Err(deny(401, "Connect this browser first."));
            }
            if !visitor(store) {
                return Err(deny(403, "The historical account cannot be deleted here."));
            }
            conn.execute(
                "INSERT INTO deleted_visitors SELECT store,created,1 FROM accounts WHERE store=?",
                [store],
            )?;
            conn.execute("DELETE FROM credentials WHERE store=?", [store])?;
            conn.execute("DELETE FROM accounts WHERE store=?", [store])?;
            Ok(())
        })
    }

    pub fn pending_deletions(&self) -> Result<Vec<String>> {
        let conn = db::open(&self.path, true, false)?;
        Ok(conn
            .prepare("SELECT store FROM deleted_visitors WHERE pending=1")?
            .query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?)
    }

    /// The caller has drained all requests for this visitor. Keep the backup
    /// lock until an interrupted deletion has been durably marked complete.
    pub fn erase(&self, cfg: &Config, store: &str, now: i64) -> Result<()> {
        if !visitor(store) || !self.pending_deletions()?.iter().any(|id| id == store) {
            return Err(Error::invalid("Unrecognized pending deletion"));
        }
        let gate = fs::File::open(storage_split::sibling(&cfg.db_path, ".split.lock"))?;
        gate.lock()?;
        let root = visitors_dir(cfg);
        if root.is_symlink() {
            return Err(Error::invalid("Invalid visitor directory"));
        }
        let folder = root.join(store);
        if folder.try_exists()? {
            fs::remove_dir_all(folder)?;
            storage_split::sync_dir(&root)?;
        }
        self.write(now, |conn| {
            conn.execute(
                "UPDATE deleted_visitors SET pending=0 WHERE store=?",
                [store],
            )?;
            Ok(())
        })
    }
}
