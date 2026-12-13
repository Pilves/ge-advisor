//! Small, bounded account-local memoization for the display-only panels.
//! Scope by the opened main database as well as the configured account.
//! Never cache private in-memory data or publish uncommitted results.
use std::{path::PathBuf, sync::Mutex};

use ge_core::model::Bucket;
use ge_store::{config::Config, db};
use rusqlite::{Connection, Row};
use serde_json::Value;

use crate::Result;

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Scope {
    path: String,
    account: PathBuf,
    market: String,
}

pub(crate) fn scope(conn: &Connection, cfg: &Config) -> Result<Option<Scope>> {
    if !conn.is_autocommit() {
        return Ok(None);
    }
    let Some(path) = conn.path().filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    Ok(Some(Scope {
        path: path.to_owned(),
        account: db::account_path(cfg),
        market: db::market_cache_identity(conn)?,
    }))
}

type Entry<T> = (Scope, Option<i64>, T, Value);
pub(crate) struct Cached<T>(Mutex<Option<Entry<T>>>);
impl<T: PartialEq> Cached<T> {
    pub const fn new() -> Self {
        Self(Mutex::new(None))
    }
    pub fn get(
        &self,
        conn: &Connection,
        cfg: &Config,
        key: T,
        compute: impl FnOnce() -> Result<Value>,
    ) -> Result<Value> {
        let Some(scope) = scope(conn, cfg)? else {
            return compute();
        };
        let newest = conn.query_row("SELECT max(event_id) FROM ge_bridge_events", [], |r| {
            r.get::<_, Option<i64>>(0)
        })?;
        if let Some((old, last, extra, value)) =
            self.0.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
            && *old == scope
            && *last == newest
            && *extra == key
        {
            return Ok(value.clone());
        }
        // Computation can read thousands of trades. Concurrent requests for
        // other accounts should not have to wait behind it.
        let result = compute()?;
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) =
            Some((scope, newest, key, result.clone()));
        Ok(result)
    }
}

pub(crate) fn bucket(r: &Row<'_>, at: usize) -> rusqlite::Result<Bucket> {
    Ok(Bucket {
        ts: r.get(at)?,
        avg_high: r.get(at + 1)?,
        high_vol: r.get(at + 2)?,
        avg_low: r.get(at + 3)?,
        low_vol: r.get(at + 4)?,
    })
}
