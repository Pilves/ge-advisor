//! Writes for the single market ingester. Price rows and a bucket's fetch evidence are
//! committed together so readers can invalidate their caches on fetch_log alone.

use ge_core::model::{Gp, Ts};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;

use crate::{Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Period {
    FiveMin,
    OneHour,
}

impl Period {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FiveMin => "5m",
            Self::OneHour => "1h",
        }
    }

    pub const fn seconds(self) -> i64 {
        match self {
            Self::FiveMin => 300,
            Self::OneHour => 3600,
        }
    }

    pub fn check_ts(self, ts: i64) -> Result<()> {
        if ts % self.seconds() != 0 {
            return Err(Error::Invalid(format!(
                "{} timestamp {ts} is not divisible by {}",
                self.as_str(),
                self.seconds()
            )));
        }
        Ok(())
    }
}

impl TryFrom<&str> for Period {
    type Error = Error;

    fn try_from(period: &str) -> Result<Self> {
        match period {
            "5m" => Ok(Self::FiveMin),
            "1h" => Ok(Self::OneHour),
            _ => Err(Error::Invalid(format!("unknown period {period:?}"))),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ItemRow {
    pub item_id: i64,
    pub name: String,
    pub members: bool,
    pub buy_limit: Option<i64>,
    pub lowalch: Option<i64>,
    pub highalch: Option<i64>,
    pub value: Option<i64>,
    pub icon: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct LatestRow {
    pub item_id: i64,
    pub high: Option<Gp>,
    pub high_time: Option<Ts>,
    pub low: Option<Gp>,
    pub low_time: Option<Ts>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct BucketRow {
    pub item_id: i64,
    pub avg_high: Option<f64>,
    pub high_vol: i64,
    pub avg_low: Option<f64>,
    pub low_vol: i64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PollState {
    pub endpoint: String,
    pub last_ok_at: Option<i64>,
    pub last_error: Option<String>,
    pub etag: Option<String>,
}

pub fn upsert_items(conn: &Connection, rows: &[ItemRow], updated_at: i64) -> Result<usize> {
    let tx = conn.unchecked_transaction()?;
    let mut stmt = tx.prepare(
        "INSERT INTO items
         (item_id, name, members, buy_limit, lowalch, highalch, value, icon, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT (item_id) DO UPDATE SET
            name = excluded.name, members = excluded.members, buy_limit = excluded.buy_limit,
            lowalch = excluded.lowalch, highalch = excluded.highalch, value = excluded.value,
            icon = coalesce(excluded.icon, items.icon), updated_at = excluded.updated_at",
    )?;
    let mut changed = 0;
    for row in rows {
        changed += stmt.execute(params![
            row.item_id,
            row.name,
            row.members,
            row.buy_limit,
            row.lowalch,
            row.highalch,
            row.value,
            row.icon,
            updated_at,
        ])?;
    }
    drop(stmt);
    tx.commit()?;
    Ok(changed)
}

pub fn upsert_latest(conn: &Connection, rows: &[LatestRow], fetched_at: Ts) -> Result<usize> {
    let tx = conn.unchecked_transaction()?;
    let mut stmt = tx.prepare(
        "INSERT INTO latest (item_id, high, high_time, low, low_time, fetched_at)
         VALUES (?, ?, ?, ?, ?, ?)
         ON CONFLICT (item_id) DO UPDATE SET
            high = excluded.high, high_time = excluded.high_time, low = excluded.low,
            low_time = excluded.low_time, fetched_at = excluded.fetched_at",
    )?;
    let mut changed = 0;
    for row in rows {
        changed += stmt.execute(params![
            row.item_id,
            row.high.map(Gp::get),
            row.high_time.map(|t| t.0),
            row.low.map(Gp::get),
            row.low_time.map(|t| t.0),
            fetched_at.0,
        ])?;
    }
    drop(stmt);
    tx.commit()?;
    Ok(changed)
}

/// Return (inserted, revised). New rows on a repoll are revisions too. An identical
/// re-read is neither, including rows with an absent side.
pub fn upsert_buckets(
    conn: &Connection,
    period: &str,
    ts: i64,
    rows: &[BucketRow],
    fetched_at: Option<i64>,
    repolled: bool,
) -> Result<(i64, i64)> {
    let period = Period::try_from(period)?;
    period.check_ts(ts)?;
    let table = format!("bucket_{}", period.as_str());
    let count = format!("SELECT count(*) FROM {table} WHERE ts = ?");
    // Acquire the write lock before counting. A failed fetch_log upsert rolls back the lot.
    let tx = crate::db::immediate(conn)?;
    let before: i64 = tx.query_row(&count, [ts], |r| r.get(0))?;
    let mut stmt = tx.prepare(&format!(
        "INSERT INTO {table} (ts, item_id, avg_high, high_vol, avg_low, low_vol)
         VALUES (?, ?, ?, ?, ?, ?)
         ON CONFLICT (ts, item_id) DO UPDATE SET
            avg_high = excluded.avg_high, high_vol = excluded.high_vol,
            avg_low = excluded.avg_low, low_vol = excluded.low_vol
         WHERE ({table}.avg_high, {table}.high_vol, {table}.avg_low, {table}.low_vol)
            IS NOT (excluded.avg_high, excluded.high_vol, excluded.avg_low, excluded.low_vol)"
    ))?;
    let mut changed = 0;
    for row in rows {
        changed += stmt.execute(params![
            ts,
            row.item_id,
            row.avg_high,
            row.high_vol,
            row.avg_low,
            row.low_vol,
        ])?;
    }
    drop(stmt);
    let after: i64 = tx.query_row(&count, [ts], |r| r.get(0))?;
    let changed = changed as i64;
    let inserted = after - before;
    let revised = if repolled {
        changed
    } else {
        changed - inserted
    };
    if let Some(at) = fetched_at {
        record_fetch(
            &tx,
            period.as_str(),
            ts,
            at,
            200,
            rows.len() as i64,
            revised as i64,
        )?;
    }
    tx.commit()?;
    Ok((inserted, revised))
}

/// A single statement, usable both inside the bucket transaction and on its own for
/// buckets that settled empty. Revision counts are cumulative across observations.
pub fn record_fetch(
    conn: &Connection,
    endpoint: &str,
    ts: i64,
    fetched_at: i64,
    http_status: i64,
    n_items: i64,
    revised: i64,
) -> Result<()> {
    conn.execute(
        "INSERT INTO fetch_log (endpoint, ts, fetched_at, http_status, n_items, revised)
         VALUES (?, ?, ?, ?, ?, ?)
         ON CONFLICT (endpoint, ts) DO UPDATE SET
            fetched_at = excluded.fetched_at, http_status = excluded.http_status,
            n_items = excluded.n_items, revised = fetch_log.revised + excluded.revised",
        params![endpoint, ts, fetched_at, http_status, n_items, revised],
    )?;
    Ok(())
}

pub fn get_poll_state(conn: &Connection, endpoint: &str) -> Result<Option<PollState>> {
    Ok(conn
        .query_row(
            "SELECT endpoint, last_ok_at, last_error, etag FROM poll_state WHERE endpoint = ?",
            [endpoint],
            |r| {
                Ok(PollState {
                    endpoint: r.get(0)?,
                    last_ok_at: r.get(1)?,
                    last_error: r.get(2)?,
                    etag: r.get(3)?,
                })
            },
        )
        .optional()?)
}

/// Leave omitted values alone, except that a success clears a previous error.
pub fn set_poll_state(
    conn: &Connection,
    endpoint: &str,
    ok_at: Option<i64>,
    error: Option<&str>,
    etag: Option<&str>,
) -> Result<()> {
    conn.execute(
        "INSERT INTO poll_state (endpoint, last_ok_at, last_error, etag)
         VALUES (?, ?, ?, ?)
         ON CONFLICT (endpoint) DO UPDATE SET
            last_ok_at = coalesce(excluded.last_ok_at, last_ok_at),
            last_error = CASE
                WHEN excluded.last_error IS NOT NULL THEN excluded.last_error
                WHEN excluded.last_ok_at IS NOT NULL THEN NULL
                ELSE last_error
            END,
            etag = coalesce(excluded.etag, etag)",
        params![endpoint, ok_at, error, etag],
    )?;
    Ok(())
}

pub fn prune_5m(conn: &Connection, older_than_ts: i64) -> Result<usize> {
    let tx = conn.unchecked_transaction()?;
    let deleted = tx.execute("DELETE FROM bucket_5m WHERE ts < ?", [older_than_ts])?;
    tx.execute(
        "DELETE FROM fetch_log WHERE endpoint = '5m' AND ts < ?",
        [older_than_ts],
    )?;
    tx.commit()?;
    Ok(deleted)
}
