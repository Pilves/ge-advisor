//! Account-local preferences to keep an item. Two consecutive closed bars
//! must confirm an improvement before inviting a review.
use std::collections::{BTreeMap, BTreeSet};

use crate::{
    Result,
    wire::{Fields, immediate, spaced},
};
use ge_core::{features::BUCKET_5M as PERIOD, pynum::median};
use ge_store::{config::Config, quality};
use rusqlite::{Connection, OptionalExtension};
use serde_json::{Value, json};

const PREFIX: &str = "holding.watch.";
const LOOKBACK: i64 = 86400;
const MAX_AVERAGE: i64 = 1 << 53;

pub fn saved_entries(conn: &Connection) -> Result<Vec<(i64, String)>> {
    let mut stmt =
        conn.prepare_cached("SELECT key,value_json FROM settings WHERE key GLOB ? ORDER BY key")?;
    let mut rows = stmt.query([format!("{PREFIX}*")])?;
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        let key: String = row.get(0)?;
        if let Some(s) = key.strip_prefix(PREFIX)
            && s.bytes().all(|c| c.is_ascii_digit())
            && let Ok(id) = s.parse::<i64>()
        {
            out.push((id, row.get(1)?));
        }
    }
    Ok(out)
}

pub fn watched_ids(conn: &Connection) -> Result<BTreeSet<i64>> {
    Ok(saved_entries(conn)?.into_iter().map(|(id, _)| id).collect())
}

fn prices(
    conn: &Connection,
    item: i64,
    start: i64,
    now: i64,
    suspects: &BTreeSet<i64>,
) -> Result<Vec<(i64, f64)>> {
    let mut stmt = conn.prepare_cached(
        "SELECT b.ts,b.avg_high FROM bucket_5m b JOIN fetch_log f ON f.endpoint='5m' AND f.ts=b.ts
         WHERE b.item_id=? AND b.ts BETWEEN ? AND ? AND b.high_vol>0
         AND b.avg_high BETWEEN 1 AND ? AND f.http_status=200 AND f.n_items>0
         AND f.fetched_at BETWEEN b.ts AND ? ORDER BY b.ts",
    )?;
    let mut rows = stmt.query([item, start, now - PERIOD, MAX_AVERAGE, now])?;
    let mut out = vec![];
    while let Some(row) = rows.next()? {
        let ts = row.get(0)?;
        if !suspects.contains(&ts) {
            out.push((ts, row.get(1)?));
        }
    }
    Ok(out)
}

pub fn save(conn: &Connection, item: i64, now: i64, cfg: &Config) -> Result<()> {
    let start = cfg.model_epoch.max(now - LOOKBACK);
    let suspects = quality::suspect_buckets(conn, "5m", start, now, cfg.suspect_share)?;
    let prices = prices(conn, item, start, now, &suspects)?;
    let recent = prices
        .iter()
        .filter(|(ts, _)| now - (ts + PERIOD) <= 3 * PERIOD)
        .map(|p| p.1)
        .collect::<Vec<_>>();
    let changes = prices
        .windows(2)
        .filter(|p| p[1].0 - p[0].0 == PERIOD)
        .map(|p| (p[1].1 - p[0].1).abs())
        .collect::<Vec<_>>();
    let baseline =
        (recent.len() >= 2).then(|| recent.last().unwrap().max(median(&recent)).ceil() as i64);
    let noise = if changes.is_empty() {
        1
    } else {
        ((2. * median(&changes)).ceil() as i64).max(1)
    };
    let state = json!({"since":now,"baseline_gp":baseline,"noise_gp":noise});
    conn.execute(
        "INSERT INTO settings(key,value_json) VALUES(?,?)
         ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
        (format!("{PREFIX}{item}"), spaced(&state)?),
    )?;
    Ok(())
}

pub fn release(conn: &Connection, item: i64) -> Result<bool> {
    let remove = |c: &Connection| {
        let changed = c.execute(
            "DELETE FROM settings WHERE key=?",
            [format!("{PREFIX}{item}")],
        )? > 0;
        if changed {
            c.execute("DELETE FROM holding_dismissals WHERE item_id=?", [item])?;
        }
        Ok(changed)
    };
    if conn.is_autocommit() {
        immediate(conn, remove)
    } else {
        remove(conn)
    }
}

fn signal(state: &mut Value, prices: &[(i64, f64)], now: i64) {
    let new = &prices[prices.partition_point(|(ts, _)| *ts <= state.int("since"))..];
    let earlier = &new[..new.len().saturating_sub(2)];
    let reference = earlier
        .windows(2)
        .filter(|p| p[1].0 - p[0].0 == PERIOD)
        .map(|p| p[0].1.max(p[1].1).ceil() as i64)
        .chain(state["baseline_gp"].as_i64())
        .min();
    let current = prices
        .last()
        .filter(|(t, _)| now - (t + PERIOD) <= 2 * PERIOD)
        .map(|(_, gp)| gp.floor() as i64);
    let mut review = false;
    if current.is_some()
        && let Some(reference) = reference
        && let [.., (t, a), (u, b)] = new
    {
        review = u - t == PERIOD && b >= a && *a >= (reference + state.int("noise_gp")) as f64;
    }
    state["current_gp"] = current.into();
    state["reference_gp"] = reference.into();
    state["review"] = review.into();
}

pub fn plans(conn: &Connection, now: i64, cfg: &Config) -> Result<BTreeMap<i64, Value>> {
    let saved = saved_entries(conn)?;
    let mut result = BTreeMap::new();
    if saved.is_empty() {
        return Ok(result);
    }
    let start = cfg.model_epoch.max(now - LOOKBACK);
    let suspects = quality::suspect_buckets(conn, "5m", start, now, cfg.suspect_share)?;
    let mut lookup = conn.prepare_cached("SELECT name FROM items WHERE item_id=?")?;
    for (item, raw) in saved {
        let mut state: Value = serde_json::from_str(&raw)?;
        let from = start.max(state.int("since") - 3 * PERIOD);
        let prices = prices(conn, item, from, now, &suspects)?;
        let name: String = lookup
            .query_row([item], |r| r.get(0))
            .optional()?
            .unwrap_or_else(|| format!("Item {item}"));
        state["item_id"] = item.into();
        state["name"] = name.into();
        signal(&mut state, &prices, now);
        result.insert(item, state);
    }
    Ok(result)
}
