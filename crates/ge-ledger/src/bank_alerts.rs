//! Unusually high buyer prices for observed banked items.
use std::collections::{BTreeMap, BTreeSet};

use crate::{Result, bank_snapshot, wire::Fields};
use ge_core::{
    filters::UNTRADEABLE_BOND,
    pynum::{median, round},
    tax::{net_proceeds, off_round_ask},
};
use ge_store::{config::Config, quality};
use indexmap::IndexMap;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};

pub fn find(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    recent_ts: &[i64],
    exempt: &BTreeSet<i64>,
) -> Result<(Option<Value>, Vec<Value>)> {
    let bank = bank_snapshot::load(conn)?;
    let Some(snapshot) = &bank else {
        return Ok((bank, vec![]));
    };
    let quantities = snapshot
        .list("items")
        .iter()
        .filter(|i| !matches!(i.int("item_id"), 995 | 13204 | UNTRADEABLE_BOND))
        .map(|i| (i.int("item_id"), i.int("qty")))
        .collect::<BTreeMap<_, _>>();
    let recent = recent_ts
        .iter()
        .copied()
        .filter(|&t| t >= cfg.model_epoch.max(now - 1800))
        .collect::<Vec<_>>();
    if quantities.is_empty() || recent.is_empty() {
        return Ok((bank, vec![]));
    }
    let mut current = BTreeMap::<i64, Vec<f64>>::new();
    let mut query = conn.prepare_cached(
        "SELECT item_id,avg_high FROM bucket_5m
         WHERE item_id IN (SELECT value FROM json_each(?))
           AND ts IN (SELECT value FROM json_each(?)) AND avg_high>0 AND high_vol>0",
    )?;
    let mut rows = query.query((
        serde_json::to_string(&quantities.keys().collect::<Vec<_>>())?,
        serde_json::to_string(&recent)?,
    ))?;
    while let Some(row) = rows.next()? {
        current.entry(row.get(0)?).or_default().push(row.get(1)?);
    }
    if current.is_empty() {
        return Ok((bank, vec![]));
    }
    let start = cfg.model_epoch.max(now - 7 * 86400);
    let stop = now - 3 * 3600;
    let suspects = quality::suspect_buckets(conn, "1h", start, stop, cfg.suspect_share)?;
    let mut base = IndexMap::<i64, Vec<(i64, f64)>>::new();
    let mut query = conn.prepare_cached(
        "SELECT item_id,ts,avg_high FROM bucket_1h
         WHERE item_id IN (SELECT value FROM json_each(?))
           AND ts>=? AND ts<=? AND avg_high>0 AND high_vol>0",
    )?;
    let mut rows = query.query(params![
        serde_json::to_string(&current.keys().collect::<Vec<_>>())?,
        start,
        stop
    ])?;
    while let Some(row) = rows.next()? {
        let ts = row.get(1)?;
        if !suspects.contains(&ts) {
            base.entry(row.get(0)?).or_default().push((ts, row.get(2)?));
        }
    }
    let mut result = Vec::new();
    let mut lookup = conn.prepare_cached("SELECT name FROM items WHERE item_id=?")?;
    for (id, series) in base {
        if series.len() < 24 {
            continue;
        }
        let newest = series.iter().map(|r| r.0).max().unwrap();
        let oldest = series.iter().map(|r| r.0).min().unwrap();
        if newest - oldest < 48 * 3600 || newest < now - 6 * 3600 {
            continue;
        }
        let normal = median(&series.iter().map(|r| r.1).collect::<Vec<_>>());
        let observed = median(&current[&id]);
        if !(1.0..=(1u64 << 53) as f64).contains(&normal)
            || !(1.0..=(1u64 << 53) as f64).contains(&observed)
            || observed < normal * 1.2
        {
            continue;
        }
        let ask = off_round_ask((round(observed) - 1).max(1), exempt.contains(&id));
        let Some(name) = lookup
            .query_row([id], |r| r.get::<_, String>(0))
            .optional()?
        else {
            continue;
        };
        let Some(proceeds) = quantities[&id].checked_mul(net_proceeds(ask, exempt.contains(&id)))
        else {
            // Keep the bank snapshot and other alerts available even when
            // this stack's total would not fit a GP amount.
            continue;
        };
        result.push(json!({"item_id":id,"name":name,"qty":quantities[&id],"ask":ask,"usual":normal,"increase":observed/normal-1.0,"proceeds":proceeds}));
    }
    result.sort_by(|a, b| {
        b["increase"]
            .as_f64()
            .unwrap()
            .total_cmp(&a["increase"].as_f64().unwrap())
    });
    Ok((bank, result))
}
