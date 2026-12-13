//! Observed exposure and the GE four-hour allowance. Snapshot and event
//! attribution share a read transaction. Pool each shared family only once.
use crate::{Error, Result};
use ge_core::model::Params;
use ge_ledger::{allowance_events, bridge_views, ge_bridge, ge_events, observed_buys::WINDOW};
use ge_store::reference_data::{BuyLimitGroup, load_buy_limit_groups};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct BuyLimitRow {
    pub item_id: i64,
    pub item_ids: Vec<i64>,
    pub name: String,
    pub group_name: Option<String>,
    pub limit: Option<i64>,
    pub observed_qty: i64,
    pub source: String,
    pub source_as_of: Option<i64>,
    pub used: i64,
    pub remaining: Option<i64>,
    pub observed_clear_by: Option<i64>,
    pub next_release_at: Option<i64>,
    pub next_release_qty: Option<i64>,
    pub active_observed_buy: bool,
    pub overlap_possible: bool,
}

fn int(row: &Value, key: &'static str) -> Result<i64> {
    row[key].as_i64().ok_or(Error::Corrupt(key))
}

fn slots(snapshot: &Value) -> &[Value] {
    snapshot["slots"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
}

fn active_observed(snapshot: &Value) -> impl Iterator<Item = &Value> {
    slots(snapshot)
        .iter()
        .filter(|s| snapshot["ge_loaded"] == true && s["seen"] == true && s["state"] == "BUYING")
}

fn expand_group_items(mut ids: BTreeSet<i64>) -> BTreeSet<i64> {
    for group in load_buy_limit_groups() {
        if group.item_ids.iter().any(|id| ids.contains(id)) {
            ids.extend(&group.item_ids);
        }
    }
    ids
}

pub(super) fn groups() -> BTreeMap<i64, &'static BuyLimitGroup> {
    load_buy_limit_groups()
        .iter()
        .flat_map(|group| group.item_ids.iter().map(move |&id| (id, group)))
        .collect()
}

/// Only a positive limit matched by every member of a verified family can
/// be used to size a trade. A missing catalog entry invalidates the family.
pub(super) fn group_limits(conn: &Connection) -> Result<BTreeMap<i64, Option<i64>>> {
    let families = load_buy_limit_groups();
    let members: Vec<_> = families.iter().flat_map(|g| &g.item_ids).collect();
    let catalog: BTreeMap<i64, Option<i64>> = conn
        .prepare_cached(
            "SELECT item_id,buy_limit FROM items WHERE item_id IN (SELECT value FROM json_each(?))",
        )?
        .query_map([serde_json::to_string(&members)?], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })?
        .collect::<rusqlite::Result<_>>()?;
    Ok(families
        .iter()
        .map(|g| {
            let first = g
                .item_ids
                .first()
                .and_then(|id| catalog.get(id))
                .copied()
                .flatten();
            let limit = first.filter(|&limit| {
                limit > 0
                    && g.item_ids
                        .iter()
                        .all(|i| catalog.get(i) == Some(&Some(limit)))
            });
            (g.group_id, limit)
        })
        .collect())
}

/// Stale and logged-out slots still block a competing buy. Outstanding
/// events cover slots not yet reflected in a partial bridge snapshot.
pub fn active_buy_items(conn: &Connection, now: i64) -> Result<BTreeSet<i64>> {
    let observed = ge_bridge::load(conn, now)?;
    let mut active = ge_events::unconfirmed_buys(conn, observed.as_ref(), now)?.items;
    if let Some(snapshot) = observed.as_ref() {
        for slot in active_observed(snapshot) {
            active.insert(int(slot, "item_id")?);
        }
    }
    Ok(expand_group_items(active))
}

pub fn held_item_ids(conn: &Connection, now: i64, rebuy_h: f64) -> Result<BTreeSet<i64>> {
    let mut held = BTreeSet::new();
    let Some(snapshot) = ge_bridge::load(conn, now)? else {
        return Ok(held);
    };
    let stale = snapshot["fresh"] != true;
    if stale || rebuy_h > 0.0 {
        let cutoff = now as f64 - rebuy_h * 3600.0;
        let holdings = bridge_views::holdings(conn, Some(&snapshot), now, &BTreeSet::new())?;
        for row in holdings["rows"].as_array().into_iter().flatten() {
            if stale || row["bought_ts"].as_f64().is_some_and(|ts| ts <= cutoff) {
                held.insert(int(row, "item_id")?);
            }
        }
    }
    if snapshot["ge_loaded"] == true {
        for slot in slots(&snapshot).iter().filter(|s| s["seen"] == true) {
            let unsold = match slot["state"].as_str() {
                Some("BOUGHT" | "CANCELLED_BUY") => int(slot, "filled")? > 0,
                Some("SELLING" | "CANCELLED_SELL") => int(slot, "qty")? > int(slot, "filled")?,
                _ => false,
            };
            if unsold {
                held.insert(int(slot, "item_id")?);
            }
        }
    }
    Ok(expand_group_items(held))
}

pub fn free_slots(conn: &Connection, params: &Params, now: Option<i64>) -> Result<i64> {
    let capacity = if params.members {
        params.slots
    } else {
        params.slots.min(3)
    };
    let Some(now) = now else {
        return Ok(capacity.max(0));
    };
    let Some(snapshot) = ge_bridge::load(conn, now)? else {
        return Ok(capacity.max(0));
    };
    let complete = snapshot["slots_known"] == true;
    let exact = complete
        || !ge_events::unconfirmed_buys(conn, Some(&snapshot), now)?
            .slots
            .is_empty();
    let mut n = 0;
    for slot in slots(&snapshot) {
        if int(slot, "slot")? >= capacity {
            continue;
        }
        if !complete && (snapshot["ge_loaded"] != true || slot["seen"] != true) {
            continue;
        }
        if (slot["state"] == "EMPTY") == exact {
            n += 1;
        }
    }
    Ok(if exact { n } else { (capacity - n).max(0) })
}

pub(super) fn limit_values(
    report: &[BuyLimitRow],
    field: impl Fn(&BuyLimitRow) -> Option<i64>,
) -> BTreeMap<i64, i64> {
    report
        .iter()
        .filter_map(|row| field(row).filter(|v| *v != 0).map(|v| (&row.item_ids, v)))
        .flat_map(|(ids, v)| ids.iter().map(move |&id| (id, v)))
        .collect()
}

pub fn load_limit_used(conn: &Connection, now: i64) -> Result<BTreeMap<i64, i64>> {
    Ok(limit_values(&buy_limit_report(conn, now, &[])?, |r| {
        Some(r.used)
    }))
}

fn add(counter: &mut i64, count: i64) -> Result<()> {
    *counter = counter.checked_add(count).ok_or(Error::Overflow)?;
    Ok(())
}

pub fn buy_limit_report(
    conn: &Connection,
    now: i64,
    include_items: &[i64],
) -> Result<Vec<BuyLimitRow>> {
    if !conn.is_autocommit() {
        return report(conn, now, include_items);
    }
    let read = conn.unchecked_transaction()?;
    let result = report(&read, now, include_items)?;
    read.commit()?;
    Ok(result)
}

fn report(conn: &Connection, now: i64, include_items: &[i64]) -> Result<Vec<BuyLimitRow>> {
    let snapshot = ge_bridge::load(conn, now)?;
    let observations = ge_bridge::buy_observations(conn, now)?;
    let covered = allowance_events::covered_to(
        conn,
        now,
        WINDOW,
        ge_bridge::MAX_AGE,
        &observations,
        snapshot.as_ref(),
    )?;
    let mut timed = BTreeMap::<i64, Vec<(i64, i64)>>::new();
    let mut uncertain = BTreeSet::new();
    if covered.is_some() {
        let mut stmt=conn.prepare_cached(
            "SELECT item_id,qty,ts+? AS expires_at FROM event_fills WHERE side='buy' AND ts>? AND ts<=?"
        )?;
        let mut rows = stmt.query((WINDOW, now - WINDOW, now))?;
        while let Some(row) = rows.next()? {
            timed
                .entry(row.get(0)?)
                .or_default()
                .push((row.get(2)?, row.get(1)?));
        }
    } else {
        for row in &observations {
            let id = int(row, "item_id")?;
            timed
                .entry(id)
                .or_default()
                .push((int(row, "expires_at")?, int(row, "qty")?));
            if row["uncertain"] == true {
                uncertain.insert(id);
            }
        }
    }
    let mut active = BTreeSet::new();
    if let Some(snapshot) = snapshot.as_ref().filter(|s| s["fresh"] == true) {
        for slot in active_observed(snapshot) {
            active.insert(int(slot, "item_id")?);
        }
    }
    let ids: BTreeSet<_> = timed
        .keys()
        .chain(&active)
        .chain(include_items)
        .copied()
        .collect();
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let by_item = groups();
    let shared = group_limits(conn)?;
    let catalog:BTreeMap<i64,(String,Option<i64>)>=conn.prepare_cached(
        "SELECT item_id,name,buy_limit FROM items WHERE item_id IN (SELECT value FROM json_each(?))"
    )?.query_map([serde_json::to_string(&ids)?],|r|Ok((r.get(0)?,(r.get(1)?,r.get(2)?))))?.collect::<rusqlite::Result<_>>()?;
    let as_of = covered.or_else(|| snapshot.as_ref().and_then(|s| s["saved_at"].as_i64()));
    let mut emitted = BTreeSet::new();
    let mut result = Vec::new();
    for id in ids {
        let (item_id, item_ids, name, group_name, limit) = if let Some(group) = by_item.get(&id) {
            if !emitted.insert(group.group_id) {
                continue;
            }
            (
                group.group_id,
                group.item_ids.clone(),
                group.name.clone(),
                Some(group.name.clone()),
                shared[&group.group_id],
            )
        } else {
            let (name, limit) = catalog
                .get(&id)
                .cloned()
                .unwrap_or_else(|| (format!("Item {id}"), None));
            (id, vec![id], name, None, limit.filter(|v| *v > 0))
        };
        let mut expiries = BTreeMap::<i64, i64>::new();
        let mut seen = 0;
        for member in &item_ids {
            for &(expiry, qty) in timed.get(member).into_iter().flatten() {
                add(expiries.entry(expiry).or_default(), qty)?;
                add(&mut seen, qty)?;
            }
        }
        let active_observed_buy = item_ids.iter().any(|id| active.contains(id));
        let overlap_possible = item_ids.iter().any(|id| uncertain.contains(id));
        let used = if active_observed_buy {
            seen.max(limit.unwrap_or(0))
        } else {
            seen
        };
        let remaining = limit.map(|v| (v - used).max(0));
        let mut next_release_at = None;
        let mut next_release_qty = None;
        if let (Some(limit), Some(remaining), false) = (limit, remaining, active_observed_buy) {
            let mut future = used;
            for (&expiry, &qty) in &expiries {
                future -= qty;
                let released = (limit - future).max(0) - remaining;
                if released > 0 {
                    next_release_at = Some(expiry);
                    next_release_qty = Some(released);
                    break;
                }
            }
        }
        result.push(BuyLimitRow {
            item_id,
            item_ids,
            name,
            group_name,
            limit,
            observed_qty: seen,
            source: if covered.is_some() {
                "events"
            } else {
                "snapshot"
            }
            .into(),
            source_as_of: as_of,
            used,
            remaining,
            observed_clear_by: limit.and_then(|_| expiries.keys().next_back().copied()),
            next_release_at,
            next_release_qty,
            active_observed_buy,
            overlap_possible,
        });
    }
    Ok(result)
}

/// Incomplete event coverage still proves exact purchases. Avoid counting
/// the same purchase twice by taking the larger count per item before pooling.
pub(super) fn day_limit_used(
    conn: &Connection,
    now: i64,
    report: &[BuyLimitRow],
) -> Result<BTreeMap<i64, i64>> {
    let mut used = limit_values(report, |r| Some(r.used));
    if report.first().is_some_and(|r| r.source == "events") {
        return Ok(used);
    }
    let exact: BTreeMap<i64, i64> = conn
        .prepare_cached(
            "SELECT f.item_id,sum(f.qty) FROM event_fills f
         JOIN ge_bridge_events g USING(event_id) JOIN event_offers o USING(offer_id)
         WHERE f.side='buy' AND f.basis='exact'
         AND f.ts>? AND f.ts<=? AND g.received_at<=? AND g.type='fill'
         AND o.placed_ts IS NOT NULL AND NOT o.opening AND NOT o.unobserved
         AND json_extract(g.body,'$.qty')=f.qty GROUP BY f.item_id",
        )?
        .query_map((now - WINDOW, now, now), |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    if exact.is_empty() {
        return Ok(used);
    }
    let by_item = groups();
    let mut involved = BTreeMap::new();
    for (&id, &qty) in &exact {
        if let Some(group) = by_item.get(&id) {
            involved.insert(group.group_id, &group.item_ids);
        } else {
            let v = used.entry(id).or_default();
            *v = (*v).max(qty);
        }
    }
    if involved.is_empty() {
        return Ok(used);
    }
    let mut observed = BTreeMap::<i64, i64>::new();
    for row in ge_bridge::buy_observations(conn, now)? {
        add(
            observed.entry(int(&row, "item_id")?).or_default(),
            int(&row, "qty")?,
        )?;
    }
    for ids in involved.values() {
        let mut qty = 0;
        for id in *ids {
            let count = exact
                .get(id)
                .copied()
                .unwrap_or(0)
                .max(observed.get(id).copied().unwrap_or(0));
            add(&mut qty, count)?;
        }
        for &id in *ids {
            let v = used.entry(id).or_default();
            *v = (*v).max(qty);
        }
    }
    Ok(used)
}
