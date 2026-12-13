//! Optional one-GP bid trial. Saved terms express intentions only. Match each
//! exact, later placement once and credit only linked, timely resales.

use crate::{Error, Result};
use ge_core::visit_sizes::Order;
use ge_ledger::{allowance_events, ge_events};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub const KEY: &str = "checkins.one-gp.v1";
pub const LIMIT: usize = 10;
pub const MAX_PLANS: usize = 64;
pub const MAX_AGE: i64 = 180;
pub type Term = (i64, i64, i64);
type WirePlan = (i64, i64, i64, i64, Vec<Term>);

struct Plan {
    saved: i64,
    expires: i64,
    deadline: i64,
    skipped: i64,
    terms: Vec<Term>,
}

#[derive(Clone, Copy)]
struct Cursor {
    covered_to: i64,
    skipped_lines: i64,
    floor: i64,
}

struct Bid {
    id: i64,
    item: i64,
    total: i64,
    placed: i64,
    done: i64,
    unobserved: bool,
    opening: bool,
    done_before: i64,
    ended: Option<String>,
    ended_ts: Option<i64>,
    name: String,
}

struct Evidence {
    status: &'static str,
    sold: Option<i64>,
    profit: Option<i64>,
}

impl Evidence {
    fn unscored(status: &'static str) -> Self {
        Self {
            status,
            sold: None,
            profit: None,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Row {
    pub name: String,
    pub placed: i64,
    pub qty: i64,
    pub bought: i64,
    pub deadline: i64,
    pub status: &'static str,
    pub sold: Option<i64>,
    pub profit: Option<i64>,
    pub rate: Option<String>,
}

#[derive(Debug, Default, Serialize)]
pub struct Trial {
    pub version: String,
    pub invalid: bool,
    // Tuple-keyed active terms stay out of the web context. Only the server
    // uses this map to constrain a subsequent request's expiration.
    #[serde(skip)]
    pub active: BTreeMap<Term, i64>,
    pub plans: usize,
    pub can_save: bool,
    pub full: bool,
    pub rows: Vec<Row>,
    pub count: usize,
    pub requested: i64,
    pub sold: i64,
    pub profit: Option<i64>,
    pub unclear: usize,
    pub rate: Option<String>,
    pub decided: bool,
    pub step_down: bool,
}

pub fn suggestions(picks: &[Order]) -> Vec<Term> {
    picks
        .iter()
        .filter(|o| o.ticket().net == 1)
        .map(|o| (o.ticket().item_id, o.ticket().bid, o.qty))
        .collect()
}

fn plans(raw: &str) -> Result<Vec<Plan>> {
    let data: Vec<WirePlan> = serde_json::from_str(raw)?;
    let bad = Error::Corrupt("Invalid check-in plan");
    if data.len() > MAX_PLANS {
        return Err(bad);
    }
    let mut plans = Vec::with_capacity(data.len());
    for (saved, expires, deadline, skipped, terms) in data {
        if saved <= 0
            || saved >= expires
            || expires >= deadline
            || deadline - saved >= 3 * 86400
            || expires - saved > MAX_AGE
            || skipped < 0
            || !(1..=8).contains(&terms.len())
            || terms
                .iter()
                .any(|&(item, price, qty)| item <= 0 || price <= 0 || qty <= 0)
        {
            return Err(bad);
        }
        plans.push(Plan {
            saved,
            expires,
            deadline,
            skipped,
            terms,
        });
    }
    Ok(plans)
}

fn current(conn: &Connection) -> Result<(String, String)> {
    let raw: String = conn
        .query_row("SELECT value_json FROM settings WHERE key=?", [KEY], |r| {
            r.get(0)
        })
        .optional()?
        .unwrap_or_else(|| "[]".into());
    let version = format!("{:x}", Sha256::digest(raw.as_bytes()));
    Ok((raw, version))
}

fn cursor(conn: &Connection) -> Result<Option<Cursor>> {
    if !ge_events::active(conn)? {
        return Ok(None);
    }
    Ok(conn
        .query_row(
            "SELECT min(c.covered_to,json_extract(s.value_json,'$.read_ms')/1000),
                c.skipped_lines, json_extract(s.value_json,'$.floor')
           FROM ge_bridge_event_cursor c JOIN settings s ON s.key=?
          WHERE c.id=1 AND json_extract(s.value_json,'$.live_eof')=1
            AND json_type(s.value_json,'$.floor')='integer'",
            [allowance_events::CURSOR_KEY],
            |r| {
                Ok(Cursor {
                    covered_to: r.get::<_, Option<i64>>(0)?.unwrap_or(0),
                    skipped_lines: r.get(1)?,
                    floor: r.get(2)?,
                })
            },
        )
        .optional()?)
}

fn placements<'a>(conn: &Connection, plans: &'a [Plan], now: i64) -> Result<Vec<(Bid, &'a Plan)>> {
    if plans.is_empty() {
        return Ok(vec![]);
    }
    let mut pool = BTreeMap::<Term, Vec<&Plan>>::new();
    for plan in plans {
        for &term in &plan.terms {
            pool.entry(term).or_default().push(plan);
        }
    }
    let ids = serde_json::to_string(&pool.keys().map(|t| t.0).collect::<BTreeSet<_>>())?;
    let earliest = plans.iter().map(|p| p.saved).min().unwrap();
    let latest = plans
        .iter()
        .map(|p| p.expires)
        .max()
        .unwrap()
        .min(now.saturating_add(1));
    let mut stmt = conn.prepare(
        "SELECT o.offer_id,o.item_id,o.price,o.total,o.placed_ts,o.done,o.unobserved,o.opening,
                o.done_before,o.ended,o.ended_ts,i.name
           FROM event_offers o JOIN ge_bridge_events g ON g.event_id=o.offer_id
           LEFT JOIN items i ON i.item_id=o.item_id
          WHERE o.side='buy' AND g.type='placed' AND o.placed_ts>? AND o.placed_ts<?
            AND o.item_id IN (SELECT value FROM json_each(?))
          ORDER BY g.t_ms,o.offer_id",
    )?;
    let mut rows = stmt.query(params![earliest, latest, ids])?;
    let mut matched = vec![];
    while let Some(row) = rows.next()? {
        let term: Term = (row.get(1)?, row.get(2)?, row.get(3)?);
        let Some(options) = pool.get_mut(&term) else {
            continue;
        };
        let placed = row.get(4)?;
        let Some(index) = options
            .iter()
            .position(|p| p.saved < placed && placed < p.expires)
        else {
            continue;
        };
        let plan = options.remove(index);
        let name = row
            .get::<_, Option<String>>(11)?
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Item {}", term.0));
        matched.push((
            Bid {
                id: row.get(0)?,
                item: term.0,
                total: term.2,
                placed,
                done: row.get(5)?,
                unobserved: row.get(6)?,
                opening: row.get(7)?,
                done_before: row.get(8)?,
                ended: row.get(9)?,
                ended_ts: row.get(10)?,
                name,
            },
            plan,
        ));
    }
    Ok(matched)
}

fn seen_after(conn: &Connection, deadline: i64, now: i64) -> Result<bool> {
    let first = deadline.checked_add(1).ok_or(Error::Overflow)?;
    let min = first.checked_mul(1000).ok_or(Error::Overflow)?;
    let max = now
        .checked_mul(1000)
        .and_then(|ms| ms.checked_add(999))
        .ok_or(Error::Overflow)?;
    Ok(conn
        .prepare_cached(
            "SELECT 1 FROM ge_bridge_events WHERE t_ms>=? AND t_ms<=?
             AND type IN ('login','placed','cancelled','completed','fill','cleared')
         UNION ALL
         SELECT 1 FROM ge_bridge_snapshot WHERE saved_at BETWEEN ? AND ?
             AND json_extract(data_json,'$.logged_in')=1
             AND json_extract(data_json,'$.ge_loaded')=1 LIMIT 1",
        )?
        .exists([min, max, first, now])?)
}

fn evidence(
    conn: &Connection,
    bid: &Bid,
    plan: &Plan,
    cursor: Option<Cursor>,
    now: i64,
) -> Result<Evidence> {
    let unscored = |status| Ok(Evidence::unscored(status));
    if now < plan.deadline {
        return unscored("Selling window open");
    }
    let Some(cursor) = cursor.filter(|c| c.covered_to > plan.deadline) else {
        return unscored("Waiting for sync");
    };
    if cursor.floor > plan.saved
        || cursor.skipped_lines != plan.skipped
        || bid.unobserved
        || bid.opening
        || bid.done_before != 0
        || bid.done > bid.total
    {
        return unscored("Incomplete history");
    }
    let status = match (bid.ended.as_deref(), bid.ended_ts) {
        (Some("completed"), Some(t)) if t <= now => "Completed",
        (Some("cancelled"), Some(t)) if t <= now => "Cancelled",
        _ => return unscored("Awaiting close"),
    };
    let (bought, gaps): (i64, Option<i64>) = conn.query_row(
        "SELECT coalesce(sum(qty),0),sum(basis NOT IN ('exact','offline'))
           FROM event_fills WHERE offer_id=? AND item_id=? AND side='buy'",
        [bid.id, bid.item],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;
    if bought != bid.done || gaps.unwrap_or(0) != 0 {
        return unscored("Incomplete purchases");
    }
    let mut stmt = conn.prepare_cached(
        "SELECT t.qty,t.sold_ts,t.bought_ts,t.profit_gp,f.basis,f.low_ts,
                o.unobserved,o.opening,o.placed_ts
           FROM event_trips t
           LEFT JOIN event_fills f ON f.fill_id=t.sell_fill_id
               AND f.offer_id=t.sell_offer_id AND f.side='sell' AND f.item_id=t.item_id
           LEFT JOIN event_offers o ON o.offer_id=f.offer_id
          WHERE t.buy_offer_id=? AND t.item_id=?",
    )?;
    let mut rows = stmt.query([bid.id, bid.item])?;
    let mut sold = 0i64;
    let mut profit = Some(0i64);
    let mut ambiguous = false;
    while let Some(row) = rows.next()? {
        let sold_ts: i64 = row.get(1)?;
        let Some(bought_ts) = row.get::<_, Option<i64>>(2)? else {
            return unscored("Incomplete resales");
        };
        let basis: Option<String> = row.get(4)?;
        let placed: Option<i64> = row.get(8)?;
        if !matches!(basis.as_deref(), Some("exact" | "offline"))
            || row.get::<_, Option<bool>>(6)?.unwrap_or(false)
            || row.get::<_, Option<bool>>(7)?.unwrap_or(false)
            || !(bid.placed <= bought_ts && bought_ts <= sold_ts && sold_ts <= now)
            || placed.is_some_and(|t| !(bought_ts..=sold_ts).contains(&t))
        {
            return unscored("Incomplete resales");
        }
        if sold_ts <= plan.deadline {
            sold = sold.checked_add(row.get(0)?).ok_or(Error::Overflow)?;
            profit = add_profit(profit, row.get(3)?)?;
        } else if basis.as_deref() == Some("offline") {
            // Only a recorded placement can tighten the lower bound. First
            // sight of an existing listing does not establish when it began.
            let low = row.get::<_, Option<i64>>(5)?.unwrap_or(0);
            ambiguous |= low.max(placed.unwrap_or(0)) <= plan.deadline;
        }
    }
    if sold > bought {
        return unscored("Inconsistent history");
    }
    if ambiguous {
        return unscored("Sale time unclear");
    }
    // Reading a quiet log at EOF cannot prove the player was back online.
    if sold < bought && !seen_after(conn, plan.deadline, now)? {
        return unscored("Waiting for sync");
    }
    Ok(Evidence {
        status,
        sold: Some(sold),
        profit,
    })
}

fn add_profit(before: Option<i64>, net: Option<i64>) -> Result<Option<i64>> {
    before
        .zip(net)
        .map(|(a, b)| a.checked_add(b).ok_or(Error::Overflow))
        .transpose()
}

pub fn fraction(sold: i64, requested: i64) -> String {
    let permille = i128::from(sold) * 1000 / i128::from(requested);
    format!("{}.{}%", permille / 10, permille % 10)
}

pub fn view(conn: &Connection, now: i64) -> Result<Trial> {
    let (raw, version) = current(conn)?;
    let cursor = cursor(conn)?;
    let mut state = Trial {
        version,
        ..Trial::default()
    };
    let Ok(plans) = plans(&raw) else {
        state.invalid = true;
        return Ok(state);
    };
    let mut pending = false;
    let mut profit = Some(0i64);
    for (bid, plan) in placements(conn, &plans, now)? {
        let info = evidence(conn, &bid, plan, cursor, now)?;
        if let Some(closed) = info.sold {
            state.count += 1;
            state.requested = state
                .requested
                .checked_add(bid.total)
                .ok_or(Error::Overflow)?;
            state.sold = state.sold.checked_add(closed).ok_or(Error::Overflow)?;
            profit = add_profit(profit, info.profit)?;
        } else if info.status == "Sale time unclear" {
            state.unclear += 1;
        } else if matches!(
            info.status,
            "Waiting for sync" | "Selling window open" | "Awaiting close"
        ) {
            pending = true;
        }
        state.rows.push(Row {
            name: bid.name,
            placed: bid.placed,
            qty: bid.total,
            bought: bid.done,
            deadline: plan.deadline,
            status: info.status,
            sold: info.sold,
            profit: info.profit,
            rate: info.sold.map(|v| fraction(v, bid.total)),
        });
        if state.count == LIMIT {
            break;
        }
    }
    for plan in &plans {
        if plan.saved <= now && now < plan.expires {
            state
                .active
                .extend(plan.terms.iter().map(|&term| (term, plan.expires)));
        }
    }
    state.plans = plans.len();
    state.can_save =
        cursor.is_some_and(|c| c.floor <= now) && plans.len() < MAX_PLANS && state.count < LIMIT;
    state.full = plans.len() == MAX_PLANS;
    state.profit = profit.filter(|_| state.count > 0);
    state.rate = (state.requested > 0).then(|| fraction(state.sold, state.requested));
    state.decided = state.count == LIMIT && !pending;
    state.step_down = state.decided && i128::from(state.sold) * 5 < i128::from(state.requested);
    Ok(state)
}

/// Compare the signed page version under a writer lock. No stale form can
/// bring back a cleared plan or extend an already saved bid.
pub fn save(
    conn: &Connection,
    now: i64,
    expires: i64,
    deadline: i64,
    terms: &[Term],
    version: &str,
) -> Result<bool> {
    if terms.is_empty() || expires <= now.saturating_add(1) || expires > now.saturating_add(MAX_AGE)
    {
        return Ok(false);
    }
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let (raw, current) = current(&tx)?;
    if current != version {
        return Ok(false);
    }
    let state = view(&tx, now)?;
    if !state.can_save {
        return Ok(false);
    }
    let new: Vec<_> = terms
        .iter()
        .copied()
        .filter(|t| !state.active.contains_key(t))
        .collect();
    if new.is_empty() {
        return Ok(true);
    }
    let Some(cursor) = cursor(&tx)? else {
        return Ok(false);
    };
    let mut data: Vec<WirePlan> = serde_json::from_str(&raw)?;
    data.push((now, expires, deadline, cursor.skipped_lines, new));
    let encoded = serde_json::to_string(&data)?;
    plans(&encoded)?;
    tx.execute("INSERT INTO settings(key,value_json) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",params![KEY,encoded])?;
    tx.commit()?;
    Ok(true)
}

pub fn clear(conn: &Connection, version: &str) -> Result<bool> {
    let tx = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    if current(&tx)?.1 != version {
        return Ok(false);
    }
    tx.execute("DELETE FROM settings WHERE key=?", [KEY])?;
    tx.commit()?;
    Ok(true)
}
