//! Validate and atomically store one redacted GE Bridge board observation.
use std::collections::BTreeSet;

use crate::{
    Error, Result, bank_snapshot, observed_buys, offer_ledger,
    wire::{Fields, between, ensure, exact_keys, exists, immediate, one, spaced, store},
};
use ge_store::config::Config;
use rusqlite::{Connection, OptionalExtension};
use serde_json::{Value, json};

pub const STATES: [&str; 7] = [
    "EMPTY",
    "BUYING",
    "BOUGHT",
    "SELLING",
    "SOLD",
    "CANCELLED_BUY",
    "CANCELLED_SELL",
];
pub const MAX_AGE: i64 = 180;
pub const CLOCK_AHEAD_S: i64 = 60;
pub const BANK_CASH_MAX_AGE: i64 = 3600;
pub const CASH_SERIES_RETENTION_S: i64 = 30 * 86400;
pub const LAST_PURSE_KEY: &str = "ge_bridge.last_loaded_purse";
pub const INVENTORY_SLOTS: usize = 28;
pub const MAX_ITEM_NAME: usize = 100;
pub const MAX_STACK: i64 = i32::MAX as i64;

pub fn plausible_collections(
    state: &str,
    price: i64,
    qty: i64,
    filled: i64,
    spent: i64,
    collected_qty: i64,
    collected_gp: i64,
) -> bool {
    if price <= 0 || (filled == 0 && spent != 0) {
        return false;
    }
    let spent = i128::from(spent);
    let price = i128::from(price);
    if offer_ledger::BUY_STATES.contains(&state) {
        let reserved = price
            * i128::from(if state == "CANCELLED_BUY" {
                qty
            } else {
                filled
            });
        return spent <= price * i128::from(filled)
            && collected_qty <= filled
            && i128::from(collected_gp) <= reserved - spent;
    }
    let returned = if state == "CANCELLED_SELL" {
        qty - filled
    } else {
        0
    };
    spent >= price * i128::from(filled)
        && collected_qty <= returned
        && i128::from(collected_gp) <= spent
}

fn check_inventory(items: &Value) -> Result<()> {
    let Some(items) = items.as_array().filter(|v| v.len() <= INVENTORY_SLOTS) else {
        return Err(Error::Invalid("invalid GE Bridge inventory".into()));
    };
    let mut ids = BTreeSet::new();
    for item in items {
        ensure(
            exact_keys(item, &["item_id", "qty"], &["name"]),
            "invalid GE Bridge inventory item",
        )?;
        ensure(
            between(&item["item_id"], 1, MAX_STACK) && between(&item["qty"], 1, MAX_STACK),
            "invalid GE Bridge inventory value",
        )?;
        ensure(
            item.get("name").is_none_or(|v| {
                v.as_str()
                    .is_some_and(|s| s.chars().count() <= MAX_ITEM_NAME)
            }),
            "invalid GE Bridge inventory name",
        )?;
        ensure(
            ids.insert(item.int("item_id")),
            "duplicate GE Bridge inventory item",
        )?;
    }
    Ok(())
}

fn validate(payload: &Value, now: i64) -> Result<()> {
    ensure(
        (0..=i64::MAX - observed_buys::WINDOW).contains(&now),
        "invalid GE Bridge detection time",
    )?;
    let fields = [
        "saved_at",
        "logged_in",
        "bank_seen",
        "bank_loaded",
        "inventory_loaded",
        "ge_loaded",
        "bank_cash",
        "inventory_cash",
        "slots",
    ];
    ensure(
        exact_keys(payload, &fields, &["inventory", "bank"]),
        "invalid GE Bridge snapshot",
    )?;
    if let Some(items) = payload.get("inventory") {
        check_inventory(items)?;
    }
    for key in ["logged_in", "bank_loaded", "inventory_loaded", "ge_loaded"] {
        ensure(payload[key].is_boolean(), "invalid GE Bridge status")?;
    }
    for key in ["saved_at", "bank_seen", "bank_cash", "inventory_cash"] {
        ensure(
            between(&payload[key], 0, i64::MAX),
            "invalid GE Bridge value",
        )?;
    }
    ensure(
        payload.int("saved_at").max(payload.int("bank_seen")) <= now + CLOCK_AHEAD_S,
        "future GE Bridge timestamp",
    )?;
    ensure(
        payload.int("saved_at") <= i64::MAX - observed_buys::WINDOW,
        "invalid GE Bridge observation time",
    )?;
    ensure(payload.list("slots").len() == 8, "expected eight GE slots")?;
    let mut seen = BTreeSet::new();
    for s in payload.list("slots") {
        ensure(
            exact_keys(
                s,
                &[
                    "slot", "state", "item_id", "price", "qty", "filled", "spent", "seen",
                ],
                &["collected_qty", "collected_gp"],
            ),
            "invalid GE slot",
        )?;
        match (s.get("collected_qty"), s.get("collected_gp")) {
            (None, None) => {}
            (Some(q), Some(g)) if between(q, 0, MAX_STACK) && between(g, 0, 1 << 62) => {}
            _ => return Err(Error::Invalid("invalid GE collection counters".into())),
        }
        ensure(
            s["seen"].is_boolean()
                && s["state"]
                    .as_str()
                    .is_some_and(|state| STATES.contains(&state)),
            "invalid GE slot state",
        )?;
        for key in ["slot", "item_id", "price", "qty", "filled", "spent"] {
            ensure(between(&s[key], 0, i64::MAX), "invalid GE slot value")?;
        }
        ensure(
            s.int("price").max(s.int("qty")) <= MAX_STACK && s.int("spent") <= 1 << 62,
            "invalid GE slot value",
        )?;
        ensure(
            s.int("slot") <= 7 && seen.insert(s.int("slot")) && s.int("filled") <= s.int("qty"),
            "invalid GE slot quantity",
        )?;
        ensure(
            s["state"] == "EMPTY" || (s.int("item_id") != 0 && s.int("qty") != 0),
            "missing GE offer",
        )?;
    }
    Ok(())
}

/// Replayed seconds may add collection counters. Never let an older client
/// erase counters already observed, nor let a replay change other evidence.
fn merge_counters(old: &mut Value, data: &mut Value) -> Result<()> {
    for idx in 0..8 {
        for key in ["collected_qty", "collected_gp"] {
            let a = &mut old["slots"][idx];
            let b = &mut data["slots"][idx];
            match (a.get(key), b.get(key)) {
                (Some(value), None) => b[key] = value.clone(),
                (None, Some(value)) => a[key] = value.clone(),
                _ => {}
            }
        }
    }
    ensure(
        old == data,
        "conflicting same-second GE Bridge snapshot; wait for a newer one",
    )
}

pub fn save(conn: &Connection, payload: &Value, now: i64, cfg: Option<&Config>) -> Result<()> {
    validate(payload, now)?;
    let saved = payload.int("saved_at");
    let mut data = payload.clone();
    data.as_object_mut().unwrap().remove("bank");
    data["slots"]
        .as_array_mut()
        .unwrap()
        .sort_by_key(|s| s.int("slot"));
    immediate(conn, |conn| {
        let prior = one(conn, "SELECT * FROM ge_bridge_snapshot WHERE id=1", [])?;
        if let Some(prior) = &prior {
            ensure(
                saved >= prior.int("saved_at"),
                "older GE Bridge snapshot; waiting for a newer observation",
            )?;
            let mut old: Value = serde_json::from_str(prior.text("data_json"))?;
            let slots = old["slots"]
                .as_array_mut()
                .ok_or(Error::Corrupt("invalid stored snapshot"))?;
            if slots.len() != 8 {
                return Err(Error::Corrupt("invalid stored snapshot"));
            }
            slots.sort_by_key(|s| s.int("slot"));
            if saved == prior.int("saved_at") {
                merge_counters(&mut old, &mut data)?;
            }
            if old.yes("logged_in")
                && old.yes("inventory_loaded")
                && !(data.yes("logged_in") && data.yes("inventory_loaded"))
            {
                store(conn, LAST_PURSE_KEY, &prior["saved_at"])?;
            }
            // Recover a pre-upgrade purchase before its first replacement.
            if !exists(conn, "SELECT 1 FROM ge_bridge_buy_slots LIMIT 1", [])? {
                observed_buys::record(conn, &old, prior.int("checked_at"), MAX_AGE)?;
            }
        }
        if prior.as_ref().is_none_or(|p| saved > p.int("saved_at")) {
            offer_ledger::process_snapshot(conn, &data, saved, now, cfg)?;
            observed_buys::record(conn, &data, now, MAX_AGE)?;
            record_cash(conn, &data)?;
        }
        data.sort_all_objects();
        conn.execute(
            "INSERT INTO ge_bridge_snapshot VALUES (1, ?, ?, ?)
             ON CONFLICT(id) DO UPDATE SET saved_at=excluded.saved_at,
             checked_at=excluded.checked_at, data_json=excluded.data_json
             WHERE excluded.saved_at >= ge_bridge_snapshot.saved_at",
            (saved, now, spaced(&data)?),
        )?;
        Ok(())
    })?;
    if !payload["bank"].is_null() && payload.yes("bank_loaded") && payload.int("bank_seen") != 0 {
        // The optional bank list has its own independent acceptance boundary.
        let bank = json!({"saved_at":payload["bank_seen"],"items":payload["bank"]});
        match bank_snapshot::save(conn, &bank, now) {
            Ok(()) | Err(Error::Invalid(_)) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn record_cash(conn: &Connection, payload: &Value) -> Result<()> {
    let ts = payload.int("saved_at");
    let carried = (payload.yes("logged_in") && payload.yes("inventory_loaded"))
        .then(|| payload.int("inventory_cash"));
    let banked = (payload.yes("bank_loaded") && payload.int("bank_seen") != 0)
        .then(|| payload.int("bank_cash"));
    let last = conn
        .query_row(
            "SELECT inventory_cash,bank_cash FROM cash_series ORDER BY ts DESC LIMIT 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?;
    if last != Some((carried, banked)) {
        conn.execute(
            "INSERT OR IGNORE INTO cash_series VALUES (?, ?, ?)",
            (ts, carried, banked),
        )?;
    }
    let cutoff = ts - CASH_SERIES_RETENTION_S;
    if exists(
        conn,
        "SELECT 1 FROM cash_series WHERE ts < ? LIMIT 1",
        [cutoff],
    )? {
        conn.execute("DELETE FROM cash_series WHERE ts < ?", [cutoff])?;
    }
    Ok(())
}

pub fn buy_observations(conn: &Connection, now: i64) -> Result<Vec<Value>> {
    observed_buys::active(conn, now)
}

pub fn times_current(saved_at: i64, checked_at: i64, now: i64) -> bool {
    (-CLOCK_AHEAD_S..=MAX_AGE).contains(&now.saturating_sub(saved_at))
        && (0..=MAX_AGE).contains(&now.saturating_sub(checked_at))
}

pub fn load(conn: &Connection, now: i64) -> Result<Option<Value>> {
    let Some(row) = one(conn, "SELECT * FROM ge_bridge_snapshot WHERE id=1", [])? else {
        return Ok(None);
    };
    let mut data: Value = serde_json::from_str(row.text("data_json"))?;
    let fresh =
        data.yes("logged_in") && times_current(data.int("saved_at"), row.int("checked_at"), now);
    let cash = fresh && data.yes("inventory_loaded");
    let bank = data.int("bank_seen");
    let bank_known = data.yes("bank_loaded")
        && bank > 0
        && bank <= now.saturating_add(CLOCK_AHEAD_S)
        && now.saturating_sub(bank) <= BANK_CASH_MAX_AGE;
    data["checked_at"] = row["checked_at"].clone();
    data["fresh"] = fresh.into();
    data["slots_known"] =
        (fresh && data.yes("ge_loaded") && data.list("slots").iter().all(|s| s.yes("seen"))).into();
    data["cash_known"] = cash.into();
    data["bank_cash_known"] = bank_known.into();
    data["total_cash_known"] = (cash && bank_known).into();
    data["inventory_known"] = (cash && data.get("inventory").is_some()).into();
    Ok(Some(data))
}
