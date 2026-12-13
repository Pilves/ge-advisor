//! Conservative four-hour buy allowance, including disconnected observations.
pub use crate::offer_ledger::BUY_STATES;
use crate::{
    Error, Result, allowance_events,
    offer_ledger::average_price,
    wire::{Fields, many, one},
};
use rusqlite::{Connection, params};
use serde_json::Value;

pub const WINDOW: i64 = 4 * 3600;

fn basis(old: Option<&Value>, slot: &Value, source: i64, price: i64, max_gap: i64) -> &'static str {
    let Some(old) = old else {
        return "first_observation";
    };
    if source - old.int("source_at") > max_gap {
        "uncertain_baseline"
    } else if !BUY_STATES.contains(&old.text("state"))
        || slot["item_id"] != old["item_id"]
        || slot["qty"] != old["qty"]
        || (price != 0 && old.int("price") != 0 && price != old.int("price"))
    {
        "new_offer"
    } else if slot.int("filled") < old.int("filled") || slot.int("spent") < old.int("spent") {
        "uncertain_baseline"
    } else if old["state"] != "BUYING" && slot["state"] == "BUYING" {
        "new_offer"
    } else {
        "fill_increase"
    }
}

/// Advance trusted slots and append only positive usage, inside the caller's transaction.
pub(crate) fn record(
    conn: &Connection,
    payload: &Value,
    detected_at: i64,
    max_gap: i64,
) -> Result<()> {
    if !payload.yes("logged_in") || !payload.yes("ge_loaded") {
        return Ok(());
    }
    allowance_events::expire_witnesses(conn, detected_at)?;
    let source = payload.int("saved_at");
    let expires = source
        .max(detected_at)
        .checked_add(WINDOW)
        .ok_or(Error::Overflow)?;
    let mut remember = conn.prepare_cached(
        "INSERT INTO ge_bridge_buy_slots
         (slot, episode, state, item_id, price, qty, filled, spent, source_at, detected_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(slot) DO UPDATE SET episode=excluded.episode, state=excluded.state,
         item_id=excluded.item_id, price=excluded.price, qty=excluded.qty,
         filled=excluded.filled, spent=excluded.spent, source_at=excluded.source_at,
         detected_at=excluded.detected_at",
    )?;
    for s in payload.list("slots").iter().filter(|s| s.yes("seen")) {
        let slot = s.int("slot");
        let prev = one(
            conn,
            "SELECT * FROM ge_bridge_buy_slots WHERE slot=?",
            [slot],
        )?;
        let mut episode = prev.as_ref().map_or(0, |p| p.int("episode"));
        let mut price = s.int("price");
        if price == 0
            && let Some(p) = &prev
            && s["state"] != "EMPTY"
            && p["state"] != "EMPTY"
            && s["item_id"] == p["item_id"]
            && s["qty"] == p["qty"]
        {
            price = p.int("price");
        }
        let filled = s.int("filled");
        let spent = s.int("spent");
        let id = s.int("item_id");
        if BUY_STATES.contains(&s.text("state")) {
            let kind = basis(prev.as_ref(), s, source, price, max_gap);
            let (delta, gp) = if kind == "fill_increase" {
                let previous = prev.as_ref().unwrap();
                (
                    filled - previous.int("filled"),
                    spent - previous.int("spent"),
                )
            } else {
                episode = episode.checked_add(1).ok_or(Error::Overflow)?;
                (filled, spent)
            };
            if delta > 0 {
                // A bid bounds the price. It cannot supply an unknown cost.
                let unit = if gp > 0
                    && (price == 0 || i128::from(gp) <= i128::from(price) * i128::from(delta))
                {
                    average_price(gp, delta).max(1)
                } else {
                    0
                };
                conn.prepare_cached(
                    "INSERT INTO ge_bridge_buy_observations
                     (slot,episode,item_id,qty,unit_cost,source_at,detected_at,expires_at,basis)
                     VALUES (?,?,?,?,?,?,?,?,?)",
                )?
                .execute(params![
                    slot,
                    episode,
                    id,
                    delta,
                    unit,
                    source,
                    detected_at,
                    expires,
                    kind
                ])?;
                let prior = prev.as_ref().map(|p| p.int("source_at"));
                allowance_events::record_witness(
                    conn,
                    conn.last_insert_rowid(),
                    s,
                    price,
                    prior.filter(|_| kind == "new_offer"),
                    prior.filter(|_| kind == "fill_increase"),
                    expires,
                )?;
            }
        }
        remember.execute(params![
            slot,
            episode,
            s.text("state"),
            id,
            price,
            s.int("qty"),
            filled,
            spent,
            source,
            detected_at
        ])?;
    }
    Ok(())
}

pub fn active(conn: &Connection, now: i64) -> Result<Vec<Value>> {
    let mut observations = many(
        conn,
        "SELECT * FROM ge_bridge_buy_observations
         WHERE detected_at <= ? AND expires_at > ? ORDER BY expires_at, id",
        [now, now],
    )?;
    for row in &mut observations {
        row["uncertain"] = matches!(
            row.text("basis"),
            "first_observation" | "uncertain_baseline"
        )
        .into();
    }
    Ok(observations)
}
