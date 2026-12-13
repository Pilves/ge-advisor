//! Read-only Flipping Utilities observations. Newer observations win.
use crate::{
    Result,
    offer_ledger::{BUY_STATES, SELL_STATES},
    wire::{Fields, between, ensure, exact_keys, one, spaced},
};
use rusqlite::{Connection, OptionalExtension};
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub fn save(conn: &Connection, payload: &Value, now: i64) -> Result<()> {
    ensure(
        exact_keys(payload, &["saved_at", "slots"], &[]),
        "invalid snapshot",
    )?;
    ensure(
        between(&payload["saved_at"], 0, now.saturating_add(60)),
        "invalid snapshot time",
    )?;
    ensure(
        payload["slots"].as_array().is_some_and(|s| s.len() <= 8),
        "invalid slots",
    )?;
    let mut seen = BTreeSet::new();
    for s in payload.list("slots") {
        ensure(
            exact_keys(
                s,
                &["slot", "item_id", "state", "qty", "filled", "price"],
                &[],
            ),
            "invalid slot",
        )?;
        ensure(
            between(&s["slot"], 0, 7)
                && between(&s["item_id"], 1, i32::MAX.into())
                && between(&s["qty"], 1, i32::MAX.into())
                && between(&s["filled"], 0, s.int("qty"))
                && between(&s["price"], 0, i64::MAX)
                && s["state"].as_str().is_some_and(|state| {
                    BUY_STATES.contains(&state) || SELL_STATES.contains(&state)
                }),
            "invalid slot values",
        )?;
        seen.insert(s.int("slot"));
    }
    ensure(seen.len() == payload.list("slots").len(), "duplicate slots")?;
    conn.execute(
        "INSERT INTO fu_snapshot(id, saved_at, checked_at, slots_json) VALUES (1, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET saved_at=excluded.saved_at,
         checked_at=excluded.checked_at, slots_json=excluded.slots_json
         WHERE excluded.saved_at >= fu_snapshot.saved_at",
        (payload.int("saved_at"), now, spaced(&payload["slots"])?),
    )?;
    Ok(())
}

pub fn load(conn: &Connection) -> Result<Option<Value>> {
    let Some(row) = one(
        conn,
        "SELECT saved_at, checked_at, slots_json FROM fu_snapshot WHERE id=1",
        [],
    )?
    else {
        return Ok(None);
    };
    let mut slots: Vec<Value> = serde_json::from_str(row.text("slots_json"))?;
    let mut lookup = conn.prepare_cached("SELECT name FROM items WHERE item_id=?")?;
    for slot in &mut slots {
        let id = slot.int("item_id");
        let name: String = lookup
            .query_row([id], |r| r.get(0))
            .optional()?
            .unwrap_or_else(|| format!("Item {id}"));
        slot["name"] = name.into();
    }
    Ok(Some(
        json!({"saved_at":row["saved_at"],"checked_at":row["checked_at"],"slots":slots}),
    ))
}
