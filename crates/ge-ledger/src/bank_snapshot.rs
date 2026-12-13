//! Latest observed bank from Bank Memory or GE Bridge. It is never a trade.
use std::collections::BTreeSet;

use crate::{
    Result,
    wire::{Fields, between, ensure, exact_keys, one, spaced},
};
use rusqlite::Connection;
use serde_json::{Value, json};

pub fn save(conn: &Connection, payload: &Value, now: i64) -> Result<()> {
    ensure(
        exact_keys(payload, &["saved_at", "items"], &[]),
        "invalid bank snapshot",
    )?;
    ensure(
        between(&payload["saved_at"], 0, now.saturating_add(60)),
        "invalid snapshot time",
    )?;
    ensure(
        payload["items"]
            .as_array()
            .is_some_and(|items| items.len() <= 2000),
        "invalid bank items",
    )?;
    let mut ids = BTreeSet::new();
    let mut safe = Vec::new();
    for item in payload.list("items") {
        ensure(
            exact_keys(item, &["item_id", "qty"], &[])
                && between(&item["item_id"], 1, i32::MAX.into())
                && between(&item["qty"], 1, i32::MAX.into())
                && ids.insert(item.int("item_id")),
            "invalid bank item",
        )?;
        safe.push(json!({"item_id":item["item_id"],"qty":item["qty"]}));
    }
    conn.execute(
        "INSERT INTO bank_snapshot VALUES (1, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET saved_at=excluded.saved_at,
         checked_at=excluded.checked_at, items_json=excluded.items_json
         WHERE excluded.saved_at >= bank_snapshot.saved_at",
        (payload.int("saved_at"), now, spaced(&safe)?),
    )?;
    Ok(())
}

pub fn load(conn: &Connection) -> Result<Option<Value>> {
    let Some(row) = one(conn, "SELECT * FROM bank_snapshot WHERE id=1", [])? else {
        return Ok(None);
    };
    Ok(Some(
        json!({"saved_at":row["saved_at"],"checked_at":row["checked_at"],
        "items":serde_json::from_str::<Value>(row.text("items_json"))?}),
    ))
}
