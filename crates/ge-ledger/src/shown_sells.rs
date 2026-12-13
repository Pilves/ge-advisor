//! Best-effort record of advice actually displayed. These rows never feed
//! the recommendations.
use crate::{
    Error, Result,
    wire::{Fields, compact, exists, one},
};
use rusqlite::{Connection, params};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};

pub const RETENTION_S: i64 = 2 * 86400;
pub const TOUCH_S: i64 = 60;
pub const GAP_S: i64 = 15 * 60;
const SAME: [&str; 4] = ["price", "qty", "verdict", "action"];

pub fn record(conn: &Connection, rows: &[Value], now: i64) -> Result<()> {
    for row in rows {
        let missing = || Error::Invalid("incomplete sell advice".into());
        let panel = row["panel"].as_str().ok_or_else(missing)?;
        let item = row["item_id"].as_i64().ok_or_else(missing)?;
        let slot = row["slot"].as_i64();
        let last = one(
            conn,
            "SELECT id,price,qty,verdict,action,last_ts FROM shown_sells
             WHERE panel=? AND item_id=? AND slot IS ? ORDER BY id DESC LIMIT 1",
            (panel, item, slot),
        )?;
        if let Some(last) = last
            && SAME.into_iter().all(|key| row[key] == last[key])
            && now - last.int("last_ts") <= GAP_S
        {
            if now - last.int("last_ts") >= TOUCH_S {
                conn.execute(
                    "UPDATE shown_sells SET last_ts=? WHERE id=?",
                    [now, last.int("id")],
                )?;
            }
            continue;
        }
        let price = row["price"].as_i64().ok_or_else(missing)?;
        let qty = row["qty"].as_i64().ok_or_else(missing)?;
        let action = row["action"].as_str().ok_or_else(missing)?;
        let detail = compact(row.get("record").ok_or_else(missing)?);
        conn.execute(
            "INSERT INTO shown_sells (panel,slot,item_id,price,qty,verdict,action,record_json,first_ts,last_ts)
             VALUES (?,?,?,?,?,?,?,?,?,?)",
            params![panel,slot,item,price,qty,row["verdict"].as_str(),action,detail,now,now])?;
    }
    let cutoff = now - RETENTION_S;
    if exists(
        conn,
        "SELECT 1 FROM shown_sells WHERE last_ts<? LIMIT 1",
        [cutoff],
    )? {
        conn.execute("DELETE FROM shown_sells WHERE last_ts<?", [cutoff])?;
    }
    Ok(())
}

pub fn record_quietly(conn: &Connection, rows: &[Value], now: i64) -> bool {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    let save = || -> Result<()> {
        conn.execute_batch("SAVEPOINT shown_sells")?;
        let result = record(conn, rows, now);
        if result.is_err() {
            conn.execute_batch("ROLLBACK TO shown_sells")?;
        }
        conn.execute_batch("RELEASE shown_sells")?;
        result
    };
    if let Err(e) = save() {
        if !LOGGED.swap(true, Ordering::Relaxed) {
            tracing::error!(error=%e,"Recording the sell calls shown failed; they are not recorded");
        }
        return false;
    }
    true
}
