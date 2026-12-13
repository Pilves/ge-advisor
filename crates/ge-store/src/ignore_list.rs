//! Ignored items affect new buy suggestions only. Store them in per-account settings.
use crate::{Result, db::row_value};
use rusqlite::{Connection, params};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

const PREFIX: &str = "ignore.item.";
pub const NEVER_FILLED_DAYS: i64 = 14;
pub const NEVER_FILLED_OFFERS: i64 = 3;
pub const NEVER_FILLED_ROWS: usize = 10;

fn entries(conn: &Connection) -> Result<Vec<(i64, String)>> {
    let mut stmt =
        conn.prepare("SELECT key,value_json FROM settings WHERE key GLOB ? ORDER BY key")?;
    let rows = stmt.query_map([format!("{PREFIX}*")], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
    })?;
    let mut out = Vec::new();
    for row in rows {
        let (key, value) = row?;
        let suffix = &key[PREFIX.len()..];
        if suffix.bytes().all(|c| c.is_ascii_digit())
            && let Ok(id) = suffix.parse()
        {
            out.push((id, value));
        }
    }
    Ok(out)
}

pub fn ids(conn: &Connection) -> Result<BTreeSet<i64>> {
    Ok(entries(conn)?.into_iter().map(|(i, _)| i).collect())
}

pub fn add(conn: &Connection, item_id: i64, now: i64) -> Result<bool> {
    Ok(conn.execute(
        "INSERT INTO settings(key,value_json) VALUES(?,?) ON CONFLICT(key) DO NOTHING",
        params![
            format!("{PREFIX}{item_id}"),
            format!("{{\"since\": {now}}}")
        ],
    )? != 0)
}

pub fn remove(conn: &Connection, item_id: i64) -> Result<bool> {
    Ok(conn.execute(
        "DELETE FROM settings WHERE key=?",
        [format!("{PREFIX}{item_id}")],
    )? != 0)
}

pub fn never_filled(conn: &Connection, now: i64, skip: &BTreeSet<i64>) -> Result<Vec<Value>> {
    let mut stmt=conn.prepare("SELECT o.item_id,i.name,count(*) AS offers FROM event_offers o
      JOIN items i USING(item_id)
      WHERE o.side='buy' AND coalesce(o.placed_ts,o.first_ts) >= ?
      GROUP BY o.item_id HAVING count(*)>=? AND max(o.done)=0 AND max(o.unobserved)=0 AND max(o.opening)=0
      ORDER BY offers DESC,max(coalesce(o.placed_ts,o.first_ts)) DESC")?;
    let mut out = vec![];
    for row in stmt.query_map(
        [
            now.saturating_sub(NEVER_FILLED_DAYS * 86400),
            NEVER_FILLED_OFFERS,
        ],
        row_value,
    )? {
        let row = row?;
        if !row["item_id"].as_i64().is_some_and(|id| skip.contains(&id)) {
            out.push(row);
        }
        if out.len() == NEVER_FILLED_ROWS {
            break;
        }
    }
    Ok(out)
}

pub fn view(conn: &Connection, now: i64) -> Result<Value> {
    let saved = entries(conn)?;
    let skip: BTreeSet<_> = saved.iter().map(|(id, _)| *id).collect();
    let mut stmt = conn.prepare(
        "SELECT item_id,name FROM items WHERE item_id IN (SELECT value FROM json_each(?))",
    )?;
    let names = stmt
        .query_map([serde_json::to_string(&skip)?], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
        })?
        .collect::<rusqlite::Result<BTreeMap<_, _>>>()?;
    let mut rows = Vec::new();
    for (id, raw) in saved {
        let since = serde_json::from_str::<Value>(&raw)?["since"]
            .as_i64()
            .unwrap_or(0);
        let name = names
            .get(&id)
            .cloned()
            .unwrap_or_else(|| format!("Item {id}"));
        rows.push(json!({"item_id":id,"name":name,"since":since}));
    }
    rows.sort_by_cached_key(|r| {
        (
            std::cmp::Reverse(r["since"].as_i64()),
            r["name"].as_str().unwrap_or_default().to_lowercase(),
        )
    });
    Ok(json!({"rows":rows,"never_filled":never_filled(conn,now,&skip)?}))
}
