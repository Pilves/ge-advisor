//! Market search over the current local snapshot. No new network requests.
use crate::{Result, config::Config, db::row_value};
use ge_core::{filters::TRADEABLE_BOND, tax::unit_profit};
use rusqlite::{Connection, params};
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub const PRICE_MAX_AGE_S: i64 = 15 * 60;
pub const PAGE_SIZE: usize = 60;

#[derive(Clone, Copy, Debug, Default)]
pub struct Search<'a> {
    pub query: &'a str,
    pub watched: bool,
    pub access: &'a str,
    pub sort: &'a str,
    pub page: usize,
}

pub fn browse(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    exempt: &BTreeSet<i64>,
    search: Search<'_>,
) -> Result<Value> {
    let pattern = format!(
        "%{}%",
        search
            .query
            .replace('\\', "\\\\")
            .replace('%', "\\%")
            .replace('_', "\\_")
    );
    let members = match search.access {
        "" | "all" => None,
        "members" => Some(true),
        _ => Some(false),
    };
    let mut stmt = conn.prepare(
        "SELECT i.item_id,i.name,i.members,i.buy_limit,l.high,l.low,l.high_time,
        l.low_time,l.fetched_at,w.item_id IS NOT NULL AS watched,w.target_margin
        FROM items i LEFT JOIN latest l USING(item_id) LEFT JOIN watchlist w USING(item_id)
        WHERE (i.name LIKE ?1 ESCAPE '\\' OR CAST(i.item_id AS TEXT)=?2)
        AND (NOT ?3 OR w.item_id IS NOT NULL) AND (?4 IS NULL OR i.members=?4)",
    )?;
    let mut rows = Vec::new();
    let mut hits = 0;
    for row in stmt.query_map(
        params![pattern, search.query, search.watched, members],
        row_value,
    )? {
        let mut row = row?;
        let id = row["item_id"].as_i64().expect("item id");
        let margin = match (row["low"].as_i64(), row["high"].as_i64()) {
            (Some(lo), Some(hi)) if lo > 0 && hi > 0 => {
                Some(unit_profit(lo, hi, exempt.contains(&id)))
            }
            _ => None,
        };
        let fresh = margin.is_some()
            && [
                ("high_time", PRICE_MAX_AGE_S),
                ("low_time", PRICE_MAX_AGE_S),
                ("fetched_at", 3 * cfg.latest_poll_s),
            ]
            .into_iter()
            .all(|(key, max)| {
                row[key]
                    .as_i64()
                    .is_some_and(|t| (0..=max).contains(&now.saturating_sub(t)))
            });
        let hit = fresh
            && row["target_margin"]
                .as_i64()
                .is_some_and(|target| margin.is_some_and(|gp| gp >= target));
        row["fresh"] = fresh.into();
        row["margin"] = json!(margin);
        row["bond_conversion"] = (id == TRADEABLE_BOND).into();
        row["target_hit"] = hit.into();
        hits += usize::from(hit);
        rows.push(row);
    }
    rows.sort_by_cached_key(|r| {
        let key = match search.sort {
            "margin" => (r["fresh"] != true, -r["margin"].as_i64().unwrap_or(0)),
            "targets" => (r["target_hit"] != true, 0),
            _ => (false, 0),
        };
        (key, r["name"].as_str().unwrap_or_default().to_lowercase())
    });
    let total = rows.len();
    let pages = total.div_ceil(PAGE_SIZE).max(1);
    let page = search.page.clamp(1, pages);
    let count: i64 = conn.query_row("SELECT count(*) FROM watchlist", [], |r| r.get(0))?;
    Ok(
        json!({"rows":&rows[(page-1)*PAGE_SIZE..total.min(page*PAGE_SIZE)],"total":total,"page":page,
      "pages":pages,"target_hits":hits,"watch_count":count}),
    )
}
