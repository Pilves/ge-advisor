//! Read-only hourly charts shared by visits. The cache contains public
//! market data only. Private wallet and offer checks run after each lookup.

use crate::{Error, Result};
use ge_core::{
    checkins::{self, Bar, EMPTY, HISTORY, HOUR, Market},
    filters::TRADEABLE_BOND,
    visit_rank::{self, Model},
};
use ge_store::{config::Config, db, quality, reference_data};
use rusqlite::{Connection, Row, params};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub type Receipts = BTreeMap<i64, (i64, i64)>;
pub type Items = BTreeMap<i64, Product>;
pub type Asks = BTreeMap<i64, BTreeMap<String, i64>>;
type History = BTreeMap<i64, Vec<Bar>>;

#[derive(Clone, Debug, Serialize)]
pub struct Product {
    pub name: String,
    pub family: i64,
    pub limit: Option<i64>,
    pub members: bool,
    pub exempt: bool,
}

#[derive(Debug)]
pub struct Chart {
    pub at: i64,
    pub last: i64,
    pub count: usize,
    pub catalogue: i64,
    pub items: Items,
    pub menus: Vec<Market>,
    pub asks: Asks,
}

pub fn catalogue(conn: &Connection, now: i64) -> Result<(i64, Items)> {
    let mut stmt = conn.prepare("SELECT item_id,name,buy_limit,members,updated_at FROM items")?;
    let exempt = reference_data::load_tax_exempt();
    let mut rows = stmt.query([])?;
    let mut stamp = 0;
    let mut items = Items::new();
    while let Some(row) = rows.next()? {
        let item: i64 = row.get(0)?;
        stamp = stamp.max(row.get::<_, i64>(4)?);
        items.insert(
            item,
            Product {
                name: row.get(1)?,
                family: item,
                limit: row.get(2)?,
                members: row.get(3)?,
                exempt: exempt.contains(&item),
            },
        );
    }
    if stamp <= 0 || stamp >= now {
        return Err(Error::Invalid(
            "The item catalogue has no usable timestamp.".into(),
        ));
    }
    for group in reference_data::load_buy_limit_groups() {
        // A missing variant disagrees with a known allowance. Disable every
        // bid in that family until the catalogue resolves the discrepancy.
        let mut limits = group
            .item_ids
            .iter()
            .map(|id| items.get(id).and_then(|item| item.limit));
        let limit = limits.next().flatten();
        let same = limits.all(|v| v == limit);
        for id in &group.item_ids {
            if let Some(item) = items.get_mut(id) {
                item.family = -group.group_id;
                if !same {
                    item.limit = None;
                }
            }
        }
    }
    Ok((stamp, items))
}

/// Require evidence available before the visit. A delayed or revised
/// publication must never be treated as an earlier observation.
pub fn receipts(conn: &Connection, at: i64, now: i64, cfg: &Config) -> Result<Receipts> {
    let start = at - HISTORY as i64 * HOUR;
    if start < cfg.model_epoch {
        return Err(Error::Invalid(
            "Seventeen days of exchange history are required.".into(),
        ));
    }
    let warmup = 2 * quality::TRAILING_N as i64 * HOUR;
    let mut stmt = conn.prepare(
        "SELECT ts,fetched_at,n_items FROM fetch_log WHERE endpoint='1h' AND n_items>0
         AND http_status=200 AND ts>=? AND ts<? AND fetched_at<? ORDER BY ts",
    )?;
    let mut rows = stmt.query([start - warmup, at, now])?;
    let mut known = Receipts::new();
    while let Some(row) = rows.next()? {
        let (t, when, n): (i64, i64, i64) = (row.get(0)?, row.get(1)?, row.get(2)?);
        if t % HOUR != 0 || when < t + HOUR {
            continue;
        }
        let past = known
            .range(t - warmup..t)
            .filter_map(|(&u, &(seen, count))| (seen <= when).then_some((u, count)));
        let suspects = quality::flag_suspects(past.chain([(t, n)]), cfg.suspect_share);
        if !suspects.contains_key(&t) {
            known.insert(t, (when, n));
        }
    }
    known = known.split_off(&start);
    if known.len() * 5 < HISTORY * 4
        || now - known.last_key_value().unwrap().0 > quality::bucket_stale_after_s("1h", cfg)?
        || known.range(at - 24 * HOUR..).count() < 20
    {
        return Err(Error::Invalid(
            "Hourly market history is incomplete or out of date.".into(),
        ));
    }
    Ok(known)
}

fn bar(row: &Row<'_>) -> rusqlite::Result<Bar> {
    let low = row.get::<_, Option<f64>>(2)?.unwrap_or(0.0);
    let high = row.get::<_, Option<f64>>(4)?.unwrap_or(0.0);
    Ok(Bar {
        low: low as i64,
        ceiling: low.ceil() as i64,
        supply: row.get(3)?,
        high: high as i64,
        demand: row.get(5)?,
    })
}

fn chart_rows(
    conn: &Connection,
    at: i64,
    known: &Receipts,
    items: &Items,
    recipes: &[&str],
) -> Result<(History, Asks)> {
    const QUERY: &str =
        "SELECT ts,item_id,avg_low,low_vol,avg_high,high_vol FROM bucket_1h WHERE ts>=? AND ts<?";
    let start = at - HISTORY as i64 * HOUR;
    let recent = at - 24 * HOUR;
    // Keep only the newest day until an entry passes the first price gate.
    // Even rejected items may need a sale quote for existing inventory.
    let mut latest = BTreeMap::<i64, [Bar; 24]>::new();
    let mut stmt = conn.prepare(QUERY)?;
    let mut rows = stmt.query([recent, at])?;
    while let Some(row) = rows.next()? {
        let t = row.get::<_, i64>(0)?;
        if known.contains_key(&t) {
            let item = row.get::<_, i64>(1)?;
            latest.entry(item).or_insert([EMPTY; 24])[((t - recent) / HOUR) as usize] = bar(row)?;
        }
    }
    let mut eligible = History::new();
    let mut asks = Asks::new();
    for (key, day) in latest {
        let Some(item) = items.get(&key) else {
            continue;
        };
        if key == TRADEABLE_BOND {
            continue;
        }
        let mut prices = BTreeMap::new();
        let mut useful = false;
        for &recipe in recipes {
            let (bid, ask) = checkins::prices(&day, item.exempt, recipe).map_err(Error::Corrupt)?;
            prices.insert(recipe.to_owned(), ask);
            useful |= checkins::viable(bid, ask, item.exempt);
        }
        asks.insert(key, prices);
        if !useful
            || item.limit.unwrap_or_default() == 0
            || day[18..]
                .iter()
                .filter(|b| b.low != 0 && b.high != 0)
                .count()
                < 3
        {
            continue;
        }
        let mut history = vec![EMPTY; HISTORY];
        history[HISTORY - 24..].copy_from_slice(&day);
        eligible.insert(key, history);
    }
    if !eligible.is_empty() {
        // Unary + avoids the secondary item index, keeping a single scan in
        // primary-key order through the bounded time range.
        let sql = format!("{QUERY} AND +item_id IN (SELECT value FROM json_each(?))");
        let ids = serde_json::to_string(&eligible.keys().collect::<Vec<_>>())?;
        let mut stmt = conn.prepare(&sql)?;
        let mut rows = stmt.query(params![start, recent, ids])?;
        let valid: [bool; HISTORY] =
            std::array::from_fn(|i| known.contains_key(&(start + i as i64 * HOUR)));
        while let Some(row) = rows.next()? {
            let t = row.get::<_, i64>(0)?;
            let index = ((t - start) / HOUR) as usize;
            if t % HOUR != 0 || !valid[index] {
                continue;
            }
            if let Some(data) = eligible.get_mut(&row.get::<_, i64>(1)?) {
                data[index] = bar(row)?;
            }
        }
    }
    Ok((eligible, asks))
}

pub fn load_chart(
    conn: &Connection,
    at: i64,
    now: i64,
    buy: i64,
    sell: i64,
    recipes: &[&str],
    known: &Receipts,
) -> Result<Chart> {
    let (catalogue, items) = catalogue(conn, now)?;
    let (data, asks) = chart_rows(conn, at, known, &items, recipes)?;
    let mut menus = vec![];
    for (id, bars) in data {
        let product = &items[&id];
        menus.extend(
            checkins::screen(
                id,
                product.family,
                product.limit,
                product.exempt,
                &bars,
                buy,
                sell,
                recipes,
            )
            .map_err(Error::Corrupt)?,
        );
    }
    let last = *known
        .keys()
        .next_back()
        .ok_or(Error::Corrupt("Missing hourly history"))?;
    Ok(Chart {
        at,
        last,
        count: known.len(),
        catalogue,
        items,
        menus,
        asks,
    })
}

#[derive(PartialEq, Eq)]
struct Key {
    path: PathBuf,
    at: i64,
    buy: i64,
    sell: i64,
    recipes: Vec<String>,
    stamp: Option<i64>,
    known: Receipts,
}

#[derive(Default)]
pub struct Charts {
    cache: Mutex<VecDeque<(Key, Arc<Chart>)>>,
}

impl Charts {
    pub fn get(
        &self,
        cfg: &Config,
        now: i64,
        buy: i64,
        sell: i64,
        recipes: &[&str],
    ) -> Result<Arc<Chart>> {
        let at = now.div_euclid(HOUR) * HOUR;
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let conn = db::market_connection(cfg, true)?;
        let tx = conn.unchecked_transaction()?;
        let known = receipts(&tx, at, now, cfg)?;
        let stamp = tx.query_row("SELECT max(updated_at) FROM items", [], |row| row.get(0))?;
        let key = Key {
            path: cfg.db_path.clone(),
            at,
            buy,
            sell,
            recipes: recipes.iter().map(|r| r.to_string()).collect(),
            stamp,
            known,
        };
        let chart = if let Some(index) = cache.iter().position(|(existing, _)| existing == &key) {
            cache.remove(index).unwrap().1
        } else {
            Arc::new(load_chart(&tx, at, now, buy, sell, recipes, &key.known)?)
        };
        cache.push_back((key, Arc::clone(&chart)));
        if cache.len() > 4 {
            cache.pop_front();
        }
        Ok(chart)
    }
}

fn read_model(folder: &Path, checksum: &str, now: i64) -> Result<Model> {
    const MAX: u64 = 2_000_000;
    if checksum.len() != 64 || !checksum.bytes().all(|v| v.is_ascii_hexdigit()) {
        return Err(Error::Corrupt("Invalid check-in weight digest"));
    }
    let file = File::open(folder.join(format!("{checksum}.json")))?;
    let mut data = vec![];
    file.take(MAX + 1).read_to_end(&mut data)?;
    if data.len() as u64 > MAX {
        return Err(Error::Corrupt("Check-in weights are too large"));
    }
    if format!("{:x}", Sha256::digest(&data)) != checksum {
        return Err(Error::Corrupt("Check-in weight digest changed"));
    }
    let model = visit_rank::validate(&serde_json::from_slice(&data)?).map_err(Error::Corrupt)?;
    if now < model.cutoff {
        return Err(Error::Corrupt("Model training cutoff is in the future"));
    }
    Ok(model)
}

pub fn weights(folder: Option<&Path>, checksum: &str, now: i64) -> Option<Model> {
    read_model(folder?, checksum, now)
        .map_err(|_| tracing::warn!("Check-in model unavailable"))
        .ok()
}
