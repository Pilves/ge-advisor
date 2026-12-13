//! Read recent and trailing hourly data without looking up open buckets.
//! Hour caches key off fetch metadata so backfills invalidate them even
//! when the newest timestamp has not advanced.

use super::{
    account::{group_limits, groups},
    recent_bucket_ts,
};
use crate::Result;
use ge_core::features::HOUR;
use ge_core::model::{Bucket, ItemData, Numbers, Params};
use ge_store::{
    config::Config,
    db,
    market::Period,
    quality,
    reference_data::{BuyLimitGroup, load_tax_exempt},
};
use rusqlite::{Connection, Row};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

pub type Baselines = BTreeMap<i64, Vec<Bucket>>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FetchVersion {
    newest: Option<i64>,
    fetched: Option<i64>,
    count: i64,
    items: Option<i64>,
    revised: Option<i64>,
}

pub(crate) fn fetch_version(
    conn: &Connection,
    period: Period,
    since: i64,
    now: i64,
) -> Result<FetchVersion> {
    // Match suspect_medians. A backfill immediately before the requested
    // window can change which of its closed buckets are usable.
    let warmup = 2 * quality::TRAILING_N as i64 * period.seconds();
    let start = since.saturating_sub(warmup);
    Ok(conn
        .prepare_cached(
            "SELECT max(ts),max(fetched_at),count(*),sum(n_items),sum(revised)
         FROM fetch_log WHERE endpoint=? AND ts>=? AND ts<=?",
        )?
        .query_row((period.as_str(), start, now - period.seconds()), |r| {
            Ok(FetchVersion {
                newest: r.get(0)?,
                fetched: r.get(1)?,
                count: r.get(2)?,
                items: r.get(3)?,
                revised: r.get(4)?,
            })
        })?)
}

pub(super) fn bucket(row: &Row<'_>) -> rusqlite::Result<Bucket> {
    Ok(Bucket {
        ts: row.get(1)?,
        avg_high: row.get(2)?,
        high_vol: row.get(3)?,
        avg_low: row.get(4)?,
        low_vol: row.get(5)?,
    })
}

/// The three sources of a verified limit and tax status are shared by all
/// quote paths. A missing shared allowance must never fall back to a single
/// variant's independent limit.
struct Catalog {
    groups: BTreeMap<i64, &'static BuyLimitGroup>,
    shared: BTreeMap<i64, Option<i64>>,
    exempt: &'static BTreeSet<i64>,
}

impl Catalog {
    fn new(conn: &Connection) -> Result<Self> {
        Ok(Self {
            groups: groups(),
            shared: group_limits(conn)?,
            exempt: load_tax_exempt(),
        })
    }
    fn item(&self, row: &Row<'_>, offset: usize) -> rusqlite::Result<ItemData> {
        let id = row.get(0)?;
        let group = self.groups.get(&id).map(|g| g.group_id);
        let buy_limit = match group {
            Some(g) => self.shared[&g],
            None => row.get(offset + 1)?,
        };
        Ok(ItemData {
            item_id: id,
            name: row.get(offset)?,
            buy_limit,
            exempt: self.exempt.contains(&id),
            recent_ts: Vec::new(),
            recent: Vec::new(),
            limit_used: 0,
            limit_reset_at: None,
            baseline: Vec::new(),
            baseline_ts: None,
            latest: None,
            capture: None,
            kappa: None,
            members: row.get(offset + 2)?,
            active_buy: false,
            held_inventory: false,
            buy_limit_group: group,
        })
    }
}

pub(super) fn catalog_items(conn: &Connection, ids: &BTreeSet<i64>) -> Result<Vec<ItemData>> {
    let catalog = Catalog::new(conn)?;
    let mut stmt=conn.prepare_cached(
        "SELECT item_id,name,buy_limit,members FROM items WHERE item_id IN (SELECT value FROM json_each(?))"
    )?;
    Ok(stmt
        .query_map([serde_json::to_string(ids)?], |r| catalog.item(r, 1))?
        .collect::<rusqlite::Result<_>>()?)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Exposure {
    pub limit_used: BTreeMap<i64, i64>,
    pub active_buys: BTreeSet<i64>,
    pub held_items: BTreeSet<i64>,
    pub limit_reset_at: BTreeMap<i64, i64>,
}

pub fn load_stage1(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    params: &Params,
    exposure: &Exposure,
) -> Result<(Vec<ItemData>, Numbers)> {
    let (recent_ts, excluded) = recent_bucket_ts(conn, now, cfg, params.k_recent)?;
    let mut meta = Numbers::from_iter([
        ("recent_ts".into(), json!(recent_ts)),
        ("suspect_excluded".into(), json!(excluded)),
        ("newest_ts".into(), json!(recent_ts.last())),
        ("considered".into(), 0.into()),
    ]);
    if recent_ts.is_empty() {
        return Ok((Vec::new(), meta));
    }
    let catalog = Catalog::new(conn)?;
    let mut stmt = conn.prepare_cached(
        "SELECT b.item_id,b.ts,b.avg_high,b.high_vol,b.avg_low,b.low_vol,
                i.name,i.buy_limit,i.members,l.item_id IS NOT NULL,
                l.high,l.high_time,l.low,l.low_time
         FROM bucket_5m b JOIN items i USING(item_id) LEFT JOIN latest l USING(item_id)
         WHERE b.ts IN (SELECT value FROM json_each(?)) ORDER BY b.item_id,b.ts",
    )?;
    let mut rows = stmt.query([serde_json::to_string(&recent_ts)?])?;
    let mut items = Vec::<ItemData>::new();
    while let Some(row) = rows.next()? {
        let id: i64 = row.get(0)?;
        if items.last().is_none_or(|item| item.item_id != id) {
            let mut item = catalog.item(row, 6)?;
            item.recent_ts = recent_ts.clone();
            item.recent.reserve(recent_ts.len());
            item.limit_used = exposure.limit_used.get(&id).copied().unwrap_or(0);
            item.limit_reset_at = exposure.limit_reset_at.get(&id).copied();
            item.active_buy = exposure.active_buys.contains(&id);
            item.held_inventory = exposure.held_items.contains(&id);
            if row.get::<_, bool>(9)? {
                item.latest = Some((row.get(10)?, row.get(11)?, row.get(12)?, row.get(13)?));
            }
            items.push(item);
        }
        items
            .last_mut()
            .expect("new item inserted")
            .recent
            .push(bucket(row)?);
    }
    meta.insert("considered".into(), items.len().into());
    Ok((items, meta))
}

pub(super) fn baseline_start(now: i64, cfg: &Config, params: &Params) -> i64 {
    cfg.model_epoch
        .max((now as f64 - params.baseline_days * 86_400.0) as i64)
}

pub fn load_baseline(
    conn: &Connection,
    item_ids: &[i64],
    now: i64,
    cfg: &Config,
    params: &Params,
) -> Result<Baselines> {
    let since = baseline_start(now, cfg, params);
    let suspects = quality::suspect_buckets(conn, "1h", since, now, cfg.suspect_share)?;
    let mut out: Baselines = item_ids.iter().map(|&id| (id, Vec::new())).collect();
    if out.is_empty() {
        return Ok(out);
    }
    let mut stmt = conn.prepare_cached(
        "SELECT item_id,ts,avg_high,high_vol,avg_low,low_vol
         FROM bucket_1h INDEXED BY bucket_1h_item_ts
         WHERE item_id IN (SELECT value FROM json_each(?)) AND ts>=? AND ts<=?
         ORDER BY item_id,ts",
    )?;
    let mut rows = stmt.query((serde_json::to_string(item_ids)?, since, now - HOUR))?;
    while let Some(row) = rows.next()? {
        let point = bucket(row)?;
        if !suspects.contains(&point.ts) {
            out.entry(row.get(0)?).or_default().push(point);
        }
    }
    Ok(out)
}

pub(crate) fn known_hours(
    conn: &Connection,
    since: i64,
    stop: i64,
    suspects: &BTreeSet<i64>,
) -> Result<BTreeSet<i64>> {
    let mut stmt = conn.prepare_cached(
        "SELECT ts FROM fetch_log WHERE endpoint='1h' AND n_items>0 AND ts>=? AND ts<=?",
    )?;
    let mut rows = stmt.query((since, stop))?;
    let mut known = BTreeSet::new();
    while let Some(row) = rows.next()? {
        let ts = row.get(0)?;
        if !suspects.contains(&ts) {
            known.insert(ts);
        }
    }
    Ok(known)
}

pub fn baseline_ts(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    params: &Params,
) -> Result<BTreeSet<i64>> {
    let since = baseline_start(now, cfg, params);
    let suspects = quality::suspect_buckets(conn, "1h", since, now, cfg.suspect_share)?;
    known_hours(conn, since, now - HOUR, &suspects)
}

pub fn recent_hours(
    conn: &Connection,
    item_ids: &[i64],
    now: i64,
    cfg: &Config,
) -> Result<(Baselines, BTreeSet<i64>)> {
    let params = Params {
        baseline_days: 26.0 / 24.0,
        ..Default::default()
    };
    Ok((
        load_baseline(conn, item_ids, now, cfg, &params)?,
        baseline_ts(conn, now, cfg, &params)?,
    ))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BaselineKey {
    first: i64,
    last: i64,
    suspects: BTreeSet<i64>,
    version: FetchVersion,
    identity: String,
}

type Cache = Mutex<Option<(BaselineKey, Arc<Baselines>)>>;
static HOUR_ROWS: Cache = Mutex::new(None);
static SESSION_ROWS: Cache = Mutex::new(None);

fn cached(
    cache: &Cache,
    conn: &Connection,
    ids: &BTreeSet<i64>,
    now: i64,
    cfg: &Config,
    params: &Params,
) -> Result<Arc<Baselines>> {
    let since = baseline_start(now, cfg, params);
    let first = since + (-since).rem_euclid(HOUR);
    let last = now.div_euclid(HOUR) * HOUR - HOUR;
    let mut suspects = quality::suspect_buckets(conn, "1h", since, now, cfg.suspect_share)?;
    suspects.retain(|&ts| ts <= last);
    let key = BaselineKey {
        first,
        last,
        suspects,
        version: fetch_version(conn, Period::OneHour, first, last + HOUR)?,
        identity: db::market_cache_identity(conn)?,
    };
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_none_or(|(old, _)| old != &key) {
        *guard = Some((key, Arc::new(Baselines::new())));
    }
    let (_, map) = guard.as_mut().expect("cache initialized");
    let missing: Vec<_> = ids
        .iter()
        .copied()
        .filter(|id| !map.contains_key(id))
        .collect();
    if !missing.is_empty() {
        let extra = load_baseline(conn, &missing, now, cfg, params)?;
        Arc::make_mut(map).extend(extra);
    }
    Ok(Arc::clone(map))
}

pub fn hour_baselines(
    conn: &Connection,
    item_ids: &BTreeSet<i64>,
    now: i64,
    cfg: &Config,
    params: &Params,
) -> Result<Arc<Baselines>> {
    cached(
        &HOUR_ROWS,
        conn,
        item_ids,
        now.div_euclid(HOUR) * HOUR,
        cfg,
        params,
    )
}

pub fn session_baselines(
    conn: &Connection,
    item_ids: &BTreeSet<i64>,
    now: i64,
    cfg: &Config,
    params: &Params,
) -> Result<Arc<Baselines>> {
    cached(&SESSION_ROWS, conn, item_ids, now, cfg, params)
}
