//! Liquidity, family context, historical dips, and overnight quotes. The
//! expensive scans lock independently. Their caches contain market rows only.

use super::account::{day_limit_used, limit_values};
use super::baselines::{FetchVersion, bucket, catalog_items, fetch_version, known_hours};
use super::{
    active_buy_items, baseline_ts, buy_limit_report, held_item_ids, hour_baselines, load_baseline,
};
use crate::Result;
use ge_core::features::HOUR;
use ge_core::indicators::{self, Pair, RelativeValue, Spread};
use ge_core::model::{Bucket, Candidate, Context, Params};
use ge_core::overnight_signals::{self, Dip};
use ge_core::tax::net_proceeds;
use ge_core::{filters, overnight_rule};
use ge_store::{config::Config, db, market::Period, quality, reference_data};
use indexmap::IndexMap;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

pub(super) const RELATIVE_HISTORY_S: i64 = (indicators::WINDOW_H + indicators::FFILL_H) * HOUR;
pub const DIP_HISTORY_S: i64 = (overnight_signals::RECORD_DAYS + 1) * 86_400 + 2 * HOUR;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Relative {
    pub spreads: Vec<Spread>,
    pub values: IndexMap<i64, RelativeValue>,
    pub mids: BTreeMap<i64, f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DipRow {
    pub item_id: i64,
    pub name: String,
    pub dip: Dip,
    pub buy_limit: i64,
    pub limit_used: i64,
    pub limit_reset_at: Option<i64>,
    pub buy_limit_group: Option<i64>,
}

pub type HourDips = BTreeMap<i64, (Dip, (f64, bool))>;

#[derive(Debug, PartialEq)]
struct Key {
    t0: i64,
    since: i64,
    version: FetchVersion,
    identity: String,
    suspect_share: f64,
    bankroll: Option<i64>,
}

impl Key {
    fn new(conn: &Connection, now: i64, cfg: &Config, seconds: i64) -> Result<Self> {
        let t0 = now.div_euclid(HOUR) * HOUR;
        let since = cfg.model_epoch.max(t0 - seconds);
        Ok(Self {
            t0,
            since,
            version: fetch_version(conn, Period::OneHour, since, t0)?,
            identity: db::market_cache_identity(conn)?,
            suspect_share: cfg.suspect_share,
            bankroll: None,
        })
    }
    fn known(&self, conn: &Connection, now: i64) -> Result<BTreeSet<i64>> {
        let suspects = quality::suspect_buckets(conn, "1h", self.since, now, self.suspect_share)?;
        known_hours(conn, self.since, self.t0 - 1, &suspects)
    }
}

type Cache<T> = Mutex<Option<(Key, Arc<T>)>>;
static DIPS: Cache<HourDips> = Mutex::new(None);
static UNIVERSE: Cache<BTreeSet<i64>> = Mutex::new(None);
static RELATIVE: Cache<Relative> = Mutex::new(None);

fn cached<T>(cache: &Cache<T>, key: Key, scan: impl FnOnce(&Key) -> Result<T>) -> Result<Arc<T>> {
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((old, value)) = guard.as_ref()
        && old == &key
    {
        return Ok(Arc::clone(value));
    }
    let result = Arc::new(scan(&key)?);
    *guard = Some((key, Arc::clone(&result)));
    Ok(result)
}

fn universe_stats(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    ids: Option<&[i64]>,
) -> Result<BTreeMap<i64, (f64, bool)>> {
    let key = Key::new(conn, now, cfg, overnight_rule::TRAIL_DAYS * 86_400)?;
    let known = key.known(conn, now)?;
    let since = key.t0 - 4 * HOUR;
    let days = known.len().max(1) as f64 / 24.0;
    let floor = overnight_rule::MIN_TWO_SIDED * known.len() as f64 * (1.0 - 1e-9);
    let mut stmt = conn.prepare_cached(
        "SELECT item_id,sum(coalesce(avg_low,0)*low_vol+coalesce(avg_high,0)*high_vol),
                sum(avg_low IS NOT NULL AND avg_high IS NOT NULL),
                sum(ts>=?1 AND avg_low IS NOT NULL),sum(ts>=?1 AND avg_high IS NOT NULL)
         FROM bucket_1h WHERE ts IN (SELECT value FROM json_each(?2))
         AND (?3 IS NULL OR item_id IN (SELECT value FROM json_each(?3))) GROUP BY item_id",
    )?;
    let subset = ids.map(serde_json::to_string).transpose()?;
    let rows = stmt.query_map((since, serde_json::to_string(&known)?, subset), |row| {
        let gp: f64 = row.get(1)?;
        let two_sided: f64 = row.get(2)?;
        let lows: i64 = row.get(3)?;
        let highs: i64 = row.get(4)?;
        Ok((
            row.get(0)?,
            (gp / days, two_sided >= floor && lows.min(highs) >= 2),
        ))
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

fn in_universe((gp_per_day, two_sided): (f64, bool), bankroll: i64) -> bool {
    let floor = overnight_rule::MIN_TURNOVER_SHARE * bankroll.max(0) as f64 * (1.0 - 1e-9);
    two_sided && gp_per_day >= floor
}

pub fn overnight_universe(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    bankroll: i64,
) -> Result<Arc<BTreeSet<i64>>> {
    let mut key = Key::new(conn, now, cfg, overnight_rule::TRAIL_DAYS * 86_400)?;
    key.bankroll = Some(bankroll);
    cached(&UNIVERSE, key, |_| {
        Ok(universe_stats(conn, now, cfg, None)?
            .into_iter()
            .filter_map(|(id, stats)| in_universe(stats, bankroll).then_some(id))
            .collect())
    })
}

pub fn hour_dips(conn: &Connection, now: i64, cfg: &Config) -> Result<Arc<HourDips>> {
    let key = Key::new(conn, now, cfg, DIP_HISTORY_S)?;
    cached(&DIPS, key, |key| {
        let t0 = key.t0;
        let known = key.known(conn, t0)?;
        let day_hours: Vec<_> = known.range(t0 - 25 * HOUR..).copied().collect();
        let mut day = BTreeMap::<i64, BTreeMap<i64, Bucket>>::new();
        let mut stmt = conn.prepare_cached(
            "SELECT item_id,ts,avg_high,high_vol,avg_low,low_vol FROM bucket_1h
             WHERE ts IN (SELECT value FROM json_each(?))",
        )?;
        let mut rows = stmt.query([serde_json::to_string(&day_hours)?])?;
        while let Some(row) = rows.next()? {
            let point = bucket(row)?;
            day.entry(row.get(0)?).or_default().insert(point.ts, point);
        }
        let gated: Vec<_> = day
            .into_iter()
            .filter_map(|(id, hours)| {
                overnight_signals::dip_at(&hours, &known, t0 - HOUR).map(|_| id)
            })
            .collect();
        if gated.is_empty() {
            return Ok(HourDips::new());
        }
        let stats = universe_stats(conn, now, cfg, Some(&gated))?;
        let liquid: Vec<_> = stats
            .iter()
            .filter_map(|(&id, st)| st.1.then_some(id))
            .collect();
        let params = Params {
            baseline_days: DIP_HISTORY_S as f64 / 86_400.0,
            ..Default::default()
        };
        let history = load_baseline(conn, &liquid, t0, cfg, &params)?;
        let mut dips = HourDips::new();
        for (id, rows) in history {
            let hours = rows.into_iter().map(|b| (b.ts, b)).collect();
            if let Some(d) = overnight_signals::dip(&hours, &known, t0) {
                dips.insert(id, (d, stats[&id]));
            }
        }
        Ok(dips)
    })
}

/// The ingest worker may prime market-only scans from a separate read
/// connection. Neither scan needs access to a player account.
pub fn warm_hour_dips(cfg: &Config, now: i64) -> Result<()> {
    let conn = db::market_connection(cfg, true)?;
    let tx = conn.unchecked_transaction()?;
    hour_dips(&tx, now, cfg)?;
    relative_value(&tx, now, cfg)?;
    tx.commit()?;
    Ok(())
}

pub fn hour_dip_bids(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    bankroll: i64,
) -> Result<BTreeMap<i64, i64>> {
    Ok(hour_dips(conn, now, cfg)?
        .iter()
        .filter_map(|(&id, (d, stats))| in_universe(*stats, bankroll).then_some((id, d.bid)))
        .collect())
}

pub fn dip_rows(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    params: &Params,
    bankroll: i64,
    day: bool,
) -> Result<Vec<DipRow>> {
    let exempt = reference_data::load_tax_exempt();
    let dips = hour_dips(conn, now, cfg)?;
    let ids: BTreeSet<_> = dips
        .iter()
        .filter_map(|(&id, (d, stats))| {
            (in_universe(*stats, bankroll)
                && net_proceeds(d.ask, exempt.contains(&id)) - d.bid
                    >= params.min_unit_profit.max(1))
            .then_some(id)
        })
        .collect();
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut blocked = held_item_ids(conn, now, params.hold_no_rebuy_h)?;
    blocked.extend(active_buy_items(conn, now)?);
    let report = buy_limit_report(conn, now, &[])?;
    let used = if day {
        day_limit_used(conn, now, &report)?
    } else {
        limit_values(&report, |r| Some(r.used))
    };
    let clear_by = limit_values(&report, |r| r.observed_clear_by);
    let mut out = Vec::new();
    for item in catalog_items(conn, &ids)? {
        let id = item.item_id;
        let Some(limit) = item.buy_limit else {
            continue;
        };
        if blocked.contains(&id)
            || filters::resale_supported(id).is_some()
            || (item.members && !params.members)
        {
            continue;
        }
        out.push(DipRow {
            item_id: id,
            name: item.name,
            dip: dips[&id].0.clone(),
            buy_limit: limit,
            limit_used: used.get(&id).copied().unwrap_or(0),
            limit_reset_at: clear_by.get(&id).copied(),
            buy_limit_group: item.buy_limit_group,
        });
    }
    Ok(out)
}

pub fn relative_value(conn: &Connection, now: i64, cfg: &Config) -> Result<Arc<Relative>> {
    let key = Key::new(conn, now, cfg, RELATIVE_HISTORY_S)?;
    cached(&RELATIVE, key, |key| {
        let t0 = key.t0;
        let families = reference_data::load_item_families();
        let doses: BTreeMap<_, _> = families
            .iter()
            .flat_map(|f| &f.items)
            .map(|i| (i.item_id, i.doses))
            .collect();
        let pairs: Vec<_> = families
            .iter()
            .flat_map(|f| &f.pairs)
            .map(|&(a, b)| Pair {
                a,
                b,
                doses_a: doses[&a],
                doses_b: doses[&b],
            })
            .collect();
        let ids: BTreeSet<_> = pairs.iter().flat_map(|p| [p.a, p.b]).collect();
        let params = Params {
            baseline_days: (t0 - key.since) as f64 / 86_400.0,
            ..Default::default()
        };
        let history = load_baseline(conn, &ids.into_iter().collect::<Vec<_>>(), t0, cfg, &params)?;
        let known = key.known(conn, t0)?;
        let spreads = indicators::spreads(&history, &pairs, t0, Some(&known));
        let values = indicators::most_extreme(&spreads);
        let mut mids = BTreeMap::new();
        if let Some(last) = indicators::newest_hour(t0, Some(&known)) {
            let oldest = last - indicators::FFILL_H * HOUR;
            for (id, rows) in history {
                let mid = rows
                    .iter()
                    .rev()
                    .take_while(|b| b.ts >= oldest)
                    .filter(|b| known.contains(&b.ts))
                    .find_map(|b| Some((b.avg_low? + b.avg_high?) / 2.0));
                if let Some(mid) = mid {
                    mids.insert(id, mid);
                }
            }
        }
        Ok(Relative {
            spreads,
            values,
            mids,
        })
    })
}

fn flags(relative: &Relative) -> IndexMap<i64, String> {
    let items: BTreeMap<_, _> = reference_data::load_item_families()
        .iter()
        .flat_map(|f| &f.items)
        .map(|i| (i.item_id, i))
        .collect();
    relative
        .values
        .iter()
        .filter_map(|(&id, v)| {
            let partner = items.get(&v.partner)?;
            indicators::tag(v, &partner.name, &partner.variant).map(|text| (id, text))
        })
        .collect()
}

pub fn relative_flags(conn: &Connection, now: i64, cfg: &Config) -> Result<IndexMap<i64, String>> {
    Ok(flags(relative_value(conn, now, cfg)?.as_ref()))
}

pub(super) fn with_relative_value(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    candidates: &mut [Candidate],
) -> Result<()> {
    let relative = relative_value(conn, now, cfg)?;
    if relative.values.is_empty() {
        return Ok(());
    }
    let flags = flags(&relative);
    for c in candidates {
        if let Some(value) = relative.values.get(&c.item_id) {
            if let Some(flag) = flags.get(&c.item_id) {
                c.flags.push(flag.clone());
            }
            c.numbers.insert("relative_z".into(), value.z.into());
        }
    }
    Ok(())
}

/// Standing orders are keyed by GE slot. Charge only actual purchases
/// against each slot's outstanding quantity, excluding its own reservation.
pub fn rule_quotes(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    params: &Params,
    ctx: &Context,
    item_ids: &[i64],
    standing_orders: Option<&BTreeMap<i64, (i64, i64)>>,
) -> Result<BTreeMap<i64, Candidate>> {
    let orders: Vec<_> = match standing_orders {
        Some(orders) => orders
            .iter()
            .map(|(&slot, &(id, qty))| (slot, id, Some(qty)))
            .collect(),
        None => item_ids.iter().map(|&id| (id, id, None)).collect(),
    };
    let universe = overnight_universe(conn, now, cfg, ctx.bankroll)?;
    let ids: BTreeSet<_> = orders
        .iter()
        .filter_map(|(_, id, _)| universe.contains(id).then_some(*id))
        .collect();
    if ids.is_empty() {
        return Ok(BTreeMap::new());
    }
    let baselines = hour_baselines(conn, &ids, now, cfg, params)?;
    let known = baseline_ts(conn, now, cfg, params)?;
    let report = buy_limit_report(conn, now, &[])?;
    let purchased = limit_values(&report, |r| Some(r.observed_qty));
    let clear_by = limit_values(&report, |r| r.observed_clear_by);
    let mut items = BTreeMap::new();
    for mut item in catalog_items(conn, &ids)? {
        let id = item.item_id;
        item.limit_used = purchased.get(&id).copied().unwrap_or(0);
        item.limit_reset_at = clear_by.get(&id).copied();
        item.baseline = baselines[&id].clone();
        item.baseline_ts = Some(known.clone());
        items.insert(id, item);
    }
    Ok(orders
        .into_iter()
        .filter_map(|(key, id, qty)| {
            items
                .get(&id)
                .map(|item| (key, overnight_rule::evaluate(item, params, ctx, qty)))
        })
        .collect())
}
