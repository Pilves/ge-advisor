//! Hourly conversion scan. Market history and verified recipes are shared.
//! The wallet, remaining allowance and hidden keys are applied for each user.
use crate::screener::{
    self,
    baselines::{FetchVersion, fetch_version, known_hours},
};
use crate::{Error, Result};
use ge_core::conversions::{self as cv, Conversion, HOUR, Limits, Reading, Readings, Series};
use ge_core::model::Params;
use ge_store::{config::Config, db, market::Period, quality, reference_data};
use indexmap::IndexMap;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

pub const SPAN_H: i64 = cv::WINDOW_H + 2 + cv::PRICE_FRESH_H;

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct HourScan {
    pub newest: Option<i64>,
    pub readings: IndexMap<String, Readings>,
    pub limits: Limits,
}

#[derive(Debug, PartialEq)]
struct Key {
    market: String,
    since: i64,
    end: i64,
    version: FetchVersion,
    mapping: Option<i64>,
    share: f64,
}

static HOUR_SCAN: Mutex<Option<(Key, Arc<HourScan>)>> = Mutex::new(None);

fn series_for(
    conn: &Connection,
    cfg: &Config,
    end: i64,
    conversions: &[&Conversion],
    hours: i64,
) -> Result<Series> {
    let ids: BTreeSet<_> = conversions.iter().flat_map(|c| c.items()).collect();
    let params = Params {
        baseline_days: hours as f64 / 24.0,
        ..Default::default()
    };
    let history = screener::load_baseline(
        conn,
        &ids.into_iter().collect::<Vec<_>>(),
        end,
        cfg,
        &params,
    )?;
    Ok(history
        .into_iter()
        .map(|(id, rows)| (id, rows.into_iter().map(|b| (b.ts, b)).collect()))
        .collect())
}

fn scan(conn: &Connection, cfg: &Config, key: &Key) -> Result<HourScan> {
    let suspects = quality::suspect_buckets(conn, "1h", key.since, key.end, key.share)?;
    let known = known_hours(conn, key.since, key.end - 1, &suspects)?;
    let Some(&newest) = known.last() else {
        return Ok(HourScan::default());
    };
    let mut recipes: Vec<_> = reference_data::load_conversions().iter().collect();
    let exempt = reference_data::load_tax_exempt();
    // Reject only quotes that cannot reach the floor at any bankroll, then
    // load the full two-week history solely for the remaining recipes.
    let hours = (key.end - newest) / HOUR + cv::PRICE_FRESH_H + 1;
    let recent = series_for(conn, cfg, key.end, &recipes, hours)?;
    recipes.retain(|c| {
        [newest, newest - HOUR].into_iter().all(|ts| {
            let q = cv::quote(c, &recent, ts, exempt);
            cv::can_reach_floor(q.as_ref())
        })
    });
    let series = if recipes.is_empty() {
        Series::new()
    } else {
        series_for(conn, cfg, key.end, &recipes, SPAN_H)?
    };
    let ids: Vec<_> = series.keys().collect();
    let limits:Limits=conn.prepare_cached(
        "SELECT item_id,buy_limit FROM items WHERE buy_limit!=0 AND item_id IN (SELECT value FROM json_each(?))"
    )?.query_map([serde_json::to_string(&ids)?],|r|Ok((r.get(0)?,r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
    let readings = recipes
        .into_iter()
        .map(|c| {
            (
                c.key.clone(),
                cv::readings(c, &series, newest, &limits, exempt),
            )
        })
        .collect();
    Ok(HourScan {
        newest: Some(newest),
        readings,
        limits,
    })
}

pub fn hour_scan(conn: &Connection, now: i64, cfg: &Config) -> Result<Arc<HourScan>> {
    let t0 = now.div_euclid(HOUR) * HOUR;
    let fetched: Option<i64> = conn.query_row(
        "SELECT max(ts) FROM fetch_log WHERE endpoint='1h' AND n_items>0 AND ts<?",
        [t0],
        |row| row.get(0),
    )?;
    let Some(fetched) = fetched.filter(|&ts| ts >= t0 - 2 * HOUR) else {
        return Ok(Arc::default());
    };
    let end = fetched + HOUR;
    let since = cfg.model_epoch.max(end - SPAN_H * HOUR);
    let key = Key {
        market: db::market_cache_identity(conn)?,
        since,
        end,
        share: cfg.suspect_share,
        version: fetch_version(conn, Period::OneHour, since, end)?,
        mapping: conn.query_row("SELECT max(updated_at) FROM items", [], |row| row.get(0))?,
    };
    let mut guard = HOUR_SCAN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((old, result)) = guard.as_ref()
        && old == &key
    {
        return Ok(Arc::clone(result));
    }
    let result = Arc::new(scan(conn, cfg, &key)?);
    *guard = Some((key, Arc::clone(&result)));
    Ok(result)
}

pub fn warm(cfg: &Config, now: i64) -> Result<()> {
    let conn = db::market_connection(cfg, true)?;
    let tx = conn.unchecked_transaction()?;
    hour_scan(&tx, now, cfg)?;
    tx.commit()?;
    Ok(())
}

fn row(
    c: &Conversion,
    r: &Reading,
    limits: &Limits,
    used: &Limits,
    bankroll: i64,
    coins: i64,
) -> Result<Option<Value>> {
    let q = &r.quote;
    let mut left = Limits::new();
    for leg in c.bought() {
        let Some(&limit) = limits.get(&leg.item_id) else {
            return Ok(None);
        };
        left.insert(
            leg.item_id,
            limit - used.get(&leg.item_id).copied().unwrap_or(0),
        );
    }
    let mut n = cv::actions_allowed(c, &q.cost, coins, &left).ok_or(Error::Overflow)?;
    let mut bound = if Some(n) == q.cost.affordable(coins) {
        "coins"
    } else {
        "buy limit"
    };
    let position = cv::position_actions(r, bankroll).ok_or(Error::Overflow)?;
    if position < n {
        n = position;
        bound = "position cap";
    }
    let share = bankroll.div_euclid(cv::POSITION_SLOTS);
    let whole = cv::affordable_batch(c, q, n, coins.min(share))
        .ok_or(Error::Corrupt("conversion price count"))?;
    if whole < n {
        n = whole;
        bound = if coins <= share {
            "coins"
        } else {
            "position cap"
        };
    }
    if n <= 0 {
        return Ok(None);
    }
    let rate = c.actions_per_hour;
    let median = r
        .median
        .as_ref()
        .ok_or(Error::Corrupt("conversion median"))?;
    let mut buys = Vec::new();
    for (leg, price) in c.bought().zip(q.buy.iter().chain(&q.consumables)) {
        buys.push((leg, price, leg.qty.ceil_mul(n).ok_or(Error::Overflow)?));
    }
    let sells: Vec<_> = c.outputs.iter().zip(&q.sell).collect();
    Ok(Some(json!({
        "key":c.key,
        "name":c.name,
        "action":c.action,
        "requirements":c.requirements,
        "source":c.source,
        "buys":buys,
        "sells":sells,
        "coins_out":c.coins_out,
        "per_action":q.margin.floor_mul(1).ok_or(Error::Overflow)?,
        "normal_action":median.round_mul(1).ok_or(Error::Overflow)?,
        "per_hour":q.margin.floor_mul(rate).ok_or(Error::Overflow)?,
        "normal_hour":median.round_mul(rate).ok_or(Error::Overflow)?,
        "actions":n,
        "bound":bound,
        "profit":q.margin.floor_mul(n).ok_or(Error::Overflow)?,
        "ts":r.ts,
    })))
}

pub fn rows(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    bankroll: i64,
    coins: i64,
    hidden: &BTreeSet<String>,
) -> Result<Vec<Value>> {
    let scan = hour_scan(conn, now, cfg)?;
    if scan
        .newest
        .is_none_or(|ts| ts < now.div_euclid(HOUR) * HOUR - 2 * HOUR)
    {
        return Ok(Vec::new());
    }
    let found: Vec<_> = reference_data::load_conversions()
        .iter()
        .filter(|c| !hidden.contains(&c.key))
        .filter_map(|c| {
            let (now, before) = scan.readings.get(&c.key)?;
            cv::unusual(now.as_ref(), before.as_ref(), bankroll).then_some((c, now.as_ref()?))
        })
        .collect();
    if found.is_empty() {
        return Ok(Vec::new());
    }
    let used = screener::load_limit_used(conn, now)?;
    let mut out = Vec::new();
    for (c, r) in found {
        if let Some(value) = row(c, r, &scan.limits, &used, bankroll, coins)? {
            out.push(value);
        }
    }
    let excess = |r: &Value| {
        i128::from(r["per_hour"].as_i64().unwrap()) - i128::from(r["normal_hour"].as_i64().unwrap())
    };
    out.sort_by(|a, b| {
        excess(b)
            .cmp(&excess(a))
            .then_with(|| a["name"].as_str().cmp(&b["name"].as_str()))
    });
    Ok(out)
}
