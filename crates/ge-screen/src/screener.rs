//! Construct engine input from a frozen decision time, account exposure and
//! known market buckets. Market-only caches can be shared across accounts.
mod account;
pub(crate) mod baselines;
mod hourly;
pub use account::*;
pub use baselines::*;
pub use hourly::*;

use crate::Result;
use ge_core::features::{BUCKET_5M, HOUR};
use ge_store::{config::Config, quality};
use rusqlite::Connection;

pub const LOOKBACK_5M_S: i64 = 6 * HOUR;

/// The k newest usable closed 5m buckets and the suspects skipped on the way.
pub fn recent_bucket_ts(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    k: i64,
) -> Result<(Vec<i64>, Vec<i64>)> {
    let since = cfg.model_epoch.max(now - LOOKBACK_5M_S);
    let suspects = quality::suspect_buckets(conn, "5m", since, now, cfg.suspect_share)?;
    let mut stmt=conn.prepare_cached(
        "SELECT ts FROM fetch_log WHERE endpoint='5m' AND n_items>0 AND ts>=? AND ts<=? ORDER BY ts DESC"
    )?;
    let mut rows = stmt.query((since, now - BUCKET_5M))?;
    let (mut recent, mut excluded) = (Vec::new(), Vec::new());
    while recent.len() as i64 != k {
        let Some(row) = rows.next()? else {
            break;
        };
        let ts = row.get(0)?;
        if suspects.contains(&ts) {
            excluded.push(ts);
        } else {
            recent.push(ts);
        }
    }
    recent.reverse();
    excluded.reverse();
    Ok((recent, excluded))
}

use crate::Error;
use ge_core::model::{Candidate, Context, Numbers, Params};
use ge_core::{filters, max_order, overnight_rule, pynum::round, score};
use ge_ledger::calibration;
use ge_store::{db, market::Period, reference_data};
use indexmap::IndexMap;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub type Screen = (Vec<Candidate>, Numbers);

/// Every account-dependent input participates in the key. Even with the
/// same market snapshot a new second may change forecasts and play windows.
#[derive(Clone, Debug, PartialEq)]
struct Decision {
    mode: String,
    now: i64,
    market: String,
    account: String,
    five: baselines::FetchVersion,
    hourly: baselines::FetchVersion,
    latest: Option<i64>,
    catalog: Option<i64>,
    shared_limits: BTreeMap<i64, Option<i64>>,
    params: Params,
    ctx: Context,
    cfg: Config,
    exposure: Exposure,
    slots: i64,
    ignored: BTreeSet<i64>,
}

static LAST: Mutex<Option<(Decision, Arc<Screen>)>> = Mutex::new(None);

fn failures(candidates: &[Candidate]) -> Numbers {
    let mut groups = IndexMap::<&str, i64>::new();
    for c in candidates.iter().filter(|c| !c.passed) {
        let reason = c
            .reasons
            .first()
            .map_or("(no reason given)", String::as_str);
        let prefix = reason.split(" (").next().unwrap_or(reason);
        let group = prefix.split(':').next().unwrap_or(prefix);
        *groups.entry(group).or_default() += 1;
    }
    // Like Counter.most_common, ties keep the order of the first failure.
    groups.sort_by(|_, a, _, b| b.cmp(a));
    groups
        .into_iter()
        .map(|(k, n)| (k.to_owned(), n.into()))
        .collect()
}

fn calibrated(params: &Params, summary: &Value, overnight: bool) -> Result<Params> {
    let band = if overnight {
        &summary["overnight_capture"]
    } else {
        summary
    };
    Ok(Params {
        capture: band["estimate"]
            .as_f64()
            .ok_or(Error::Corrupt("missing capture estimate"))?,
        kappa: summary["kappa"]
            .as_f64()
            .ok_or(Error::Corrupt("missing kappa"))?,
        ..params.clone()
    })
}

fn screen(conn: &Connection, key: &Decision) -> Result<Screen> {
    let start = Instant::now();
    let Decision {
        mode,
        now,
        cfg,
        params,
        ctx,
        exposure,
        slots,
        ignored,
        ..
    } = key;
    let (now, slots) = (*now, *slots);
    let ctx = Context {
        slots: Some(slots),
        ..ctx.clone()
    };
    let (mut items, mut meta) = load_stage1(conn, now, cfg, params, exposure)?;
    items.retain(|i| !ignored.contains(&i.item_id));
    meta.insert("considered".into(), items.len().into());
    let stage1 = Instant::now();
    let overnight = mode == "overnight";
    let universe = if overnight {
        overnight_universe(conn, now, cfg, ctx.bankroll)?
    } else {
        Arc::default()
    };
    let survivors: BTreeSet<_> = items
        .iter()
        .filter(|item| {
            if mode == "session" {
                return score::prefilter(item, params, Some(now));
            }
            (!item.members || params.members)
                && filters::resale_supported(item.item_id).is_none()
                && !item.active_buy
                && !item.held_inventory
                && item.buy_limit.is_some()
                && universe.contains(&item.item_id)
        })
        .map(|i| i.item_id)
        .collect();
    let prefilter = Instant::now();
    let baselines = if overnight {
        // Cache the full universe. Taking or freeing a slot changes exposure
        // without changing which market rows the next request needs.
        hour_baselines(conn, &universe, now, cfg, params)?
    } else {
        session_baselines(conn, &survivors, now, cfg, params)?
    };
    let (tiers, summaries) = calibration::capture_estimates(conn, now, cfg, params)?;
    let bands = summaries
        .iter()
        .map(|s| calibrated(params, s, overnight))
        .collect::<Result<Vec<_>>>()?;
    let known = baseline_ts(conn, now, cfg, params)?;
    let baseline = Instant::now();
    let groups: BTreeMap<_, _> = reference_data::load_buy_limit_groups()
        .iter()
        .map(|g| (g.group_id, &g.name))
        .collect();
    let mut candidates = Vec::with_capacity(items.len());
    let mut limits = BTreeMap::new();
    for mut item in items {
        let id = item.item_id;
        limits.insert(id, (item.buy_limit, item.limit_used));
        if survivors.contains(&id) {
            item.baseline = baselines[&id].clone();
            item.baseline_ts = Some(known.clone());
        }
        let p = tiers.get(&id).map_or(params, |&i| &bands[i]);
        let mut c = if overnight {
            overnight_rule::evaluate(&item, p, &ctx, None)
        } else {
            score::evaluate(&item, p, &ctx)
        };
        if let Some(name) = c.buy_limit_group.and_then(|id| groups.get(&id)) {
            c.numbers.insert("shared_group".into(), json!(name));
        }
        candidates.push(c);
    }
    let evaluate = Instant::now();
    if mode == "session" {
        hourly::with_relative_value(conn, now, cfg, &mut candidates)?;
    }
    let relative = Instant::now();
    // The failure counts describe the pre-plan evaluations. Once recorded,
    // let the planner reuse those candidates and their explanation maps.
    let prefiltered = candidates.len() - survivors.len();
    let passed = candidates.iter().filter(|c| c.passed).count();
    let failure_counts = failures(&candidates);
    let (mut ranked, plan) = score::rank_plan_owned(candidates, params, &ctx, Some(slots), mode);
    for c in &mut ranked {
        let (limit, used) = limits[&c.item_id];
        c.numbers.insert(
            "liquidity_tier".into(),
            tiers.get(&c.item_id).map(|i| i + 1).into(),
        );
        c.numbers.insert("buy_limit".into(), limit.into());
        c.numbers.insert(
            "limit_remaining".into(),
            limit.map(|n| (n - used).max(0)).into(),
        );
    }
    if mode == "session" {
        let flips = max_order::volume_flips(&ranked, params, &ctx, max_order::VOLUME_FLIP_ROWS);
        meta.insert("volume_flips".into(), json!(flips));
    }
    let rank = Instant::now();
    let ms = |a: Instant, b: Instant| round(b.duration_since(a).as_secs_f64() * 1000.);
    meta.extend(plan);
    meta.insert("prefiltered".into(), prefiltered.into());
    meta.insert("evaluated".into(), survivors.len().into());
    meta.insert("passed".into(), passed.into());
    meta.insert("failures".into(), Value::Object(failure_counts));
    meta.insert(
        "timings_ms".into(),
        json!({
            "stage1":ms(start,stage1),
            "prefilter":ms(stage1,prefilter),
            "baseline":ms(prefilter,baseline),
            "evaluate":ms(baseline,evaluate),
            "relative":ms(evaluate,relative),
            "rank":ms(relative,rank),
            "total":ms(start,rank),
        }),
    );
    meta.insert("free_slots".into(), slots.into());
    meta.insert("cached".into(), false.into());
    Ok((ranked, meta))
}

/// Apply free-slot and exposure limits before ranking. A caller can set
/// ctx.slots explicitly to plan a different budget or next-up list.
pub fn run_screen(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    params: &Params,
    ctx: &Context,
    mode: &str,
    ignored: &BTreeSet<i64>,
) -> Result<Screen> {
    let report = buy_limit_report(conn, now, &[])?;
    let limit_used = if mode == "session" {
        account::day_limit_used(conn, now, &report)?
    } else {
        account::limit_values(&report, |r| Some(r.used))
    };
    let limit_reset_at = if mode == "overnight" {
        account::limit_values(&report, |r| r.observed_clear_by)
    } else {
        BTreeMap::new()
    };
    let slots = match ctx.slots {
        Some(n) => n,
        None => free_slots(conn, params, Some(now))?,
    };
    let (recent_ts, excluded) = recent_bucket_ts(conn, now, cfg, params.k_recent)?;
    let stale_after = quality::bucket_stale_after_s("5m", cfg)?;
    if recent_ts
        .last()
        .is_none_or(|&newest| now - newest > stale_after)
    {
        let meta = Numbers::from_iter([
            ("recent_ts".into(), json!(recent_ts)),
            ("suspect_excluded".into(), json!(excluded)),
            ("newest_ts".into(), json!(recent_ts.last())),
            ("considered".into(), 0.into()),
            ("prefiltered".into(), 0.into()),
            ("evaluated".into(), 0.into()),
            ("passed".into(), 0.into()),
            ("failures".into(), json!({})),
            ("timings_ms".into(), json!({})),
            ("free_slots".into(), slots.into()),
            ("cached".into(), false.into()),
            ("stale".into(), true.into()),
        ]);
        return Ok((Vec::new(), meta));
    }
    let exposure = Exposure {
        limit_used,
        limit_reset_at,
        active_buys: active_buy_items(conn, now)?,
        held_items: held_item_ids(conn, now, params.hold_no_rebuy_h)?,
    };
    // Include the hour-aligned windows of the nested market scans even
    // when the decision falls partway through an hour.
    let t0 = now.div_euclid(HOUR) * HOUR;
    let (base_time, history) = if mode == "overnight" {
        (t0, overnight_rule::TRAIL_DAYS * 86_400)
    } else {
        (now, hourly::RELATIVE_HISTORY_S)
    };
    let start = baselines::baseline_start(base_time, cfg, params).min(cfg.since(t0 - history));
    let key = Decision {
        mode: mode.to_owned(),
        now,
        market: db::market_cache_identity(conn)?,
        account: conn.query_row(
            "SELECT file FROM pragma_database_list WHERE name='main'",
            [],
            |r| r.get(0),
        )?,
        five: baselines::fetch_version(
            conn,
            Period::FiveMin,
            cfg.model_epoch.max(now - LOOKBACK_5M_S),
            now,
        )?,
        hourly: baselines::fetch_version(conn, Period::OneHour, start, now)?,
        latest: conn.query_row("SELECT max(fetched_at) FROM latest", [], |r| r.get(0))?,
        catalog: conn.query_row("SELECT max(updated_at) FROM items", [], |r| r.get(0))?,
        shared_limits: account::group_limits(conn)?,
        params: params.clone(),
        ctx: ctx.clone(),
        cfg: cfg.clone(),
        exposure,
        slots,
        ignored: ignored.clone(),
    };
    let mut guard = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((old, result)) = guard.as_ref()
        && old == &key
    {
        let result = Arc::clone(result);
        drop(guard);
        let (ranked, mut meta) = result.as_ref().clone();
        meta.insert("cached".into(), true.into());
        return Ok((ranked, meta));
    }
    let result = screen(conn, &key)?;
    *guard = Some((key, Arc::new(result.clone())));
    Ok(result)
}
