//! Bucket coverage and data quality. The scheduler, health checks and screens share
//! these boundaries and the same partial-publication test.

use std::collections::{BTreeMap, BTreeSet};

use jiff::Timestamp;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::Config;
use crate::market::{self, Period};
use crate::{Error, Result};

pub const TRAILING_N: usize = 12;
pub const MIN_TRAILING: usize = 3;
pub const STALE_PRINT_S: i64 = 86400;
const WORST_N: usize = 5;
const DUPLICATES_NOTE: &str = "Duplicates can't happen: buckets are keyed (ts, item_id) and fetch_log (endpoint, ts), so a re-fetch updates in place. Revisions (rows changed or added after a bucket first had data) are the meaningful equivalent.";

pub fn align_down(time: f64, step: i64) -> i64 {
    (time.floor() as i64).div_euclid(step).saturating_mul(step)
}

pub fn oldest_closing_within(period: Period, now: f64, horizon_s: f64) -> i64 {
    let step = period.seconds();
    align_down(now - step as f64 - horizon_s, step).saturating_add(step)
}

pub fn first_delay_s(period: Period, cfg: &Config) -> i64 {
    match period {
        Period::FiveMin => cfg.first_delay_5m_s,
        Period::OneHour => cfg.first_delay_1h_s,
    }
}

pub fn bucket_stale_after_s(period: &str, cfg: &Config) -> Result<i64> {
    let period = Period::try_from(period)?;
    first_delay_s(period, cfg)
        .checked_add(2 * period.seconds() + 300)
        .ok_or_else(|| Error::Invalid("bucket stale threshold overflow".into()))
}

pub fn backfill_start(period: Period, now: f64, cfg: &Config) -> i64 {
    let start = cfg.since(match period {
        Period::FiveMin => (now - cfg.backfill_5m_days as f64 * 86400.0).ceil() as i64,
        Period::OneHour => cfg.backfill_1h_start.unwrap_or(cfg.model_epoch),
    });
    let step = period.seconds();
    // Round up to the first whole bucket after the epoch or requested start.
    start.saturating_add((-start.rem_euclid(step)).rem_euclid(step))
}

pub fn expected_buckets(period: Period, now: f64, cfg: &Config) -> impl Iterator<Item = i64> {
    let end = oldest_closing_within(period, now, cfg.settle_s as f64);
    (backfill_start(period, now, cfg)..end).step_by(period.seconds() as usize)
}

/// The trailing window contains only nonempty, non-suspect observations. An outage
/// therefore cannot lower the reference count until it appears to have recovered.
pub fn flag_suspects(
    counts: impl IntoIterator<Item = (i64, i64)>,
    share: f64,
) -> BTreeMap<i64, f64> {
    let mut result = BTreeMap::new();
    let mut tail = [0_i64; TRAILING_N];
    let mut len = 0;
    let mut next = 0;
    for (ts, count) in counts {
        if count == 0 {
            continue;
        }
        if len >= MIN_TRAILING {
            let mut sorted = tail;
            sorted[..len].sort();
            let a = sorted[(len - 1) / 2];
            let b = sorted[len / 2];
            let median = (i128::from(a) + i128::from(b)) as f64 / 2.0;
            if (count as f64) < share * median {
                result.insert(ts, median);
                continue;
            }
        }
        tail[next] = count;
        len = (len + 1).min(TRAILING_N);
        next = (next + 1) % TRAILING_N;
    }
    result
}

pub fn suspect_medians(
    conn: &Connection,
    period: &str,
    since: i64,
    until: i64,
    share: f64,
) -> Result<BTreeMap<i64, f64>> {
    // Look behind the requested range so its first bucket can also be evaluated.
    let warmup = 2 * TRAILING_N as i64 * Period::try_from(period)?.seconds();
    let mut stmt = conn.prepare_cached(
        "SELECT ts, n_items FROM fetch_log WHERE endpoint = ? AND ts >= ? AND ts < ? ORDER BY ts",
    )?;
    let rows = stmt
        .query_map(params![period, since.saturating_sub(warmup), until], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut flagged = flag_suspects(rows, share);
    flagged.retain(|ts, _| *ts >= since);
    Ok(flagged)
}

pub fn suspect_buckets(
    conn: &Connection,
    period: &str,
    since: i64,
    until: i64,
    share: f64,
) -> Result<BTreeSet<i64>> {
    Ok(suspect_medians(conn, period, since, until, share)?
        .into_keys()
        .collect())
}

pub fn newest_usable_bucket(
    conn: &Connection,
    period: &str,
    now: f64,
    cfg: &Config,
) -> Result<Option<i64>> {
    let since = cfg.since((now - 86400.0) as i64);
    let suspects = suspect_buckets(conn, period, since, now as i64, cfg.suspect_share)?;
    let last = now - Period::try_from(period)?.seconds() as f64;
    let mut stmt = conn.prepare_cached(
        "SELECT ts FROM fetch_log WHERE endpoint = ? AND n_items > 0
         AND ts >= ? AND ts <= ? ORDER BY ts DESC",
    )?;
    let mut rows = stmt.query(params![period, since, last])?;
    while let Some(row) = rows.next()? {
        let ts = row.get(0)?;
        if !suspects.contains(&ts) {
            return Ok(Some(ts));
        }
    }
    Ok(None)
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Run {
    pub first: i64,
    pub last: i64,
    pub count: i64,
}

pub fn compact_ranges(times: impl IntoIterator<Item = i64>, period_s: i64) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::new();
    for ts in times {
        if let Some(run) = runs.last_mut()
            && run.last.checked_add(period_s) == Some(ts)
        {
            run.last = ts;
            run.count += 1;
        } else {
            runs.push(Run {
                first: ts,
                last: ts,
                count: 1,
            });
        }
    }
    runs
}

#[derive(Serialize, Deserialize)]
struct Suspect {
    ts: i64,
    n_items: i64,
    median: f64,
}

#[derive(Serialize, Deserialize)]
struct Revision {
    ts: i64,
    revised: i64,
    n_items: i64,
}

#[derive(Serialize, Deserialize)]
struct Endpoint {
    endpoint: String,
    period_s: i64,
    start: Option<i64>,
    end: Option<i64>,
    expected: i64,
    fetched: i64,
    missing: i64,
    missing_ranges: Vec<Run>,
    empty_ranges: Vec<Run>,
    suspect: Vec<Suspect>,
    revisions: i64,
    worst_revisions: Vec<Revision>,
}

#[derive(Serialize, Deserialize)]
struct Latest {
    last_ok_at: Option<i64>,
    age_s: Option<f64>,
    n_items: i64,
    stale_24h: i64,
    stale_share: Option<f64>,
}

#[derive(Serialize, Deserialize)]
struct Report {
    generated_at: f64,
    suspect_share: f64,
    endpoints: [Endpoint; 2],
    latest: Latest,
    duplicates: String,
}

fn endpoint_report(conn: &Connection, period: Period, now: f64, cfg: &Config) -> Result<Endpoint> {
    let endpoint = period.as_str();
    let p = period.seconds();
    let start = backfill_start(period, now, cfg);
    let stop = oldest_closing_within(period, now, cfg.settle_s as f64);
    let expected = stop.saturating_sub(start).max(0) / p;
    let mut stmt = conn.prepare_cached(
        "SELECT ts, n_items, revised FROM fetch_log
         WHERE endpoint = ? AND ts >= ? AND ts < ? ORDER BY ts",
    )?;
    let mut rows = stmt.query(params![endpoint, start, stop])?;
    let mut fetched = BTreeMap::new();
    let mut worst = Vec::new();
    let mut revisions: i64 = 0;
    while let Some(row) = rows.next()? {
        let ts = row.get(0)?;
        let n_items = row.get(1)?;
        let revised = row.get(2)?;
        fetched.insert(ts, n_items);
        if revised != 0 {
            revisions = revisions
                .checked_add(revised)
                .ok_or_else(|| Error::Invalid("revision count overflow".into()))?;
            worst.push(Revision {
                ts,
                revised,
                n_items,
            });
        }
    }
    worst.sort_by_key(|r| (std::cmp::Reverse(r.revised), r.ts));
    worst.truncate(WORST_N);
    let suspect = suspect_medians(conn, endpoint, start, stop, cfg.suspect_share)?
        .into_iter()
        .map(|(ts, median)| {
            let n_items = *fetched
                .get(&ts)
                .ok_or_else(|| Error::Invalid("fetch log changed during report".into()))?;
            Ok(Suspect {
                ts,
                n_items,
                median,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let missing = expected_buckets(period, now, cfg).filter(|ts| !fetched.contains_key(ts));
    let empty = fetched
        .iter()
        .filter_map(|(&ts, &n)| (n == 0).then_some(ts));
    Ok(Endpoint {
        endpoint: endpoint.to_owned(),
        period_s: p,
        start: (expected > 0).then_some(start),
        end: (expected > 0).then(|| stop - p),
        expected,
        fetched: fetched.len() as i64,
        missing: expected - fetched.len() as i64,
        missing_ranges: compact_ranges(missing, p),
        empty_ranges: compact_ranges(empty, p),
        suspect,
        revisions,
        worst_revisions: worst,
    })
}

pub fn quality_report(conn: &Connection, now: f64, cfg: &Config) -> Result<Value> {
    let last_ok_at = market::get_poll_state(conn, "latest")?.and_then(|state| state.last_ok_at);
    let (n_items, stale_24h): (i64, i64) = conn.query_row(
        "SELECT count(*), coalesce(sum(max(coalesce(high_time, 0), coalesce(low_time, 0)) < ?), 0)
         FROM latest",
        [now - STALE_PRINT_S as f64],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;
    Ok(serde_json::to_value(Report {
        generated_at: now,
        suspect_share: cfg.suspect_share,
        endpoints: [
            endpoint_report(conn, Period::OneHour, now, cfg)?,
            endpoint_report(conn, Period::FiveMin, now, cfg)?,
        ],
        latest: Latest {
            last_ok_at,
            age_s: last_ok_at.map(|at| now - at as f64),
            n_items,
            stale_24h,
            stale_share: (n_items != 0).then(|| stale_24h as f64 / n_items as f64),
        },
        duplicates: DUPLICATES_NOTE.to_owned(),
    })?)
}

pub fn fmt_ts(ts: Option<f64>, tz: &str) -> Result<String> {
    let Some(ts) = ts else { return Ok("-".into()) };
    let micros = (ts * 1_000_000.0).round_ties_even() as i64;
    Ok(Timestamp::from_microsecond(micros)?
        .to_zoned(jiff::tz::TimeZoneDatabase::bundled().get(tz)?)
        .strftime("%Y-%m-%d %H:%M %Z")
        .to_string())
}

pub fn fmt_age(seconds: Option<f64>) -> String {
    match seconds {
        None => "never".into(),
        Some(s) if s < 120.0 => format!("{s:.0} s"),
        Some(s) if s < 7200.0 => format!("{:.0} min", s / 60.0),
        Some(s) if s < 172800.0 => format!("{:.1} h", s / 3600.0),
        Some(s) => format!("{:.1} d", s / 86400.0),
    }
}

fn describe<T>(rows: &[T], render: impl Fn(&T) -> Result<String>) -> Result<String> {
    if rows.is_empty() {
        Ok("none".into())
    } else {
        Ok(rows
            .iter()
            .map(render)
            .collect::<Result<Vec<_>>>()?
            .join(", "))
    }
}

fn ranges_text(runs: &[Run], tz: &str) -> Result<String> {
    describe(runs, |run| {
        let first = fmt_ts(Some(run.first as f64), tz)?;
        if run.count == 1 {
            Ok(first)
        } else {
            let last = fmt_ts(Some(run.last as f64), tz)?;
            Ok(format!("{first} .. {last} ({})", run.count))
        }
    })
}

/// Match the Python CLI's output, including whitespace, date labels and rounding.
pub fn render_text(report: &Value, tz: &str) -> Result<String> {
    let report = Report::deserialize(report)?;
    let time = |ts: i64| fmt_ts(Some(ts as f64), tz);
    let mut lines = vec![
        format!("Data quality at {}", fmt_ts(Some(report.generated_at), tz)?),
        String::new(),
    ];
    for e in report.endpoints {
        let span = match (e.start, e.end) {
            (Some(start), Some(end)) => format!("{} .. {}", time(start)?, time(end)?),
            _ => "none yet".into(),
        };
        let suspects = describe(&e.suspect, |s| {
            Ok(format!(
                "{} ({} vs {:.0})",
                time(s.ts)?,
                s.n_items,
                s.median
            ))
        })?;
        let mut revisions = format!("  revisions: {} rows", e.revisions);
        if !e.worst_revisions.is_empty() {
            revisions.push_str("; worst: ");
            revisions.push_str(&describe(&e.worst_revisions, |r| {
                Ok(format!("{} ({} of {})", time(r.ts)?, r.revised, r.n_items))
            })?);
        }
        lines.extend([
            format!("/{}  {span}", e.endpoint),
            format!(
                "  expected {}, fetched {}, missing {}",
                e.expected, e.fetched, e.missing
            ),
            format!("  missing: {}", ranges_text(&e.missing_ranges, tz)?),
            format!("  settled empty: {}", ranges_text(&e.empty_ranges, tz)?),
            format!(
                "  suspect (< {:.0}% of trailing median items): {suspects}",
                report.suspect_share * 100.0
            ),
            revisions,
            String::new(),
        ]);
    }
    let latest = report.latest;
    let share = latest
        .stale_share
        .map_or_else(|| "-".into(), |s| format!("{:.1}%", s * 100.0));
    let success = latest
        .age_s
        .map_or_else(|| "never".into(), |s| format!("{} ago", fmt_age(Some(s))));
    lines.extend([
        format!(
            "/latest  last success {success}; {} items, {} ({share}) with the newest print older than 24 h",
            latest.n_items, latest.stale_24h,
        ),
        String::new(),
        report.duplicates,
    ]);
    Ok(lines.join("\n"))
}
