//! Observed volume, price and time-of-day statistics for one item.

use crate::model::Bucket;
use crate::pynum::{median, round, sum};
use crate::tax::unit_profit;
use jiff::{
    Timestamp,
    tz::{TimeZone, TimeZoneDatabase},
};
use serde_json::{Map, Value};
use std::collections::BTreeSet;

pub const MAD_SCALE: f64 = 1.4826;
pub const HOUR: i64 = 3_600;
pub const BUCKET_5M: i64 = 300;
pub const BUCKETS_PER_HOUR: i64 = HOUR / BUCKET_5M;

pub fn mad_sigma(values: &[f64]) -> f64 {
    let center = median(values);
    let absolute: Vec<_> = values.iter().map(|v| (v - center).abs()).collect();
    MAD_SCALE * median(&absolute)
}

pub fn two_sided(b: &Bucket) -> bool {
    b.avg_low.is_some() && b.avg_high.is_some()
}

pub fn lows(buckets: &[Bucket]) -> Vec<f64> {
    buckets.iter().filter_map(|b| b.avg_low).collect()
}

pub fn highs(buckets: &[Bucket]) -> Vec<f64> {
    buckets.iter().filter_map(|b| b.avg_high).collect()
}

pub fn mids(buckets: &[Bucket]) -> Vec<f64> {
    buckets
        .iter()
        .filter_map(|b| Some((b.avg_low? + b.avg_high?) / 2.0))
        .collect()
}

pub fn spreads(buckets: &[Bucket]) -> Vec<f64> {
    buckets
        .iter()
        .filter_map(|b| Some(b.avg_high? - b.avg_low?))
        .collect()
}

/// Absent rows count against persistence. A revised row supersedes its earlier
/// occurrence, retaining one price per timestamp in this short (usually 12) window.
pub fn persistent_count(recent_ts: &[i64], recent: &[Bucket], exempt: bool) -> i64 {
    recent_ts
        .iter()
        .filter(|&&ts| {
            let Some(row) = recent.iter().rfind(|b| b.ts == ts) else {
                return false;
            };
            match (row.avg_low, row.avg_high) {
                (Some(lo), Some(hi)) => unit_profit(round(lo), round(hi), exempt) > 0,
                _ => false,
            }
        })
        .count() as i64
}

pub fn hourly_volume(recent: &[Bucket], k: i64) -> f64 {
    sum(recent.iter().map(|b| b.low_vol + b.high_vol)) / (k as f64 / BUCKETS_PER_HOUR as f64)
}

pub fn side_hourly_volumes(recent: &[Bucket], k: i64) -> Map<String, Value> {
    let hours = k as f64 / BUCKETS_PER_HOUR as f64;
    let (buys, sells) = if k == 0 {
        (0.0, 0.0)
    } else {
        (
            sum(recent.iter().map(|b| b.low_vol)) / hours,
            sum(recent.iter().map(|b| b.high_vol)) / hours,
        )
    };
    Map::from_iter([
        ("hourly_buy_vol".into(), buys.into()),
        ("hourly_sell_vol".into(), sells.into()),
    ])
}

/// Only confirmed hours on or after the first observed trade count. With no
/// feed metadata the observed span is the only available evidence of coverage.
fn median_with_quiet(
    baseline: &[Bucket],
    available: Option<&BTreeSet<i64>>,
    volume: impl Fn(&Bucket) -> f64,
) -> f64 {
    let Some(first) = baseline.first() else {
        return 0.0;
    };
    let mut values = Vec::with_capacity(baseline.len());
    let hours = if let Some(known) = available {
        values.extend(
            baseline
                .iter()
                .filter(|b| b.ts >= first.ts && known.contains(&b.ts))
                .map(volume),
        );
        known.range(first.ts..).count()
    } else {
        values.extend(baseline.iter().map(volume));
        ((baseline.last().unwrap().ts - first.ts).div_euclid(HOUR) + 1).max(0) as usize
    };
    // A strict majority of quiet hours makes the median zero. Avoid allocating
    // a large vector when dates are far apart.
    if hours > values.len() * 2 || values.is_empty() {
        return 0.0;
    }
    values.resize(hours.max(values.len()), 0.0);
    median(&values)
}

pub fn median_hourly_volume(baseline: &[Bucket], available: Option<&BTreeSet<i64>>) -> f64 {
    median_with_quiet(baseline, available, |b| b.low_vol + b.high_vol)
}

pub fn median_hourly_side_volumes(
    baseline: &[Bucket],
    available: Option<&BTreeSet<i64>>,
) -> (f64, f64) {
    (
        median_with_quiet(baseline, available, |b| b.low_vol),
        median_with_quiet(baseline, available, |b| b.high_vol),
    )
}

/// Aggregate the short window as one volume-weighted hourly spread.
pub fn vw_spread(recent: &[Bucket]) -> Option<f64> {
    let high = sum(recent
        .iter()
        .filter(|b| b.avg_high.is_some())
        .map(|b| b.high_vol));
    let low = sum(recent
        .iter()
        .filter(|b| b.avg_low.is_some())
        .map(|b| b.low_vol));
    if low == 0.0 || high == 0.0 {
        return None;
    }
    let ask = sum(recent.iter().filter_map(|b| Some(b.avg_high? * b.high_vol))) / high;
    let bid = sum(recent.iter().filter_map(|b| Some(b.avg_low? * b.low_vol))) / low;
    Some(ask - bid)
}

/// Returns on each side, considering adjacent hours on that side only.
pub fn log_returns(baseline: &[Bucket]) -> (Vec<f64>, Vec<f64>) {
    let mut low = Vec::with_capacity(baseline.len());
    let mut high = Vec::with_capacity(baseline.len());
    for pair in baseline.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        if b.ts - a.ts != HOUR {
            continue;
        }
        if let (Some(x), Some(y)) = (a.avg_low, b.avg_low) {
            low.push((y / x).ln());
        }
        if let (Some(x), Some(y)) = (a.avg_high, b.avg_high) {
            high.push((y / x).ln());
        }
    }
    (low, high)
}

pub(crate) fn hour_in(ts: i64, zone: &TimeZone) -> usize {
    let instant = Timestamp::from_second(ts).expect("market timestamp within civil date range");
    let offset = zone.to_offset(instant).seconds() as i64;
    (ts + offset).div_euclid(HOUR).rem_euclid(24) as usize
}

pub fn local_hour(ts: i64, tz: &str) -> i64 {
    let zone = TimeZoneDatabase::bundled()
        .get(tz)
        .expect("validated display timezone");
    hour_in(ts, &zone) as i64
}

pub fn tod_profile(
    baseline: &[Bucket],
    tz: &str,
    flat: bool,
    available: Option<&BTreeSet<i64>>,
) -> [f64; 24] {
    if flat || baseline.is_empty() {
        [1.0 / 24.0; 24]
    } else {
        profile_with_coverage(baseline, tz, available).0
    }
}

/// Rates use real exposure per local hour, counting repeated DST hours twice.
/// With no exposure we pool the observed rate across all hours. The boolean
/// reports whether every clock hour had at least one observation.
pub(crate) fn profile_with_coverage(
    baseline: &[Bucket],
    tz: &str,
    available: Option<&BTreeSet<i64>>,
) -> ([f64; 24], bool) {
    let zone = TimeZoneDatabase::bundled()
        .get(tz)
        .expect("validated display timezone");
    let inferred;
    let known = if let Some(available) = available {
        available
    } else {
        inferred = baseline.iter().map(|b| b.ts).collect();
        &inferred
    };
    let mut observed = [0_u32; 24];
    let mut volumes = [0.0; 24];
    for &ts in known {
        observed[hour_in(ts, &zone)] += 1;
    }
    for b in baseline {
        if available.is_none() || known.contains(&b.ts) {
            volumes[hour_in(b.ts, &zone)] += b.low_vol + b.high_vol;
        }
    }
    let complete = !observed.contains(&0);
    let total = sum(volumes);
    if total == 0.0 || known.is_empty() {
        return ([1.0 / 24.0; 24], complete);
    }
    let average = total / known.len() as f64;
    let rates: [f64; 24] = std::array::from_fn(|h| match observed[h] {
        0 => average,
        n => volumes[h] / n as f64,
    });
    let smoothing = average / 24.0;
    let denominator = sum(rates) + 24.0 * smoothing;
    (rates.map(|rate| (rate + smoothing) / denominator), complete)
}
