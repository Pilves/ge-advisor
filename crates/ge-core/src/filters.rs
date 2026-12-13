//! Human-readable spread gates and risk flags.

use crate::features::BUCKET_5M;
use crate::model::{Bucket, Latest, Params};
use crate::pynum::{fsum, grouped, sum};

pub const FLAG_LIMIT_UNKNOWN: &str = "buy limit unknown";
pub const FLAG_UPDATE_WINDOW: &str = "weekly update window";
pub const FLAG_MARKET_MOVED: &str = "market moved";
pub const FLAG_SELLERS: &str = "sellers dominated the last hour";
pub const FLAG_EDGE_UNDER_MOVE: &str = "margin under one 15-minute price move";
pub const SELLERS_OFI: f64 = -0.17;
pub const EDGE_MOVES: f64 = 1.0;
pub const NO_QUOTES: &str = "one side did not trade in the recent window";
pub const NO_BASELINE_MIDS: &str = "no two-sided baseline hours";
pub const MIN_RETURNS: i64 = 24;
pub const MIN_BASELINE_COVERAGE: f64 = 0.8;
pub const MAX_BASELINE_AGE_H: f64 = 3.0;
pub const TRADEABLE_BOND: i64 = 13_190;
pub const UNTRADEABLE_BOND: i64 = 13_192;

/// Python's default :g format for thresholds, including the switch to
/// scientific notation outside the six significant digit fixed-point range.
pub(crate) fn general(x: f64) -> String {
    let repr = format!("{x:.5e}");
    let Some((mantissa, exponent)) = repr.split_once('e') else {
        return repr.to_lowercase();
    };
    let exp = exponent.parse::<i32>().unwrap();
    if !(-4..6).contains(&exp) {
        let significand = mantissa.trim_end_matches('0').trim_end_matches('.');
        return format!("{significand}e{exp:+03}");
    }
    let places = (5 - exp) as usize;
    let fixed = format!("{x:.places$}");
    if places == 0 {
        fixed
    } else {
        fixed.trim_end_matches('0').trim_end_matches('.').into()
    }
}

pub fn resale_supported(item_id: i64) -> Option<String> {
    (item_id == TRADEABLE_BOND).then(|| "bond resale conversion cost is not modeled".into())
}

pub fn baseline_coverage(observed: i64, expected: i64, newest_age_h: f64) -> Option<String> {
    if newest_age_h > MAX_BASELINE_AGE_H {
        return Some(format!(
            "hourly baseline is stale ({newest_age_h:.1} hours old)"
        ));
    }
    (expected == 0 || observed as f64 / (expected as f64) < MIN_BASELINE_COVERAGE).then(|| {
        format!("hourly baseline has gaps ({observed}/{expected} hours; need 80% coverage)")
    })
}

pub fn persistence(n_ok: i64, k: i64, params: &Params) -> Option<String> {
    // Comparing shares preserves thresholds like 7/100, where 0.07 * 100
    // rounds a little above seven.
    (n_ok == 0 || n_ok as f64 / (k as f64) < params.two_sided_share)
        .then(|| format!("spread not persistent ({n_ok}/{k} buckets)"))
}

pub fn persistence_gate(n_ok: i64, k: i64, params: &Params) -> Option<String> {
    if n_ok > 0 {
        None
    } else {
        persistence(n_ok, k, params)
    }
}

pub fn recent_coverage(timestamps: &[i64]) -> Option<String> {
    let &newest = timestamps.iter().max()?;
    let count = timestamps.iter().filter(|&&ts| ts > newest - 3600).count();
    (count < 6 || newest - timestamps.iter().min()? > 7200).then(|| {
        "too few recent market updates (need 6 within an hour; window at most 2 hours)".into()
    })
}

pub fn unit_profit_floor(profit: i64, min_profit: i64) -> Option<String> {
    let floor = min_profit.max(1);
    (profit < floor).then(|| {
        format!(
            "unit profit below minimum ({} < {} gp)",
            grouped(profit),
            grouped(floor)
        )
    })
}

pub fn quotes(bid: i64, ask: i64, profit: i64, min_profit: i64) -> Option<String> {
    if ask <= bid {
        return Some(format!(
            "no room inside the spread (ask {} <= bid {})",
            grouped(ask),
            grouped(bid)
        ));
    }
    unit_profit_floor(profit, min_profit)
}

pub fn history(days: f64, params: &Params) -> Option<String> {
    (days < params.min_history_days).then(|| {
        format!(
            "short history ({days:.2} of {} days)",
            general(params.min_history_days)
        )
    })
}

pub fn price_anomaly(z: f64, params: &Params) -> Option<String> {
    (z > params.z_max).then(|| format!("price anomaly (z = {z:.1} > {})", general(params.z_max)))
}

pub fn volume_spike(ratio: Option<f64>, params: &Params) -> Option<String> {
    let Some(ratio) = ratio else {
        return Some("no baseline volume".into());
    };
    (ratio > params.vol_spike_max).then(|| {
        format!(
            "volume spike ({ratio:.1}x baseline > {}x)",
            general(params.vol_spike_max)
        )
    })
}

pub fn spread_spike(ratio: f64, params: &Params) -> Option<String> {
    (ratio > params.spread_spike_max).then(|| {
        format!(
            "spread spike ({ratio:.1}x baseline > {}x)",
            general(params.spread_spike_max)
        )
    })
}

pub fn returns_count(n_low: i64, n_high: i64) -> Option<String> {
    (n_low.min(n_high) < MIN_RETURNS).then(|| {
        format!("too few baseline returns (low {n_low}, high {n_high}; need {MIN_RETURNS})")
    })
}

pub fn sellers_dominated(recent: &[Bucket]) -> Option<String> {
    let buys = sum(recent.iter().map(|b| b.high_vol));
    let sells = sum(recent.iter().map(|b| b.low_vol));
    let total = buys + sells;
    if total == 0.0 || (buys - sells) / total > SELLERS_OFI {
        return None;
    }
    Some(format!(
        "{FLAG_SELLERS} ({:.0}% of units traded were instant-sells)",
        sells / total * 100.0
    ))
}

/// Fit one drift per five-minute step. Observations contribute one residual
/// each, weighted by elapsed steps. Gaps over 15 minutes provide no evidence
/// about moves at this horizon.
pub fn five_minute_variance(recent: &[Bucket]) -> Option<f64> {
    let mut prices: Vec<_> = recent
        .iter()
        .filter_map(|b| Some((b.ts, b.avg_low.filter(|p| *p > 0.0)?)))
        .collect();
    prices.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let intervals: Vec<_> = prices
        .windows(2)
        .filter_map(|pair| {
            let delta = pair[1].0 - pair[0].0;
            let periods = delta.div_euclid(BUCKET_5M);
            if (1..=3).contains(&periods) && delta.rem_euclid(BUCKET_5M) == 0 {
                Some((periods as f64, (pair[1].1 / pair[0].1).ln()))
            } else {
                None
            }
        })
        .collect();
    if intervals.len() < 2 {
        return None;
    }
    let drift = fsum(intervals.iter().map(|&(_, v)| v)) / sum(intervals.iter().map(|&(k, _)| k));
    let residuals = fsum(intervals.iter().map(|&(k, v)| {
        // Keep libm pow as used by Python's **, even in optimized builds.
        (v - k * drift).powf(std::hint::black_box(2.0)) / k
    }));
    Some(residuals / (intervals.len() - 1) as f64)
}

pub fn edge_under_move(recent: &[Bucket], bid: i64, unit_profit: i64) -> Option<String> {
    if unit_profit <= 0 {
        return None;
    }
    let movement = (3.0 * five_minute_variance(recent)?).sqrt();
    let edge = unit_profit as f64 / bid as f64;
    (edge < EDGE_MOVES * movement).then(|| {
        format!(
            "{FLAG_EDGE_UNDER_MOVE} ({:.1}% margin, {:.1}% estimated move)",
            edge * 100.0,
            movement * 100.0,
        )
    })
}

pub fn market_moved(latest: Option<Latest>, bid: i64, ask: i64, since: i64) -> bool {
    let Some((high, high_time, low, low_time)) = latest else {
        return false;
    };
    low.zip(low_time)
        .is_some_and(|(p, t)| p > ask && t >= since)
        || high
            .zip(high_time)
            .is_some_and(|(p, t)| p < bid && t >= since)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn threshold_text_and_exact_share() {
        assert_eq!(general(0.00001), "1e-05");
        assert_eq!(general(1_234_567.8), "1.23457e+06");
        assert_eq!(general(10.0), "10");
        assert_eq!(general(3.23456789), "3.23457");
        let p = Params {
            two_sided_share: 0.07,
            ..Params::default()
        };
        assert_eq!(persistence(7, 100, &p), None);
        assert!(persistence_gate(0, 0, &p).is_some());
        assert_eq!(
            unit_profit_floor(-1_500, 3).as_deref(),
            Some("unit profit below minimum (-1,500 < 3 gp)")
        );
    }
}
