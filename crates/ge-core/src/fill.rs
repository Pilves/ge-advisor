//! Crossing volume for rank and touch volume for the displayed fill estimates.

use crate::features::{BUCKETS_PER_HOUR, HOUR, hour_in};
use crate::model::Bucket;
use crate::pynum::fsum;
use jiff::tz::TimeZoneDatabase;

pub const TOUCH_EDGES_BP: [f64; 3] = [-100.0, -50.0, -10.0];
pub const TOUCH_CAPTURE: [f64; 4] = [0.01, 0.05, 0.35, 0.5];

pub fn touch_capture(pos_bp: f64) -> f64 {
    TOUCH_CAPTURE[TOUCH_EDGES_BP.partition_point(|edge| *edge <= pos_bp)]
}

pub fn touch_volume(recent: &[Bucket], bid: i64, ask: i64) -> (f64, f64) {
    let (bid, ask) = (bid as f64, ask as f64);
    let buy = fsum(
        recent
            .iter()
            .filter_map(|b| Some(touch_capture((bid - b.avg_low?) / bid * 1e4) * b.low_vol)),
    );
    let sell = fsum(
        recent
            .iter()
            .filter_map(|b| Some(touch_capture((b.avg_high? - ask) / ask * 1e4) * b.high_vol)),
    );
    (buy, sell)
}

pub fn crossing_volume(recent: &[Bucket], bid: i64, ask: i64) -> (f64, f64) {
    let buy = crate::pynum::sum(
        recent
            .iter()
            .filter(|b| b.avg_low.is_some_and(|p| p <= bid as f64))
            .map(|b| b.low_vol),
    );
    let sell = crate::pynum::sum(
        recent
            .iter()
            .filter(|b| b.avg_high.is_some_and(|p| p >= ask as f64))
            .map(|b| b.high_vol),
    );
    (buy, sell)
}

pub fn window_weight(ts_list: &[i64], w: &[f64], tz: &str) -> f64 {
    let zone = TimeZoneDatabase::bundled()
        .get(tz)
        .expect("validated display timezone");
    fsum(ts_list.iter().map(|&ts| w[hour_in(ts, &zone)])) / BUCKETS_PER_HOUR as f64
}

/// Split into UTC minutes. This covers fractional offsets and changes inside a
/// clock hour, including the Chatham Islands' fall-back at 03:45 local time.
pub fn future_hours(now: i64, horizon_h: f64, tz: &str) -> Result<[f64; 24], &'static str> {
    if !horizon_h.is_finite() || horizon_h < 0.0 {
        return Err("horizon must be finite and nonnegative");
    }
    let zone = TimeZoneDatabase::bundled()
        .get(tz)
        .map_err(|_| "unknown display timezone")?;
    let mut cursor = now;
    let stop = now as f64 + horizon_h * HOUR as f64;
    let mut seconds = [0.0; 24];
    while (cursor as f64) < stop {
        let next = (cursor.div_euclid(60) + 1) * 60;
        let end = stop.min(next as f64);
        seconds[hour_in(cursor, &zone)] += end - cursor as f64;
        cursor = next;
    }
    Ok(seconds.map(|s| s / HOUR as f64))
}

pub fn future_weight(now: i64, horizon_h: f64, w: &[f64], tz: &str) -> Result<f64, &'static str> {
    let hours = future_hours(now, horizon_h, tz)?;
    if w.len() != hours.len() {
        return Err("expected 24 hourly weights");
    }
    Ok(fsum(hours.iter().zip(w).map(|(h, w)| h * w)))
}

pub fn tod_ratio(
    recent_ts: &[i64],
    now: i64,
    horizon_h: f64,
    w: &[f64],
    tz: &str,
) -> Result<f64, &'static str> {
    let future = future_weight(now, horizon_h, w, tz)?;
    let recent = window_weight(recent_ts, w, tz);
    if recent == 0.0 {
        return Err("recent window has zero weight");
    }
    Ok(future / recent)
}

/// Move each side's forecast toward its baseline pace on a log1p scale.
pub fn flow_blend(trail: f64, base: f64, weight: f64) -> f64 {
    if trail <= 0.0 {
        return 1.0;
    }
    ((weight * trail.ln_1p() + (1.0 - weight) * base.ln_1p()).exp() - 1.0) / trail
}

#[cfg(test)]
mod tests {
    use super::*;
    use jiff::Timestamp;

    #[test]
    fn edges_belong_to_the_favorable_band() {
        for (x, y) in [
            (-100.0001, 0.01),
            (-100.0, 0.05),
            (-50.0, 0.35),
            (-10.0, 0.5),
        ] {
            assert_eq!(touch_capture(x), y);
        }
    }

    #[test]
    fn repeated_hours_and_partial_minutes() {
        let ts = "2026-04-04T13:30:00Z"
            .parse::<Timestamp>()
            .unwrap()
            .as_second();
        let hours = future_hours(ts, 1.0, "Pacific/Chatham").unwrap();
        assert_eq!((hours[2], hours[3]), (0.25, 0.75));
        let hours = future_hours(3599, 0.25, "UTC").unwrap();
        assert_eq!(hours[0], 1.0 / 3600.0);
        assert_eq!(hours[1], 899.0 / 3600.0);
        assert!(future_hours(0, f64::INFINITY, "UTC").is_err());
    }
}
