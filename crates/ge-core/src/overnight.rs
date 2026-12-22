//! Entire historical clock hours and the local-time session after an unattended buy.

use crate::features::HOUR;
use jiff::{Timestamp, ToSpan, tz::TimeZoneDatabase};
use serde::{Deserialize, Serialize};

pub fn window_hours(start: i64, horizon_h: f64) -> Vec<i64> {
    let first = (start as f64 / HOUR as f64).ceil() as i64;
    let stop = (start as f64 / HOUR as f64 + horizon_h).floor() as i64;
    (first..stop).map(|k| k * HOUR).collect()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExecutionSchedule {
    pub decision_at: i64,
    pub buy_end_at: i64,
    pub sell_start_at: i64,
    pub sell_end_at: i64,
    pub schedule_tz: String,
}

impl ExecutionSchedule {
    pub fn hold_h(&self) -> f64 {
        (self.sell_end_at - self.decision_at) as f64 / HOUR as f64
    }
}

pub fn execution_schedule(
    now: i64,
    horizon_h: f64,
    start_h: i64,
    end_h: i64,
    tz: &str,
) -> Result<ExecutionSchedule, &'static str> {
    if !horizon_h.is_finite() || horizon_h <= 0.0 {
        return Err("the unattended horizon must be positive and finite");
    }
    if !(0..=23).contains(&start_h) || !(1..=24).contains(&end_h) {
        return Err("invalid play-hour boundaries");
    }
    const OUT_OF_RANGE: &str = "no future play interval is available";
    let zone = TimeZoneDatabase::bundled()
        .get(tz)
        .map_err(|_| "unknown schedule timezone")?;
    // datetime.timedelta resolves to the nearest microsecond. A remaining whole
    // second expressed as a fraction of an hour can be just over that second.
    let micros = (horizon_h * 3_600_000_000.0).round_ties_even();
    let seconds = (micros / 1_000_000.0).ceil() as i64;
    let back = now.checked_add(seconds.max(1)).ok_or(OUT_OF_RANGE)?;
    let day = Timestamp::from_second(back)
        .map_err(|_| OUT_OF_RANGE)?
        .to_zoned(zone.clone())
        .date();

    for offset in -1..=3 {
        let start_day = day.checked_add(offset.days()).map_err(|_| OUT_OF_RANGE)?;
        let end_day = if end_h % 24 <= start_h {
            start_day.tomorrow().map_err(|_| OUT_OF_RANGE)?
        } else {
            start_day
        };
        // Compatible disambiguation uses the first occurrence of a repeated
        // hour and normalizes a missing hour forward, like zoneinfo fold=0.
        let start = zone
            .to_timestamp(start_day.at(start_h as i8, 0, 0, 0))
            .map_err(|_| OUT_OF_RANGE)?
            .as_second();
        let end = zone
            .to_timestamp(end_day.at((end_h % 24) as i8, 0, 0, 0))
            .map_err(|_| OUT_OF_RANGE)?
            .as_second();
        // What is left of an interval already running must still hold a whole clock
        // hour: the night rule backtests those, and with none every item fails.
        let part_holds_an_hour =
            back <= start || !window_hours(back, (end - back) as f64 / HOUR as f64).is_empty();
        if end > back && end > start && part_holds_an_hour {
            return Ok(ExecutionSchedule {
                decision_at: now,
                buy_end_at: back,
                sell_start_at: back.max(start),
                sell_end_at: end,
                schedule_tz: tz.to_owned(),
            });
        }
    }
    Err(OUT_OF_RANGE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utc(s: &str) -> i64 {
        s.parse::<Timestamp>().unwrap().as_second()
    }

    #[test]
    fn repeated_and_skipped_sessions_use_elapsed_time() {
        let tz = "Europe/Tallinn";
        let fall = execution_schedule(utc("2026-10-24T16:00:00Z"), 8.0, 3, 4, tz).unwrap();
        assert_eq!(fall.sell_start_at, utc("2026-10-25T00:00:00Z"));
        assert_eq!(fall.sell_end_at, utc("2026-10-25T02:00:00Z"));
        assert_eq!(fall.hold_h(), 10.0);
        let spring = execution_schedule(utc("2026-03-28T15:00:00Z"), 8.0, 3, 4, tz).unwrap();
        assert_eq!(spring.sell_start_at, utc("2026-03-30T00:00:00Z"));
        assert_eq!(spring.hold_h(), 34.0);
    }

    #[test]
    fn fractional_horizon_keeps_deadline_and_only_whole_buckets() {
        let schedule = execution_schedule(0, 16_373.0 / 3600.0, 18, 24, "UTC").unwrap();
        assert_eq!(schedule.buy_end_at, 16_373);
        assert!(window_hours(HOUR - 1, 1.0).is_empty());
        assert_eq!(window_hours(HOUR - 1, 1.25), [HOUR]);
        assert!(execution_schedule(0, 1.0, 24, 1, "UTC").is_err());
    }

    /// The night rule backtests whole clock hours of the sell window.
    #[test]
    fn the_sell_window_always_holds_a_whole_hour() {
        let tz = "Europe/Tallinn";
        // Eight hours on from 14:00:00 is 22:00, the last start that leaves one.
        for (now, days_later) in [
            ("2026-11-17T12:00:00Z", 0),
            ("2026-11-17T12:00:01Z", 1),
            ("2026-11-17T12:59:59Z", 1),
            ("2026-11-17T13:00:00Z", 1),
        ] {
            let s = execution_schedule(utc(now), 8.0, 18, 23, tz).unwrap();
            let hours = (s.sell_end_at - s.sell_start_at) as f64 / HOUR as f64;
            assert!(!window_hours(s.sell_start_at, hours).is_empty(), "{now}");
            assert_eq!(
                (s.sell_end_at - utc("2026-11-17T21:00:00Z")) / 86400,
                days_later,
                "{now}"
            );
        }
    }
}
