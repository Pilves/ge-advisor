//! Overnight dip and held-stock signals from closed hourly buckets. Unknown
//! hours never stand for trades or for evidence that a dip recovered.

use crate::features::HOUR;
use crate::model::Bucket;
use crate::pynum::{median, round};
use crate::tax::{break_even_ask, off_round_ask};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const DAY: i64 = 24 * HOUR;
pub const DIP_DEPTH: f64 = 0.03;
pub const RECORD_DAYS: i64 = 14;
pub const RECORD_MIN: i64 = 3;
pub const RECORD_RATE: f64 = 0.8;
pub const HOLD_DEPTH: f64 = 0.03;
pub const MIN_PRIOR: usize = 6;
pub const PROFIT_SHARE: f64 = 0.001;
pub const SELL_CAPTURE: f64 = 0.2;
pub const SELL_SHARE: f64 = 0.8;
pub const HELD_MIN_PRIOR: usize = 12;
pub const WEEK_FROM_H: i64 = 168;
pub const WEEK_TO_H: i64 = 24;
pub const WEEK_MIN_PRINTS: usize = 48;
/// -log(0.65) for the lagged-week comparison.
pub const FAR_UNDER_WEEK: f64 = 0.4307829160924542;

type History = BTreeMap<i64, Bucket>;
type Known = BTreeSet<i64>;

#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Dip {
    pub bid: i64,
    pub ask: i64,
    pub depth: f64,
    pub dips: i64,
    pub recovered: i64,
    #[serde(default)]
    pub at_ask_units: i64,
    pub depth_wk: Option<f64>,
    pub day_low: Option<i64>,
    pub day_high: Option<i64>,
}

impl Dip {
    pub fn far_under_week(&self) -> bool {
        self.depth_wk
            .is_some_and(|depth| depth >= FAR_UNDER_WEEK - 1e-12)
    }
    pub fn under_week(&self) -> Option<f64> {
        self.depth_wk.map(|depth| 1.0 - (-depth).exp())
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct HeldCall {
    pub verdict: String,
    pub ask: i64,
    pub going: i64,
    pub usual: i64,
    pub depth: f64,
}

fn hours<'a>(
    by_ts: &'a History,
    known: &'a Known,
    start: i64,
    stop: i64,
) -> impl Iterator<Item = &'a Bucket> {
    by_ts
        .range(start..stop)
        .filter_map(move |(&ts, b)| ((ts - start) % HOUR == 0 && known.contains(&ts)).then_some(b))
}

/// The cheap single-day test, before loading a full recovery record.
pub fn dip_at(by_ts: &History, known: &Known, h: i64) -> Option<(f64, i64)> {
    let low = by_ts.get(&h).filter(|_| known.contains(&h))?.avg_low?;
    let lows: Vec<_> = hours(by_ts, known, h - DAY, h)
        .filter_map(|b| b.avg_low)
        .collect();
    if lows.len() < MIN_PRIOR || low > (1.0 - DIP_DEPTH) * median(&lows) {
        return None;
    }
    let highs: Vec<_> = hours(by_ts, known, h - DAY, h)
        .filter_map(|b| b.avg_high)
        .collect();
    (highs.len() >= MIN_PRIOR).then(|| (low, round(median(&highs)) - 1))
}

pub fn dip(by_ts: &History, known: &Known, t0: i64) -> Option<Dip> {
    let h = t0 - HOUR;
    let (low, ask) = dip_at(by_ts, known, h)?;
    let (mut dips, mut recovered) = (0, 0);
    // h - DAY is eligible. Its entire next day ends at the decision.
    let mut g = h - RECORD_DAYS * DAY;
    while g <= h - DAY {
        if let Some((_, target)) = dip_at(by_ts, known, g) {
            dips += 1;
            if hours(by_ts, known, g + HOUR, g + DAY + HOUR)
                .any(|b| b.avg_high.is_some_and(|p| p >= target as f64))
            {
                recovered += 1;
            }
            g += DAY;
        } else {
            g += HOUR;
        }
    }
    if dips < RECORD_MIN || (recovered as f64) < RECORD_RATE * dips as f64 {
        return None;
    }
    let lows: Vec<_> = hours(by_ts, known, h - DAY, h)
        .filter_map(|b| b.avg_low)
        .collect();
    let week: Vec<_> = hours(by_ts, known, h - WEEK_FROM_H * HOUR, h - WEEK_TO_H * HOUR)
        .filter_map(|b| b.avg_low)
        .collect();
    let depth_wk = (week.len() >= WEEK_MIN_PRINTS).then(|| median(&week).ln() - low.ln());
    let day: Vec<_> = hours(by_ts, known, t0 - DAY, t0).collect();
    let at_ask_units = day
        .iter()
        .filter(|b| b.avg_high.unwrap_or(0.0) >= ask as f64)
        .try_fold(0i64, |acc, b| acc.checked_add(b.high_vol as i64))?;
    let day_low = day
        .iter()
        .filter_map(|b| b.avg_low)
        .reduce(f64::min)
        .map(|p| p.floor() as i64);
    let day_high = day
        .iter()
        .filter_map(|b| b.avg_high)
        .reduce(f64::max)
        .map(round);
    Some(Dip {
        bid: low.floor() as i64,
        ask,
        depth: low / median(&lows) - 1.0,
        dips,
        recovered,
        at_ask_units,
        depth_wk,
        day_low,
        day_high,
    })
}

pub fn worth_showing(qty: i64, unit_profit: i64, at_ask_units: i64, bankroll: i64) -> bool {
    i128::from(qty) * i128::from(unit_profit)
        >= (PROFIT_SHARE * bankroll.max(0) as f64).ceil() as i128
        && SELL_CAPTURE * at_ask_units as f64 >= SELL_SHARE * qty as f64
}

pub fn held_call(
    by_ts: &History,
    known: &Known,
    t0: i64,
    cost: Option<i64>,
    exempt: bool,
) -> Option<HeldCall> {
    let h = t0 - HOUR;
    let high = by_ts.get(&h).filter(|_| known.contains(&h))?.avg_high?;
    let highs: Vec<_> = hours(by_ts, known, h - DAY, h)
        .filter_map(|b| b.avg_high)
        .collect();
    if highs.len() < HELD_MIN_PRIOR {
        return None;
    }
    let usual = median(&highs);
    let going = round(high) - 1;
    let target = round(usual) - 1;
    if going < 1 {
        return None;
    }
    let depth = high / usual - 1.0;
    let (mut verdict, mut ask) = if depth <= -HOLD_DEPTH && target > going {
        ("hold", target)
    } else {
        ("sell", going)
    };
    if let Some(floor) = cost
        .map(|v| break_even_ask(v, exempt))
        .filter(|&floor| ask < floor)
    {
        verdict = "break_even";
        ask = floor;
    }
    Some(HeldCall {
        verdict: verdict.to_owned(),
        ask: off_round_ask(ask, exempt),
        going,
        usual: target,
        depth,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const T0: i64 = 15 * DAY;
    const H: i64 = T0 - HOUR;
    fn history(days: &[i64]) -> (History, Known) {
        let known: Known = (0..T0).step_by(HOUR as usize).collect();
        let data = known
            .iter()
            .map(|&ts| {
                let low = if ts == H {
                    960.0
                } else if days.iter().any(|d| H - d * DAY == ts) {
                    950.0
                } else {
                    1000.0
                };
                (
                    ts,
                    Bucket {
                        ts,
                        avg_high: Some(1040.),
                        avg_low: Some(low),
                        high_vol: 5000.,
                        low_vol: 5000.,
                    },
                )
            })
            .collect();
        (data, known)
    }

    #[test]
    fn only_a_whole_day_can_settle_the_last_dip() {
        let (mut data, known) = history(&[1, 3, 6]);
        let d = dip(&data, &known, T0).unwrap();
        assert_eq!(
            (d.bid, d.ask, d.dips, d.recovered, d.at_ask_units),
            (960, 1039, 3, 3, 120000)
        );
        assert_eq!(d.depth_wk, Some(1000f64.ln() - 960f64.ln()));
        assert_eq!((d.day_low, d.day_high), (Some(960), Some(1040)));
        data.get_mut(&(H - DAY)).unwrap().avg_low = Some(1000.);
        data.get_mut(&(H - 23 * HOUR)).unwrap().avg_low = Some(950.);
        assert!(dip(&data, &known, T0).is_none());
    }

    #[test]
    fn week_and_day_windows_are_disjoint_and_known_hours_only() {
        let (mut data, mut known) = history(&[9, 10, 11]);
        for i in 0..144 {
            let row = data.get_mut(&(H - (168 - i) * HOUR)).unwrap();
            row.avg_low = (i < 48).then_some(1477.);
            row.avg_high = Some(1537.);
        }
        let d = dip(&data, &known, T0).unwrap();
        assert!(d.far_under_week());
        assert_eq!(d.under_week(), Some(1.0 - (-d.depth_wk.unwrap()).exp()));
        known.remove(&(H - 168 * HOUR));
        assert!(dip(&data, &known, T0).unwrap().depth_wk.is_none());
        known.remove(&H);
        assert!(dip(&data, &known, T0).is_none());
        assert!(held_call(&data, &known, T0, None, false).is_none());
    }

    #[test]
    fn liquidation_floor_and_order_scale_both_bind() {
        let (mut data, known) = history(&[]);
        data.get_mut(&H).unwrap().avg_high = Some(970.);
        let hold = held_call(&data, &known, T0, None, false).unwrap();
        assert_eq!((&*hold.verdict, hold.ask, hold.going), ("hold", 1039, 969));
        let floor = held_call(&data, &known, T0, Some(1040), false).unwrap();
        assert_eq!(
            (&*floor.verdict, floor.ask),
            ("break_even", break_even_ask(1040, false))
        );
        assert!(worth_showing(1000, 40, 4000, 40_000_000));
        assert!(!worth_showing(1000, 39, 4000, 40_000_000));
        assert!(!worth_showing(1000, 40, 3999, 40_000_000));
    }
}
