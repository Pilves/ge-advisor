//! Display-only position within the last 24 closed hourly instant-buy averages.

use crate::features::HOUR;
use crate::model::Bucket;
use crate::positions::{MIN_OBSERVATIONS, recent_prices};
use crate::pynum::{median, round};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const DAY_HOURS: i64 = 24;
pub const NEAR_HIGH: f64 = 0.1;
pub const MIN_HOURS: i64 = 6;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DayRange {
    pub low: i64,
    pub high: i64,
    pub now: i64,
}

impl DayRange {
    pub fn near_high(&self) -> bool {
        self.high > self.low
            && self.now as f64 >= self.high as f64 - NEAR_HIGH * (self.high - self.low) as f64
    }
}

pub fn day_range(
    hourly: &BTreeMap<i64, Bucket>,
    known: &BTreeSet<i64>,
    recent: &[Bucket],
    now: i64,
) -> Option<DayRange> {
    let last = (now.div_euclid(HOUR) - 1) * HOUR;
    let highs: Vec<_> = (0..DAY_HOURS)
        .map(|k| last - k * HOUR)
        .filter(|t| known.contains(t))
        .filter_map(|t| hourly.get(&t)?.avg_high)
        .collect();
    let prices = recent_prices(recent, "sell", now, 0);
    if highs.len() < MIN_HOURS as usize || prices.len() < MIN_OBSERVATIONS as usize {
        return None;
    }
    Some(DayRange {
        low: round(highs.iter().copied().reduce(f64::min)?),
        high: round(highs.iter().copied().reduce(f64::max)?),
        now: round(median(&prices)),
    })
}
