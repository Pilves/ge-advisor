//! Live and historical bucket ownership and timing. No network or wall-clock reads.

use std::collections::{BTreeMap, BTreeSet};

use ge_store::config::Config;
pub use ge_store::quality::{align_down, backfill_start, bucket_stale_after_s, expected_buckets};
use ge_store::quality::{first_delay_s, oldest_closing_within};

use crate::Period;

const BACKOFF_CAP_S: f64 = 300.0;

pub fn backoff_s(failures: u32) -> f64 {
    (15.0 * f64::from(1u32 << failures.saturating_sub(1).min(10))).min(BACKOFF_CAP_S)
}

pub fn is_settled(period: Period, ts: i64, now: f64, cfg: &Config) -> bool {
    now >= ts as f64 + period.seconds() as f64 + cfg.settle_s as f64
}

pub fn live_window_start(period: Period, now: f64, cfg: &Config) -> i64 {
    let last = cfg
        .repoll_offsets_s
        .iter()
        .copied()
        .fold(cfg.settle_s, i64::max);
    // Keep a final re-poll through one capped backoff, even across a restart.
    oldest_closing_within(period, now, last as f64 + BACKOFF_CAP_S)
}

pub fn first_fetch_at(period: Period, ts: i64, cfg: &Config) -> f64 {
    ts as f64 + period.seconds() as f64 + first_delay_s(period, cfg) as f64
}

pub fn next_fetch_at(
    period: Period,
    ts: i64,
    now: f64,
    has_data: bool,
    suspect: bool,
    cfg: &Config,
) -> Option<f64> {
    if !has_data {
        return (!is_settled(period, ts, now, cfg)).then_some(now + cfg.empty_retry_s as f64);
    }
    if !suspect {
        return None;
    }
    let close = ts as f64 + period.seconds() as f64;
    cfg.repoll_offsets_s
        .iter()
        .map(|&offset| close + offset as f64)
        .filter(|&t| t > now)
        .min_by(f64::total_cmp)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pending {
    pub at: f64,
    pub has_data: bool,
    pub failures: u32,
}

impl Pending {
    fn first(period: Period, ts: i64, cfg: &Config) -> Self {
        Self {
            at: first_fetch_at(period, ts, cfg),
            has_data: false,
            failures: 0,
        }
    }
}

pub fn initial_schedule(
    period: Period,
    now: f64,
    fetched: &BTreeMap<i64, i64>,
    suspects: &BTreeSet<i64>,
    cfg: &Config,
) -> BTreeMap<i64, Pending> {
    let mut pending = BTreeMap::new();
    let step = period.seconds();
    let start = live_window_start(period, now, cfg).max(align_down(cfg.model_epoch as f64, step));
    for ts in (start..=align_down(now, step)).step_by(step as usize) {
        if ts < cfg.model_epoch {
            continue;
        }
        let entry = match fetched.get(&ts) {
            None => Pending::first(period, ts, cfg),
            Some(&n) if n > 0 && suspects.contains(&ts) => {
                let Some(at) = next_fetch_at(period, ts, now, true, true, cfg) else {
                    continue;
                };
                Pending {
                    at,
                    has_data: true,
                    failures: 0,
                }
            }
            _ => continue,
        };
        pending.insert(ts, entry);
    }
    pending
}

/// Every missing hourly bucket, newest first, then the five-minute gaps.
/// The live window is excluded, even when a live request is in backoff.
pub fn backfill_work(
    now: f64,
    fetched: &BTreeMap<Period, BTreeSet<i64>>,
    cfg: &Config,
) -> Vec<(Period, i64)> {
    let mut work = Vec::new();
    for period in [Period::OneHour, Period::FiveMin] {
        let start = backfill_start(period, now, cfg);
        let mut ts = live_window_start(period, now, cfg);
        while ts > start {
            ts -= period.seconds();
            if !fetched
                .get(&period)
                .is_some_and(|saved| saved.contains(&ts))
            {
                work.push((period, ts));
            }
        }
    }
    work
}

#[derive(Debug)]
pub(crate) enum Action {
    Sleep(f64),
    Retire(i64, Pending),
    Fetch(i64, Pending),
}

pub(crate) struct Live {
    pub period: Period,
    horizon: i64,
    pending: BTreeMap<i64, Pending>,
}

impl Live {
    pub fn new(
        period: Period,
        now: f64,
        fetched: &BTreeMap<i64, i64>,
        suspects: &BTreeSet<i64>,
        cfg: &Config,
    ) -> Self {
        Self {
            period,
            horizon: align_down(now, period.seconds()),
            pending: initial_schedule(period, now, fetched, suspects, cfg),
        }
    }

    /// Remove a due bucket. Only its own failure or a scheduled retry puts it back.
    pub fn next(&mut self, now: f64, cfg: &Config) -> Action {
        let step = self.period.seconds();
        let open = align_down(now, step);
        let window = live_window_start(self.period, now, cfg);
        // After a forward clock jump, missing historical buckets already
        // belong to backfill. Do not enqueue and immediately discard them.
        self.horizon = self.horizon.max(window.saturating_sub(step));
        while self.horizon < open {
            self.horizon += step;
            if self.horizon >= cfg.model_epoch {
                self.pending
                    .insert(self.horizon, Pending::first(self.period, self.horizon, cfg));
            }
        }
        let Some((&ts, &entry)) = self.pending.iter().min_by(|a, b| a.1.at.total_cmp(&b.1.at))
        else {
            // The open bucket is normally present. This also handles a future epoch.
            return Action::Sleep((self.horizon + step) as f64 - now);
        };
        if entry.at > now {
            return Action::Sleep(entry.at - now);
        }
        self.pending.remove(&ts);
        if ts < window {
            Action::Retire(ts, entry)
        } else {
            Action::Fetch(ts, entry)
        }
    }

    pub fn retry(&mut self, ts: i64, entry: Pending) {
        self.pending.insert(ts, entry);
    }
}
