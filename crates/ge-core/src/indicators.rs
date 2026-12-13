//! Relative value of convertible pairs. The newest observation must be
//! two-sided on both legs, even when a carried mid fills a gap in the chart.

use crate::features::HOUR;
use crate::model::Bucket;
use crate::pynum::fsum;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const WINDOW_H: i64 = 168;
pub const MIN_HOURS: usize = 84;
pub const FFILL_H: i64 = 6;
pub const THRESHOLD: f64 = 2.0;
pub const MAX_AGE_H: i64 = 3;
pub const HALF_LIFE_H: i64 = 5;
pub const TAG_PREFIXES: [&str; 2] = ["cheap vs ", "dear vs "];

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Pair {
    pub a: i64,
    pub b: i64,
    #[serde(default = "one")]
    pub doses_a: i64,
    #[serde(default = "one")]
    pub doses_b: i64,
}

fn one() -> i64 {
    1
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Spread {
    pub pair: Pair,
    pub hours: Vec<i64>,
    pub values: Vec<Option<f64>>,
    pub mean: Option<f64>,
    pub sd: Option<f64>,
    pub z: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct RelativeValue {
    pub item_id: i64,
    pub partner: i64,
    pub z: f64,
    pub spread: Spread,
}

pub fn newest_hour(now: i64, known: Option<&BTreeSet<i64>>) -> Option<i64> {
    let last = match known {
        Some(known) => *known.range(..=now - HOUR).next_back()?,
        None => now.div_euclid(HOUR) * HOUR - HOUR,
    };
    (now - (last + HOUR) <= MAX_AGE_H * HOUR).then_some(last)
}

pub fn mids(buckets: &[Bucket], known: Option<&BTreeSet<i64>>) -> BTreeMap<i64, f64> {
    buckets
        .iter()
        .filter_map(|b| {
            let sum = b.avg_low? + b.avg_high?;
            (sum > 0.0 && known.is_none_or(|k| k.contains(&b.ts))).then(|| (b.ts, (sum / 2.0).ln()))
        })
        .collect()
}

pub fn carried(mids: &BTreeMap<i64, f64>, hours: &[i64]) -> Vec<Option<f64>> {
    let mut last = None;
    let mut age = 0;
    hours
        .iter()
        .map(|ts| {
            if let Some(&v) = mids.get(ts) {
                last = Some(v);
                age = 0;
            } else {
                age += 1;
            }
            last.filter(|_| age <= FFILL_H)
        })
        .collect()
}

pub fn spreads(
    baselines: &BTreeMap<i64, Vec<Bucket>>,
    pairs: &[Pair],
    now: i64,
    known: Option<&BTreeSet<i64>>,
) -> Vec<Spread> {
    let Some(last) = newest_hour(now, known) else {
        return Vec::new();
    };
    let grid: Vec<_> = (0..WINDOW_H + FFILL_H)
        .rev()
        .map(|k| last - k * HOUR)
        .collect();
    let items: BTreeSet<_> = pairs.iter().flat_map(|p| [p.a, p.b]).collect();
    let series: BTreeMap<_, _> = items
        .into_iter()
        .map(|id| {
            let actual = mids(baselines.get(&id).map_or(&[], Vec::as_slice), known);
            (id, (actual.contains_key(&last), carried(&actual, &grid)))
        })
        .collect();
    let mut out = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let shift = (pair.doses_b as f64).ln() - (pair.doses_a as f64).ln();
        let (has_a, a) = &series[&pair.a];
        let (has_b, b) = &series[&pair.b];
        let values: Vec<_> = a
            .iter()
            .zip(b)
            .skip(FFILL_H as usize)
            .map(|(&a, &b)| Some(a? - b? + shift))
            .collect();
        let valid: Vec<_> = values.iter().flatten().copied().collect();
        let (mut mean, mut sd, mut z) = (None, None, None);
        if valid.len() >= MIN_HOURS {
            let avg = fsum(valid.iter().copied()) / valid.len() as f64;
            mean = Some(avg);
            // Python's ** calls libm pow even with a literal exponent. Keep
            // that rounding in optimized builds as well as debug builds.
            let power = std::hint::black_box(2.0);
            let sum = fsum(valid.iter().map(|v| (v - avg).powf(power)));
            let deviation = (sum / (valid.len() - 1) as f64).sqrt();
            if deviation > 0.0 {
                sd = Some(deviation);
                if *has_a && *has_b {
                    z = values
                        .last()
                        .copied()
                        .flatten()
                        .map(|v| (v - avg) / deviation);
                }
            }
        }
        out.push(Spread {
            pair: *pair,
            hours: grid[FFILL_H as usize..].to_vec(),
            values,
            mean,
            sd,
            z,
        });
    }
    out
}

pub fn relative_z(
    baselines: &BTreeMap<i64, Vec<Bucket>>,
    pairs: &[Pair],
    now: i64,
    known: Option<&BTreeSet<i64>>,
) -> IndexMap<i64, RelativeValue> {
    most_extreme(&spreads(baselines, pairs, now, known))
}

pub fn most_extreme(window: &[Spread]) -> IndexMap<i64, RelativeValue> {
    let mut best = IndexMap::<i64, RelativeValue>::new();
    for spread in window {
        let Some(z) = spread.z else {
            continue;
        };
        let Pair { a, b, .. } = spread.pair;
        for (item_id, partner, z) in [(a, b, z), (b, a, -z)] {
            if best.get(&item_id).is_none_or(|prev| z.abs() > prev.z.abs()) {
                best.insert(
                    item_id,
                    RelativeValue {
                        item_id,
                        partner,
                        z,
                        spread: spread.clone(),
                    },
                );
            }
        }
    }
    best
}

pub fn tag(value: &RelativeValue, partner_name: &str, partner_variant: &str) -> Option<String> {
    let z = value.z.abs();
    if z < THRESHOLD {
        return None;
    }
    let pair = value.spread.pair;
    let what = if pair.doses_a == 1 && pair.doses_b == 1 {
        "price"
    } else {
        "price per dose"
    };
    let (side, direction) = if value.z < 0.0 {
        ("cheap", "under")
    } else {
        ("dear", "over")
    };
    Some(format!(
        "{side} vs {partner_variant}: its {what} is {z:.1} sd {direction} its usual ratio to {partner_name}; such gaps have usually halved within about {HALF_LIFE_H} h"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    const PAIR: Pair = Pair {
        a: 139,
        b: 2434,
        doses_a: 3,
        doses_b: 4,
    };
    const NOW: i64 = 1_795_000_000 / HOUR * HOUR + 600;
    const LAST: i64 = NOW / HOUR * HOUR - HOUR;
    fn history(n: i64) -> BTreeMap<i64, Vec<Bucket>> {
        let mut data = BTreeMap::<i64, Vec<Bucket>>::new();
        for k in (0..n).rev() {
            let price = if k == 0 {
                960.
            } else if k % 2 == 1 {
                990.
            } else {
                1010.
            };
            for (id, mid) in [(PAIR.a, 3. * price), (PAIR.b, 4000.)] {
                data.entry(id).or_default().push(Bucket {
                    ts: LAST - k * HOUR,
                    avg_high: Some(mid + 1.),
                    avg_low: Some(mid - 1.),
                    high_vol: 10.,
                    low_vol: 10.,
                });
            }
        }
        data
    }

    #[test]
    fn exact_spread_and_signed_tags_match_python() {
        let values = relative_z(&history(200), &[PAIR], NOW, None);
        let a = &values[&PAIR.a];
        assert_eq!(a.spread.mean, Some(-0.0003522187226274731));
        assert_eq!(a.spread.sd, Some(0.010481841878757042));
        assert_eq!(a.z, -3.8609412606810216);
        assert_eq!(values[&PAIR.b].z, -a.z);
        assert_eq!(
            tag(a, "Prayer potion(4)", "(4)").unwrap(),
            "cheap vs (4): its price per dose is 3.9 sd under its usual ratio to Prayer potion(4); such gaps have usually halved within about 5 h"
        );
        let mut tied = a.spread.clone();
        tied.pair.b = 9999;
        tied.z = Some(-a.z);
        assert_eq!(
            most_extreme(&[a.spread.clone(), tied])[&PAIR.a].partner,
            PAIR.b
        );
    }

    #[test]
    fn six_hour_carry_can_fill_history_but_never_supplies_the_newest_quote() {
        assert!(relative_z(&history(83), &[PAIR], NOW, None).is_empty());
        assert_eq!(relative_z(&history(84), &[PAIR], NOW, None).len(), 2);
        let mut data = history(200);
        let a = data.get_mut(&PAIR.a).unwrap();
        a.retain(|b| !(10..=16).contains(&((LAST - b.ts) / HOUR)));
        a.last_mut().unwrap().avg_high = None;
        let s = spreads(&data, &[PAIR], NOW, None).pop().unwrap();
        let holes: Vec<_> = s
            .hours
            .iter()
            .zip(&s.values)
            .filter_map(|(&h, v)| v.is_none().then_some(h))
            .collect();
        assert_eq!(holes, [LAST - 10 * HOUR]);
        assert!(s.values.last().unwrap().is_some());
        assert_eq!(s.z, None);
        let known = BTreeSet::from([LAST]);
        assert_eq!(newest_hour(LAST + 4 * HOUR, Some(&known)), Some(LAST));
        assert_eq!(newest_hour(LAST + 4 * HOUR + 1, Some(&known)), None);
    }
}
