//! Exact post-tax conversion margins, unusual-hour detection and whole-item
//! sizing. Keep quantities and comparisons rational through the final order.

pub use crate::features::HOUR;
use crate::model::Bucket;
use crate::pynum::round;
use crate::tax::net_proceeds;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

pub const WINDOW_H: i64 = 336;
pub const MIN_READINGS: usize = 120;
pub const QUANTILE_PERCENT: i64 = 95;
pub const MIN_MARGIN_PERCENT: i64 = 1;
pub const MAX_JUMP: i64 = 3;
pub const EXCESS_PERCENT: i64 = 3;
pub const POSITION_SLOTS: i64 = 8;
pub const PRICE_FRESH_H: i64 = 24;
pub const VOLUME_TRAIL_H: i64 = 24;
pub const BUY_H: i64 = 2;
pub const SELL_H: i64 = 5;
pub const CLICK_H: i64 = 6;
pub static MIN_VOLUME_SHARE: LazyLock<Qty> = LazyLock::new(|| Qty::new(1, 2));
pub static TOUCH_BUY: LazyLock<Qty> = LazyLock::new(|| Qty::new(415, 1000));
pub static TOUCH_SELL: LazyLock<Qty> = LazyLock::new(|| Qty::new(420, 1000));

pub type Series = BTreeMap<i64, BTreeMap<i64, Bucket>>;
pub type Limits = BTreeMap<i64, i64>;
pub type Readings = (Option<Reading>, Option<Reading>);

/// The data files and Python bridge carry small whole quantities as JSON
/// integers and all other rationals as reduced numerator/denominator text.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Qty(BigRational);

impl Qty {
    pub fn new(n: i64, d: i64) -> Self {
        Self(BigRational::new(n.into(), d.into()))
    }

    pub fn floor_mul(&self, n: i64) -> Option<i64> {
        (&self.0 * BigInt::from(n)).floor().to_integer().to_i64()
    }

    pub fn ceil_mul(&self, n: i64) -> Option<i64> {
        (&self.0 * BigInt::from(n)).ceil().to_integer().to_i64()
    }

    /// Nearest even integer without narrowing the ratio to a float.
    pub fn round_mul(&self, n: i64) -> Option<i64> {
        let x = &self.0 * BigInt::from(n);
        let mut q = x.to_integer();
        let twice_remainder = (x.numer().abs() % x.denom()) << 1;
        if twice_remainder > *x.denom() || (twice_remainder == *x.denom() && q.bit(0)) {
            q += x.numer().signum();
        }
        q.to_i64()
    }

    pub fn affordable(&self, coins: i64) -> Option<i64> {
        if self.0 <= BigRational::zero() {
            return None;
        }
        (integer(coins.max(0)) / &self.0)
            .floor()
            .to_integer()
            .to_i64()
    }
}

fn integer(n: i64) -> BigRational {
    BigRational::from_integer(n.into())
}

impl From<i64> for Qty {
    fn from(n: i64) -> Self {
        Self(integer(n))
    }
}

impl Serialize for Qty {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        if self.0.is_integer()
            && let Some(n) = self.0.numer().to_i64()
        {
            return s.serialize_i64(n);
        }
        s.serialize_str(&self.0.to_string())
    }
}

impl<'de> Deserialize<'de> for Qty {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Wire {
            Whole(i64),
            Rational(String),
        }
        match Wire::deserialize(d)? {
            Wire::Whole(n) => Ok(Self::from(n)),
            Wire::Rational(text) => text
                .parse::<BigRational>()
                .map(Self)
                .map_err(serde::de::Error::custom),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Leg {
    #[serde(alias = "id")]
    pub item_id: i64,
    pub name: String,
    pub qty: Qty,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Conversion {
    pub key: String,
    pub name: String,
    pub action: String,
    pub legs: String,
    pub inputs: Vec<Leg>,
    pub consumables: Vec<Leg>,
    pub outputs: Vec<Leg>,
    pub byproducts: Vec<Leg>,
    pub coins_out: i64,
    pub actions_per_hour: i64,
    pub requirements: String,
    pub source: String,
}

impl Conversion {
    pub fn items(&self) -> BTreeSet<i64> {
        self.bought()
            .chain(&self.outputs)
            .chain(&self.byproducts)
            .map(|leg| leg.item_id)
            .collect()
    }
    pub fn bought(&self) -> impl Iterator<Item = &Leg> {
        self.inputs.iter().chain(&self.consumables)
    }
    fn resting_buy(&self) -> bool {
        self.legs.starts_with('P')
    }
    fn resting_sell(&self) -> bool {
        self.legs.as_bytes().get(1) == Some(&b'P')
    }
    fn sides(&self) -> impl Iterator<Item = (&Leg, &'static str, bool)> {
        let buy = if self.resting_buy() { "low" } else { "high" };
        let sell = if self.resting_sell() { "high" } else { "low" };
        self.inputs
            .iter()
            .map(move |x| (x, buy, true))
            .chain(self.outputs.iter().map(move |x| (x, sell, false)))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Quote {
    pub buy: Vec<i64>,
    pub consumables: Vec<i64>,
    pub sell: Vec<i64>,
    pub cost: Qty,
    pub margin: Qty,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Reading {
    pub ts: i64,
    pub quote: Quote,
    pub readings: usize,
    pub median: Option<Qty>,
    pub above_quantile: bool,
    pub volume_ok: bool,
    pub caps: Option<Qty>,
}

pub fn bucket(series: &Series, item_id: i64, ts: i64) -> Option<&Bucket> {
    series.get(&item_id)?.get(&ts)
}

pub fn last(series: &Series, item_id: i64, ts: i64, side: &str) -> Option<f64> {
    let rows = series.get(&item_id)?;
    (0..=PRICE_FRESH_H).find_map(|k| {
        let b = rows.get(&(ts - k * HOUR))?;
        if side == "high" {
            b.avg_high
        } else {
            b.avg_low
        }
    })
}

pub fn quote(c: &Conversion, series: &Series, ts: i64, exempt: &BTreeSet<i64>) -> Option<Quote> {
    let mut buy = Vec::with_capacity(c.inputs.len());
    let mut sell = Vec::with_capacity(c.outputs.len());
    let mut consumables = Vec::with_capacity(c.consumables.len());
    let mut cost = BigRational::zero();
    let mut revenue = integer(c.coins_out);
    for leg in &c.inputs {
        let b = bucket(series, leg.item_id, ts)?;
        let p = if c.resting_buy() {
            round(b.avg_low?).checked_add(1)?
        } else {
            b.avg_high?.ceil().to_i64()?
        };
        if p <= 0 {
            return None;
        }
        buy.push(p);
        cost += &leg.qty.0 * BigInt::from(p);
    }
    for leg in &c.outputs {
        let b = bucket(series, leg.item_id, ts)?;
        let p = if c.resting_sell() {
            round(b.avg_high?).checked_sub(1)?
        } else {
            b.avg_low?.floor().to_i64()?
        };
        if p <= 0 {
            return None;
        }
        sell.push(p);
        revenue += &leg.qty.0 * BigInt::from(net_proceeds(p, exempt.contains(&leg.item_id)));
    }
    for leg in &c.consumables {
        let raw = last(series, leg.item_id, ts, "high")?;
        if raw <= 0.0 {
            return None;
        }
        let p = raw.ceil().to_i64()?;
        consumables.push(p);
        cost += &leg.qty.0 * BigInt::from(p);
    }
    for leg in &c.byproducts {
        if let Some(raw) = last(series, leg.item_id, ts, "low") {
            let price = raw.floor().to_i64()?;
            revenue +=
                &leg.qty.0 * BigInt::from(net_proceeds(price, exempt.contains(&leg.item_id)));
        }
    }
    let margin = Qty(revenue - &cost);
    Some(Quote {
        buy,
        consumables,
        sell,
        cost: Qty(cost),
        margin,
    })
}

fn middle(sorted: &[Qty]) -> Qty {
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        Qty((&sorted[mid - 1].0 + &sorted[mid].0) / BigInt::from(2))
    } else {
        sorted[mid].clone()
    }
}

pub fn median(values: &[Qty]) -> Option<Qty> {
    if values.is_empty() {
        return None;
    }
    let mut xs = values.to_vec();
    xs.sort_unstable();
    Some(middle(&xs))
}

fn interpolate(sorted: &[Qty], percent: i64) -> Qty {
    let pos = (percent as usize) * (sorted.len() - 1);
    let lo = pos / 100;
    let Some(next) = sorted.get(lo + 1) else {
        return sorted[lo].clone();
    };
    Qty(&sorted[lo].0 + (&next.0 - &sorted[lo].0) * Qty::new((pos % 100) as i64, 100).0)
}

pub fn percentile(values: &[Qty], percent: i64) -> Option<Qty> {
    if values.is_empty() || !(0..=100).contains(&percent) {
        return None;
    }
    let mut xs = values.to_vec();
    xs.sort_unstable();
    Some(interpolate(&xs, percent))
}

pub fn volume(bucket: Option<&Bucket>, side: &str) -> f64 {
    bucket.map_or(0.0, |b| if side == "low" { b.low_vol } else { b.high_vol })
}

pub fn volume_share(series: &Series, item_id: i64, side: &str, ts: i64) -> Option<Qty> {
    let rows = series.get(&item_id)?;
    let mut past: Vec<_> = (1..=WINDOW_H)
        .map(|k| volume(rows.get(&(ts - k * HOUR)), side))
        .filter(|&v| v > 0.0)
        .collect();
    if past.is_empty() {
        return None;
    }
    past.sort_unstable_by(f64::total_cmp);
    let mid = past.len() / 2;
    let mut usual = BigRational::from_float(past[mid])?;
    if past.len().is_multiple_of(2) {
        usual = (usual + BigRational::from_float(past[mid - 1])?) / BigInt::from(2);
    }
    let now = BigRational::from_float(volume(rows.get(&ts), side))?;
    Some(Qty(now / usual))
}

pub fn volume_ok(c: &Conversion, series: &Series, ts: i64) -> bool {
    c.sides().all(|(leg, side, _)| {
        [ts, ts - HOUR].into_iter().all(|h| {
            volume_share(series, leg.item_id, side, h)
                .is_some_and(|share| share >= *MIN_VOLUME_SHARE)
        })
    })
}

pub fn caps(c: &Conversion, series: &Series, ts: i64, limits: &Limits) -> Option<Qty> {
    let mut bound = integer(c.actions_per_hour) * BigInt::from(CLICK_H);
    for leg in c.bought() {
        if leg.qty.0 <= BigRational::zero() {
            return None;
        }
        if let Some(&limit) = limits.get(&leg.item_id).filter(|&&limit| limit != 0) {
            bound = bound.min(integer(limit) / &leg.qty.0);
        }
    }
    for (leg, side, buy) in c.sides() {
        if leg.qty.0 <= BigRational::zero() {
            return None;
        }
        let mut total = BigRational::zero();
        for k in 0..VOLUME_TRAIL_H {
            let v = volume(bucket(series, leg.item_id, ts - k * HOUR), side);
            total += BigRational::from_float(v)?;
        }
        let hourly = total / BigInt::from(VOLUME_TRAIL_H);
        let capture = match (buy, side) {
            (true, "low") => integer(BUY_H) * &TOUCH_BUY.0,
            (true, _) => integer(BUY_H),
            (false, "high") => integer(SELL_H) * &TOUCH_SELL.0,
            (false, _) => integer(SELL_H),
        };
        bound = bound.min(capture * hourly / &leg.qty.0);
    }
    Some(Qty(bound))
}

fn reading(
    c: &Conversion,
    series: &Series,
    ts: i64,
    quotes: &[Option<Quote>],
    limits: &Limits,
) -> Option<Reading> {
    let (active, history) = quotes.split_last()?;
    let q = active.as_ref()?;
    let mut past: Vec<_> = history.iter().flatten().map(|q| q.margin.clone()).collect();
    let usable = past.len() >= MIN_READINGS;
    if usable {
        past.sort_unstable();
    }
    Some(Reading {
        ts,
        quote: q.clone(),
        readings: past.len(),
        median: usable.then(|| middle(&past)),
        above_quantile: usable && q.margin > interpolate(&past, QUANTILE_PERCENT),
        volume_ok: volume_ok(c, series, ts),
        caps: caps(c, series, ts, limits),
    })
}

/// Price both observation windows once. The newest quote in each window
/// must beat its own previous 336 hours, so exclude it from the percentile.
pub fn readings(
    c: &Conversion,
    series: &Series,
    ts: i64,
    limits: &Limits,
    exempt: &BTreeSet<i64>,
) -> Readings {
    let quotes: Vec<_> = (0..=WINDOW_H + 1)
        .rev()
        .map(|k| quote(c, series, ts - k * HOUR, exempt))
        .collect();
    (
        reading(c, series, ts, &quotes[1..], limits),
        reading(c, series, ts - HOUR, &quotes[..quotes.len() - 1], limits),
    )
}

pub fn can_reach_floor(q: Option<&Quote>) -> bool {
    q.is_some_and(|q| {
        &q.margin.0 * BigInt::from(100 * (MAX_JUMP - 1))
            >= &q.cost.0 * BigInt::from(EXCESS_PERCENT * POSITION_SLOTS * MAX_JUMP)
    })
}

pub fn position_actions(r: &Reading, bankroll: i64) -> Option<i64> {
    if r.quote.cost.0 <= BigRational::zero() {
        return None;
    }
    let cash = integer(bankroll.max(0) / POSITION_SLOTS) / &r.quote.cost.0;
    let bound = match &r.caps {
        Some(cap) => cash.min(cap.0.clone()),
        None => cash,
    };
    bound.floor().to_integer().to_i64()
}

pub fn fires(r: Option<&Reading>, bankroll: i64) -> bool {
    let Some(r) = r else {
        return false;
    };
    let Some(median) = r.median.as_ref().filter(|v| v.0.is_positive()) else {
        return false;
    };
    let m = &r.quote.margin.0;
    if !m.is_positive()
        || m * BigInt::from(100) < &r.quote.cost.0 * BigInt::from(MIN_MARGIN_PERCENT)
        || !r.above_quantile
        || m > &(&median.0 * BigInt::from(MAX_JUMP))
        || !r.volume_ok
    {
        return false;
    }
    let Some(n) = position_actions(r, bankroll).filter(|&n| n >= 1) else {
        return false;
    };
    (m - &median.0) * BigInt::from(n) * BigInt::from(100)
        >= integer(bankroll) * BigInt::from(EXCESS_PERCENT)
}

pub fn unusual(now_reading: Option<&Reading>, before: Option<&Reading>, bankroll: i64) -> bool {
    let (Some(a), Some(b)) = (now_reading, before) else {
        return false;
    };
    a.ts.checked_sub(HOUR) == Some(b.ts) && fires(Some(a), bankroll) && fires(Some(b), bankroll)
}

pub fn actions_allowed(c: &Conversion, cost: &Qty, coins: i64, limit_left: &Limits) -> Option<i64> {
    if cost.0 <= BigRational::zero() {
        return None;
    }
    let mut out = integer(coins.max(0)) / &cost.0;
    for leg in c.bought() {
        if let Some(&left) = limit_left.get(&leg.item_id) {
            if leg.qty.0 <= BigRational::zero() {
                return None;
            }
            out = out.min(integer(left.max(0)) / &leg.qty.0);
        }
    }
    out.floor().to_integer().to_i64()
}

/// Buying a fractional consumable still reserves one whole unit. Cost is
/// monotone but stepwise, so find the largest affordable batch by bisection.
pub fn affordable_batch(c: &Conversion, q: &Quote, n: i64, coins: i64) -> Option<i64> {
    if c.inputs.len() + c.consumables.len() != q.buy.len() + q.consumables.len() {
        return None;
    }
    let budget = BigInt::from(coins);
    let cost = |actions: i64| {
        c.bought()
            .zip(q.buy.iter().chain(&q.consumables))
            .map(|(leg, &price)| {
                (&leg.qty.0 * BigInt::from(actions)).ceil().to_integer() * BigInt::from(price)
            })
            .sum::<BigInt>()
    };
    if cost(n) <= budget {
        return Some(n);
    }
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let mid = hi - (hi - lo) / 2;
        if cost(mid) <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Some(lo)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn recipe() -> Conversion {
        serde_json::from_value(json!({
            "key":"k","name":"Test","action":"Make","legs":"XP",
            "inputs":[{"id":1,"name":"Input","qty":1}],
            "consumables":[{"id":3,"name":"Rune","qty":1}],
            "outputs":[{"id":2,"name":"Output","qty":1}],
            "byproducts":[],"coins_out":0,"actions_per_hour":1000,
            "requirements":"none","source":"test",
        }))
        .unwrap()
    }

    fn history() -> Series {
        let mut series = Series::new();
        for k in 0..400 {
            let ts = -k * HOUR;
            let high = if k < 2 {
                1900.0
            } else {
                1500.0 + 2.0 * (k % 7) as f64
            };
            for (id, avg_high, avg_low) in [
                (1, 1000. + (k % 5) as f64, 990.),
                (2, high, 1480.),
                (3, 50., 49.),
            ] {
                series.entry(id).or_default().insert(
                    ts,
                    Bucket {
                        ts,
                        avg_high: Some(avg_high),
                        high_vol: 10000.,
                        avg_low: Some(avg_low),
                        low_vol: 10000.,
                    },
                );
            }
        }
        series
    }

    #[test]
    fn exact_interpolation_cash_and_ties_are_independent_of_binary64() {
        let values: Vec<_> = (1..=10).map(Qty::from).collect();
        assert_eq!(percentile(&values, 95), Some(Qty::new(955, 100)));
        assert_eq!(median(&values), Some(Qty::new(11, 2)));
        for (n, result) in [(1, 0), (3, 2), (5, 2), (-3, -2), (-5, -2)] {
            assert_eq!(Qty::new(n, 2).round_mul(1), Some(result));
        }
        let limit = (1 << 53) + 3;
        let mut c = recipe();
        assert_eq!(
            actions_allowed(&c, &1.into(), limit + 100, &Limits::from([(1, limit)])),
            Some(limit)
        );
        c.consumables[0].qty = Qty::new(1, 5);
        let q = Quote {
            buy: vec![1],
            consumables: vec![100],
            sell: Vec::new(),
            cost: 21.into(),
            margin: 100.into(),
        };
        assert_eq!(affordable_batch(&c, &q, 4, 84), Some(0));
        assert_eq!(affordable_batch(&c, &q, 6, 126), Some(5));
    }

    #[test]
    fn fractional_yields_and_consumable_price_age() {
        let mut c = recipe();
        let mut series = history();
        c.outputs[0].qty = Qty::new(144, 5);
        c.consumables.clear();
        series.get_mut(&2).unwrap().get_mut(&0).unwrap().avg_high = Some(101.);
        let q = quote(&c, &series, 0, &BTreeSet::new()).unwrap();
        assert_eq!(q.margin, Qty::new(9112, 5));
        assert_eq!(serde_json::to_value(&q).unwrap()["margin"], "9112/5");
        let ts = -24 * HOUR;
        series.get_mut(&3).unwrap().retain(|&t, _| t <= ts);
        assert!(quote(&recipe(), &series, 0, &BTreeSet::new()).is_some());
        series.get_mut(&3).unwrap().remove(&ts);
        assert!(quote(&recipe(), &series, 0, &BTreeSet::new()).is_none());
    }

    #[test]
    fn both_hourly_windows_need_trade_volume_and_excess() {
        let mut c = recipe();
        let mut series = history();
        let scan = |s: &Series| {
            readings(
                &recipe(),
                s,
                0,
                &Limits::from([(1, 20000)]),
                &BTreeSet::new(),
            )
        };
        let (now, before) = scan(&series);
        assert_eq!(now.as_ref().unwrap().readings, 336);
        assert_eq!(now.as_ref().unwrap().caps, Some(6000.into()));
        assert!(unusual(now.as_ref(), before.as_ref(), 40_000_000));
        assert!(!unusual(now.as_ref(), before.as_ref(), 0));
        c.actions_per_hour = 1_000_000;
        assert_eq!(caps(&c, &series, 0, &Limits::new()), Some(20000.into()));
        c.legs = "PP".into();
        assert_eq!(caps(&c, &series, 0, &Limits::new()), Some(8300.into()));
        for (volume, expected) in [(4999., false), (5000., true)] {
            series
                .get_mut(&2)
                .unwrap()
                .get_mut(&(-2 * HOUR))
                .unwrap()
                .high_vol = volume;
            let (now, before) = scan(&series);
            assert_eq!(unusual(now.as_ref(), before.as_ref(), 40_000_000), expected);
        }
    }
}
