//! Closed hourly charts for manual visits. Each example quotes entry at its
//! own start, quotes the exit at the next visit, and only then observes sales.

use crate::filters::resale_supported;
use crate::{pynum, tax};
use num_rational::BigRational;
use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};

pub const HOUR: i64 = 3600;
pub const DAYS: usize = 14;
pub const HISTORY: usize = 17 * 24;
pub const RECIPES: [&str; 4] = ["quartile", "middle", "steady", "discount"];
pub const FULL: i64 = 100;
pub const FEATURES: [&str; 35] = [
    "buy_hours",
    "sell_hours",
    "two_sided",
    "day_week",
    "recent_day",
    "recent_spread",
    "day_spread",
    "week_spread",
    "day_low_range",
    "day_high_range",
    "week_low_range",
    "supply",
    "demand",
    "imbalance",
    "supply_peak",
    "demand_peak",
    "bid",
    "margin",
    "quantity",
    "limit_share",
    "depth_share",
    "load_buy",
    "load_sell",
    "entry_hits",
    "completed",
    "sold_share",
    "stock_share",
    "mean_return",
    "error",
    "worst",
    "without_best",
    "recent_return",
    "quartile",
    "middle",
    "discount",
];

pub type Result<T> = std::result::Result<T, &'static str>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "[i64;5]", into = "[i64;5]")]
pub struct Bar {
    pub low: i64,
    pub ceiling: i64,
    pub supply: i64,
    pub high: i64,
    pub demand: i64,
}

impl From<[i64; 5]> for Bar {
    fn from([low, ceiling, supply, high, demand]: [i64; 5]) -> Self {
        Self {
            low,
            ceiling,
            supply,
            high,
            demand,
        }
    }
}

impl From<Bar> for [i64; 5] {
    fn from(b: Bar) -> Self {
        [b.low, b.ceiling, b.supply, b.high, b.demand]
    }
}

pub const EMPTY: Bar = Bar {
    low: 0,
    ceiling: 0,
    supply: 0,
    high: 0,
    demand: 0,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "[i64;5]", into = "[i64;5]")]
pub struct Passage {
    pub bid: i64,
    pub ask: i64,
    pub supply: i64,
    pub demand: i64,
    pub mark: i64,
}

impl From<[i64; 5]> for Passage {
    fn from([bid, ask, supply, demand, mark]: [i64; 5]) -> Self {
        Self {
            bid,
            ask,
            supply,
            demand,
            mark,
        }
    }
}
impl From<Passage> for [i64; 5] {
    fn from(p: Passage) -> Self {
        [p.bid, p.ask, p.supply, p.demand, p.mark]
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Market {
    pub item_id: i64,
    pub family: i64,
    pub limit: i64,
    pub exempt: bool,
    pub bid: i64,
    pub ask: i64,
    pub recipe: String,
    pub buy_hours: i64,
    pub sell_hours: i64,
    pub limit_qty: i64,
    pub passages: [Passage; DAYS],
    pub chart: [f64; 16],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ticket {
    pub item_id: i64,
    pub family: i64,
    pub bid: i64,
    pub ask: i64,
    pub qty: i64,
    pub recipe: String,
    pub net: i64,
    pub rule: f64,
    pub flow: f64,
    pub completed: i64,
    pub bought: i64,
    pub features: Vec<f64>,
}

impl Ticket {
    pub fn cost(&self) -> i128 {
        i128::from(self.qty) * i128::from(self.bid)
    }
}

/// Nearest lower order statistic of a nonempty, ordered sequence.
pub fn percentile(ordered: &[i64], n: usize) -> i64 {
    ordered[(ordered.len() - 1) * n / FULL as usize]
}

fn sorted(values: impl Iterator<Item = i64>) -> Vec<i64> {
    let mut result: Vec<_> = values.collect();
    result.sort_unstable();
    result
}

pub fn middle(values: impl IntoIterator<Item = i64>) -> i64 {
    percentile(&sorted(values.into_iter()), 50)
}

fn tail<T>(xs: &[T], len: usize) -> &[T] {
    &xs[xs.len().saturating_sub(len)..]
}

pub fn prices(rows: &[Bar], exempt: bool, recipe: &str) -> Result<(i64, i64)> {
    let low = |b: &Bar| (b.low > 0 && b.supply > 0).then_some(b.low);
    let high = |b: &Bar| (b.high > 0 && b.demand > 0).then_some(b.high);
    let lows = sorted(rows.iter().filter_map(low));
    let highs = sorted(rows.iter().filter_map(high));
    if lows.len().min(highs.len()) < 12 {
        return Ok((0, 0));
    }
    let (bid, ask) = match recipe {
        "quartile" => (percentile(&lows, 25), percentile(&highs, 75)),
        "middle" => (percentile(&lows, 50), percentile(&highs, 50)),
        "steady" | "discount" => {
            let recent = tail(rows, 6);
            let fresh_l = sorted(recent.iter().filter_map(low));
            let fresh_h = sorted(recent.iter().filter_map(high));
            if fresh_l.len().min(fresh_h.len()) < 3 {
                return Ok((0, 0));
            }
            let bid = percentile(&fresh_l, 50).min(percentile(&lows, 50));
            let bid = if recipe == "discount" {
                (i128::from(bid.min(percentile(&lows, 25))) * 97 / i128::from(FULL)) as i64
            } else {
                bid.checked_add(1).ok_or("Bid outside GP domain")?
            };
            let ask = percentile(&fresh_h, 50).min(percentile(&highs, 60));
            (bid, (ask - 1).max(1))
        }
        _ => return Err("Unknown price rule"),
    };
    Ok((bid, tax::off_round_ask(ask, exempt)))
}

pub fn reprice(
    rows: &[Bar],
    exempt: bool,
    recipe: &str,
    cost: i64,
    age: i64,
    floor_visits: i64,
) -> Result<Option<i64>> {
    if cost < 1 || age < 0 || floor_visits < 0 {
        return Err("Check cost basis and listing age");
    }
    let (_, mut ask) = prices(tail(rows, 24), exempt, recipe)?;
    if ask == 0 {
        return Ok(None);
    }
    if age < floor_visits {
        ask = ask.max(
            tax::checked_break_even_ask(cost, exempt).ok_or("Break-even ask outside GP domain")?,
        );
    }
    Ok(Some(ask))
}

fn volume(rows: &[Bar], side: impl Fn(&Bar) -> i64) -> Result<i64> {
    rows.iter()
        .map(side)
        .try_fold(0i64, i64::checked_add)
        .ok_or("Volume outside chart domain")
}

pub fn passage(
    bars: &[Bar],
    t: usize,
    buy_hours: i64,
    sell_hours: i64,
    exempt: bool,
    recipe: &str,
) -> Result<Passage> {
    if t < 24
        || t > bars.len()
        || !(1..=24).contains(&buy_hours)
        || !(1..=24).contains(&sell_hours)
        || bars.len() - t < (buy_hours + sell_hours) as usize
    {
        return Err("Expected complete hours for the visit");
    }
    let entry_end = t + buy_hours as usize;
    let stop = entry_end + sell_hours as usize;
    let (bid, _) = prices(&bars[t - 24..t], exempt, recipe)?;
    let (_, ask) = prices(&bars[entry_end - 24..entry_end], exempt, recipe)?;
    if bid == 0 || ask == 0 {
        return Ok(Passage::default());
    }
    let supply = volume(&bars[t..entry_end], |b| {
        if 0 < b.ceiling && b.ceiling <= bid {
            b.supply
        } else {
            0
        }
    })?;
    let demand = volume(&bars[entry_end..stop], |b| {
        if b.high >= ask { b.demand } else { 0 }
    })?;
    let last = bars[stop - 24..stop]
        .iter()
        .rev()
        .find(|b| b.supply != 0 && b.low > 0)
        .map_or(0, |b| b.low);
    Ok(Passage {
        bid,
        ask,
        supply,
        demand,
        mark: tax::net_proceeds(last, exempt),
    })
}

pub fn viable(bid: i64, ask: i64, exempt: bool) -> bool {
    bid > 0
        && ask > 0
        && tax::unit_profit(bid, ask, exempt) > 0
        && i128::from(ask) * 10 <= i128::from(bid) * 16
}

fn total(rows: &[Bar]) -> i128 {
    rows.iter()
        .map(|b| i128::from(b.supply) + i128::from(b.demand))
        .sum()
}

/// Python integer true division rounds once, even for products beyond 2^53.
fn ratio(a: i128, b: i128) -> f64 {
    if a.unsigned_abs() <= 1 << 53 && b.unsigned_abs() <= 1 << 53 {
        a as f64 / b as f64
    } else {
        BigRational::new_raw(a.into(), b.into())
            .to_f64()
            .expect("finite i128 ratio")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn screen(
    item: i64,
    family: i64,
    limit: Option<i64>,
    exempt: bool,
    bars: &[Bar],
    buy_hours: i64,
    sell_hours: i64,
    recipes: &[&str],
) -> Result<Vec<Market>> {
    if bars.len() != HISTORY || !(1..=24).contains(&buy_hours) || !(1..=24).contains(&sell_hours) {
        return Err("Expected complete hours and a 17-day chart");
    }
    let limit = limit.unwrap_or(0);
    if item <= 0 || limit < 1 || resale_supported(item).is_some() {
        return Ok(vec![]);
    }
    let recent = tail(bars, 24);
    let week = tail(bars, 168);
    let fresh = tail(recent, 6);
    let trades = |xs: &[Bar]| xs.iter().filter(|b| b.low != 0 && b.high != 0).count();
    let traded = trades(week);
    if trades(fresh) < 3 || traded < 84 {
        return Ok(vec![]);
    }
    if week
        .iter()
        .any(|b| b.low < 0 || b.high < 0 || b.supply < 0 || b.demand < 0)
    {
        return Err("Expected nonnegative prices and volumes");
    }
    let lows = |xs: &[Bar]| {
        sorted(
            xs.iter()
                .filter(|b| b.low > 0 && b.supply > 0)
                .map(|b| b.low),
        )
    };
    let highs = |xs: &[Bar]| {
        sorted(
            xs.iter()
                .filter(|b| b.high > 0 && b.demand > 0)
                .map(|b| b.high),
        )
    };
    let low = lows(recent);
    let high = highs(recent);
    if low.len().min(high.len()) < 12 {
        return Ok(vec![]);
    }
    let week_l = lows(week);
    let week_h = highs(week);
    let mid = percentile(&low, 50);
    let reference = percentile(&week_l, 50);
    let recent_l = middle(fresh.iter().map(|b| b.low).filter(|v| *v > 0));
    let recent_h = middle(fresh.iter().map(|b| b.high).filter(|v| *v > 0));
    // Integer bounds reject dislocations and one-day bursts before division.
    let price = 100 * i128::from(recent_l);
    let week_base = i128::from(reference);
    let day_base = i128::from(mid);
    if !(70 * week_base..=130 * week_base).contains(&price)
        || !(80 * day_base..=120 * day_base).contains(&price)
        || total(recent) * 7 > 3 * total(week)
    {
        return Ok(vec![]);
    }
    let buy_vol = volume(recent, |b| b.supply)?;
    let sell_vol = volume(recent, |b| b.demand)?;
    if buy_vol.min(sell_vol) < 10 {
        return Ok(vec![]);
    }
    let spread = |prices: &[i64]| i128::from(percentile(prices, 90) - percentile(prices, 10));
    let chart = [
        buy_hours as f64,
        sell_hours as f64,
        traded as f64 / 168.0,
        ratio(day_base, week_base) - 1.0,
        ratio(recent_l.into(), day_base) - 1.0,
        ratio(recent_h.into(), recent_l.into()) - 1.0,
        ratio(percentile(&high, 50).into(), day_base) - 1.0,
        ratio(percentile(&week_h, 50).into(), week_base) - 1.0,
        ratio(spread(&low), day_base),
        ratio(spread(&high), day_base),
        ratio(spread(&week_l), week_base),
        buy_vol as f64,
        sell_vol as f64,
        ratio(i128::from(buy_vol - sell_vol), total(recent)),
        ratio(
            recent.iter().map(|b| b.supply).max().unwrap().into(),
            buy_vol.into(),
        ),
        ratio(
            recent.iter().map(|b| b.demand).max().unwrap().into(),
            sell_vol.into(),
        ),
    ];
    let gap_days = ((buy_hours + sell_hours + 23) / 24) as usize;
    let mut options = vec![];
    for &recipe in recipes {
        let (bid, ask) = prices(recent, exempt, recipe)?;
        if !viable(bid, ask, exempt) {
            continue;
        }
        let mut passages = [Passage::default(); DAYS];
        for (day, path) in passages.iter_mut().enumerate() {
            let t = HISTORY - 24 * (gap_days + day);
            *path = passage(bars, t, buy_hours, sell_hours, exempt, recipe)?;
        }
        if passages.iter().filter(|p| p.bid > 0).count() < 10 {
            continue;
        }
        let depths = sorted(passages.iter().map(|p| p.demand));
        let depth = percentile(&depths, if recipe == "quartile" { 25 } else { 50 });
        let limit_qty = limit.min(depth / 10);
        if limit_qty <= 0 {
            continue;
        }
        options.push(Market {
            item_id: item,
            family,
            limit,
            exempt,
            bid,
            ask,
            recipe: recipe.into(),
            buy_hours,
            sell_hours,
            limit_qty,
            passages,
            chart,
        });
    }
    Ok(options)
}

pub fn ticket(offer: &Market, qty: i64) -> Result<Ticket> {
    if !(1..=offer.limit_qty).contains(&qty) {
        return Err("Quantity exceeds available chart depth");
    }
    let buy_flow = offer.chart[11];
    let sell_flow = offer.chart[12];
    if offer.limit <= 0
        || offer.bid <= 0
        || offer.ask < 0
        || !(1..=24).contains(&offer.buy_hours)
        || !(1..=24).contains(&offer.sell_hours)
        || buy_flow <= 0.0
        || sell_flow <= 0.0
    {
        return Err("Invalid check-in offer");
    }
    let (mut bought, mut sold, mut entries, mut completed) = (0i128, 0i128, 0i64, 0i64);
    let mut returns = [0.0; DAYS];
    for (p, r) in offer.passages.iter().zip(&mut returns) {
        if p.bid < 0 || p.ask < 0 || p.supply < 0 || p.demand < 0 || p.mark < 0 {
            return Err("Invalid check-in passage");
        }
        let take = qty.min(p.supply / 10);
        let exit_qty = take.min(p.demand / 10);
        entries += i64::from(take > 0);
        completed += i64::from(take > 0 && exit_qty == take);
        bought += i128::from(take);
        sold += i128::from(exit_qty);
        let realized =
            i128::from(exit_qty) * i128::from(tax::unit_profit(p.bid, p.ask, offer.exempt));
        let loss = i128::from(take - exit_qty) * i128::from((p.bid - p.mark).max(0));
        if p.bid > 0 {
            *r = ratio(realized - loss, i128::from(p.bid) * i128::from(qty));
        }
    }
    let sum = pynum::sum(returns);
    let mean = sum / DAYS as f64;
    let stderr = (pynum::sum(returns.iter().map(|r| (r - mean).powf(2.0)))
        / (DAYS * (DAYS - 1)) as f64)
        .sqrt();
    let spent = i128::from(qty) * i128::from(offer.bid);
    let edge = tax::unit_profit(offer.bid, offer.ask, offer.exempt);
    let span = (offer.buy_hours + offer.sell_hours) as f64;
    let rule = spent as f64 * (mean - stderr) / span;
    let capacity = DAYS as i128 * i128::from(qty);
    let volume = (buy_flow * offer.buy_hours as f64 / 240.0)
        .min(sell_flow * offer.sell_hours as f64 / 240.0);
    let flow = if qty as f64 <= volume {
        (i128::from(edge) * i128::from(qty)) as f64 / span
    } else {
        edge as f64 * volume / span
    };
    let mut features = Vec::with_capacity(FEATURES.len());
    features.extend(offer.chart);
    features.extend([
        offer.bid as f64,
        ratio(edge.into(), offer.bid.into()),
        qty as f64,
        ratio(qty.into(), offer.limit.into()),
        ratio(qty.into(), offer.limit_qty.into()),
        qty as f64 / buy_flow,
        qty as f64 / sell_flow,
        entries as f64 / DAYS as f64,
        completed as f64 / DAYS as f64,
        ratio(sold, capacity),
        ratio(bought - sold, capacity),
        mean,
        stderr,
        returns.into_iter().reduce(f64::min).unwrap(),
        (sum - returns.into_iter().reduce(f64::max).unwrap()) / (DAYS - 1) as f64,
        pynum::sum(returns[..3].iter().copied()) / 3.0,
        f64::from(offer.recipe == "quartile"),
        f64::from(offer.recipe == "middle"),
        f64::from(offer.recipe == "discount"),
    ]);
    Ok(Ticket {
        item_id: offer.item_id,
        family: offer.family,
        bid: offer.bid,
        ask: offer.ask,
        qty,
        recipe: offer.recipe.clone(),
        net: edge,
        rule,
        flow,
        completed,
        bought: entries,
        features,
    })
}
