//! Held inventory and resting-offer advice using only closed, observed buckets.

use crate::estimates::{numbers, product};
use crate::features::mad_sigma;
use crate::filters::general;
use crate::model::{Bucket, Numbers, Params};
use crate::pynum::{grouped, median, round};
use crate::tax::{break_even_ask, net_proceeds, off_round_ask};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

pub use crate::features::HOUR;
pub const BUCKET_S: i64 = crate::features::BUCKET_5M;
pub const RECENT_S: i64 = 900;
pub const MIN_OBSERVATIONS: i64 = 2;
pub const COMEBACK: &str = "buyers return to a price like this within 2 h about 3 times in 4";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PositionAdvice {
    pub break_even: i64,
    pub suggested_ask: Option<i64>,
    pub market: Option<f64>,
    pub verdict: String,
    pub reasons: Vec<String>,
    pub numbers: Numbers,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CutCheck {
    pub loss: i64,
    pub loss_fraction: f64,
    pub age_h: Option<f64>,
    pub too_lossy: bool,
    pub too_old: bool,
}

impl CutCheck {
    pub fn cut(&self) -> bool {
        self.too_lossy || self.too_old
    }
}

pub fn cut_check(
    unit_cost: i64,
    ask: i64,
    exempt: bool,
    held_since: Option<i64>,
    now: i64,
    params: &Params,
) -> CutCheck {
    let loss = unit_cost - net_proceeds(ask, exempt);
    let loss_fraction = if unit_cost > 0 {
        loss as f64 / unit_cost as f64
    } else {
        0.0
    };
    let age_h = held_since.map(|since| (now - since) as f64 / HOUR as f64);
    CutCheck {
        loss,
        loss_fraction,
        age_h,
        too_lossy: loss_fraction >= params.cut_loss_fraction,
        too_old: age_h.is_some_and(|age| age >= params.max_hold_h),
    }
}

/// Keep one observation per closed interval, retaining the order of the first
/// appearance and the price of the last valid trade at that timestamp.
pub fn recent_prices(buckets: &[Bucket], side: &str, now: i64, since: i64) -> Vec<f64> {
    let mut seen = IndexMap::new();
    for b in buckets {
        if b.ts < since || !(0..=RECENT_S).contains(&(now - (b.ts + BUCKET_S))) {
            continue;
        }
        let (price, volume) = if side == "buy" {
            (b.avg_low, b.low_vol)
        } else {
            (b.avg_high, b.high_vol)
        };
        if let Some(price) = price.filter(|&p| p > 0.0 && volume > 0.0) {
            seen.insert(b.ts, price);
        }
    }
    seen.into_values().collect()
}

fn ask_at(price: f64) -> i64 {
    (round(price) - 1).max(1)
}

pub fn market_ask(buckets: &[Bucket], now: i64) -> Option<i64> {
    let prices = recent_prices(buckets, "sell", now, 0);
    (prices.len() >= MIN_OBSERVATIONS as usize).then(|| ask_at(median(&prices)))
}

pub fn advise_position(
    qty: i64,
    avg_cost: i64,
    held_since: i64,
    now: i64,
    buckets: &[Bucket],
    params: &Params,
    exempt: bool,
) -> PositionAdvice {
    let break_even = break_even_ask(avg_cost, exempt);
    let age_h = (now - held_since) as f64 / HOUR as f64;
    let prices = recent_prices(buckets, "sell", now, 0);
    let mut numbers = numbers! {
        "qty": qty,
        "avg_cost": avg_cost,
        "capital_tied": product(qty, avg_cost),
        "held_since": held_since,
        "age_h": age_h,
        "break_even": break_even,
        "n_buckets": prices.len(),
        "cut_loss_fraction": params.cut_loss_fraction,
        "max_hold_h": params.max_hold_h,
    };
    let floor = grouped(break_even);
    if prices.len() < MIN_OBSERVATIONS as usize {
        return PositionAdvice {
            break_even,
            suggested_ask: None,
            market: None,
            verdict: "no data".into(),
            reasons: vec![format!(
                "Only {} recent instant-buy trade intervals; need {MIN_OBSERVATIONS} closed intervals ending within 15 minutes to price an exit. Break-even is {floor} gp.",
                prices.len(),
            )],
            numbers,
        };
    }

    let market = median(&prices);
    let best_ask = off_round_ask(ask_at(market), exempt);
    let unit_pnl = net_proceeds(best_ask, exempt) - avg_cost;
    let sigma = mad_sigma(&prices);
    numbers.extend(numbers! {
        "market": market,
        "best_ask": best_ask,
        "unit_pnl": unit_pnl,
        "sigma_high": sigma,
        "gap_sigma": (sigma != 0.0).then(|| (break_even as f64 - market) / sigma),
    });
    let buyers = grouped(round(market));
    let ask = grouped(best_ask);
    if best_ask >= break_even {
        return PositionAdvice {
            break_even,
            suggested_ask: Some(best_ask),
            market: Some(market),
            verdict: "sell".into(),
            reasons: vec![format!(
                "Buyers' median {buyers} gp clears your break-even of {floor} gp: ask {ask} gp for {} gp/unit after tax.",
                grouped(unit_pnl),
            )],
            numbers,
        };
    }

    let check = cut_check(avg_cost, best_ask, exempt, Some(held_since), now, params);
    numbers.extend(numbers! {
        "loss_per_unit": check.loss,
        "loss_total": product(check.loss, qty),
        "loss_fraction": check.loss_fraction,
    });
    let mut reasons = vec![format!(
        "Buyers' median {buyers} gp is under your break-even of {floor} gp: selling at {ask} gp loses {} gp/unit ({:.1}% of cost).",
        grouped(check.loss),
        check.loss_fraction * 100.0,
    )];
    let threshold = params.cut_loss_fraction * 100.0;
    let limit = general(params.max_hold_h);
    if check.too_lossy {
        reasons.push(format!(
            "That's at least the {threshold:.1}% cut threshold."
        ));
    }
    if check.too_old {
        reasons.push(format!("Held {age_h:.1} h, at least the {limit} h limit."));
    }
    let (verdict, price) = if check.cut() {
        reasons.push(format!(
            "Cut: ask {ask} gp, accept the loss and free the capital."
        ));
        ("cut", best_ask)
    } else {
        let status = if params.cut_loss_fraction >= 1.0 {
            "The loss cut is off".into()
        } else {
            format!("Under the {threshold:.1}% cut threshold")
        };
        reasons.push(format!(
            "{status} and held {age_h:.1} of {limit} h: hold at break-even; {COMEBACK}."
        ));
        ("hold", break_even)
    };
    PositionAdvice {
        break_even,
        suggested_ask: Some(price),
        market: Some(market),
        verdict: verdict.into(),
        reasons,
        numbers,
    }
}

pub fn probable_fill(crossing: Option<i64>, remaining: i64, capture: f64) -> &'static str {
    let Some(crossing) = crossing else {
        return "unknown";
    };
    let expected = capture * crossing as f64;
    if expected >= remaining as f64 {
        "likely_filled"
    } else if expected >= 1.0 {
        "partly"
    } else {
        "unlikely"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_price_per_closed_bucket_and_loss_boundary() {
        let row = |ts| Bucket {
            ts,
            avg_high: Some(970.0),
            high_vol: 5.0,
            avg_low: None,
            low_vol: 0.0,
        };
        let mut rows = vec![row(300), row(1500), row(1500), row(1800)];
        assert_eq!(market_ask(&rows, 1800), None);
        rows.push(row(1200));
        let p = Params {
            cut_loss_fraction: 0.05,
            ..Params::default()
        };
        let call = advise_position(10, 1000, 0, 1800, &rows, &p, false);
        assert_eq!(call.verdict, "cut");
        assert_eq!(call.suggested_ask, Some(969));
        assert_eq!(call.numbers["loss_total"], 500);
        assert!(cut_check(1000, 969, false, None, 1800, &p).cut());
        assert!(!cut_check(1000, 970, false, None, 1800, &p).cut());
    }
}
