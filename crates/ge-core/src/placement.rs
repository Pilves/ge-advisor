//! Fixed bid experiment. The hash determines a quote for a UTC hour. Ranking,
//! order size and fill forecasts continue to use the control quote.

use crate::estimates::{numbers, product};
use crate::features::HOUR;
use crate::model::{Candidate, Numbers};
use crate::pynum::round;
use crate::tax::{net_proceeds, unit_profit};
use indexmap::IndexMap;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub const ARMS: [&str; 3] = ["plus1", "join", "deep"];
pub const DEEP_BP: i64 = 25;
pub const SALT: &str = "ge-advisor bid placement 2026-11";
pub const LIQUID_UNITS_H: f64 = 1000.0;
pub const HORIZON_S: i64 = 15 * 60;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Arm {
    pub name: String,
    pub bid: i64,
    pub r#ref: f64,
    pub control: i64,
}

pub fn arm_bids(reference: f64) -> Option<IndexMap<String, i64>> {
    let join = round(reference);
    if join < 2 {
        return None;
    }
    // Apply the basis point cut to the exact binary value of P. A rounded
    // intermediate can change the floor by one at an integer boundary.
    let cut = BigRational::new(BigInt::from(10_000 - DEEP_BP), BigInt::from(10_000));
    let deep = (BigRational::from_float(reference)? * cut)
        .floor()
        .to_integer()
        .to_i64()?
        .min(join - 1);
    if deep < 1 {
        return None;
    }
    Some(IndexMap::from([
        ("plus1".into(), join.checked_add(1)?),
        ("join".into(), join),
        ("deep".into(), deep),
    ]))
}

pub fn arm_for(item_id: i64, now: i64) -> &'static str {
    let hour = now.div_euclid(HOUR);
    let digest = Sha256::digest(format!("{SALT}:{item_id}:{hour}"));
    let prefix = u64::from_be_bytes(digest[..8].try_into().expect("SHA256 has 32 bytes"));
    ARMS[(prefix % ARMS.len() as u64) as usize]
}

pub fn liquid(numbers: &Numbers) -> bool {
    ["hourly_buy_vol", "hourly_sell_vol"]
        .into_iter()
        .all(|side| {
            numbers
                .get(side)
                .and_then(Value::as_f64)
                .is_some_and(|v| v >= LIQUID_UNITS_H)
        })
}

/// Check all arms before drawing one so each arm samples the same population.
pub fn choose(
    item_id: i64,
    bid: i64,
    numbers: &Numbers,
    now: i64,
    passes: impl FnMut(i64) -> bool,
) -> Option<Arm> {
    let reference = numbers.get("newest_low")?.as_f64()?;
    if !liquid(numbers) {
        return None;
    }
    let bids = arm_bids(reference)?;
    if bids["plus1"] != bid || !bids.values().copied().all(passes) {
        return None;
    }
    let name = arm_for(item_id, now);
    Some(Arm {
        name: name.to_owned(),
        bid: bids[name],
        r#ref: reference,
        control: bid,
    })
}

pub fn quote_passes(
    ask: i64,
    exempt: bool,
    min_unit_profit: i64,
    min_margin: f64,
) -> impl Fn(i64) -> bool {
    move |bid| {
        let profit = unit_profit(bid, ask, exempt);
        ask > bid && profit >= 1.max(min_unit_profit) && profit as f64 >= min_margin * bid as f64
    }
}

fn total(price: i64, qty: i64) -> Result<i64, &'static str> {
    product(price, qty).ok_or("amount exceeds the GP range")
}

pub fn with_arm(c: &Candidate, arm: &Arm, exempt: bool) -> Result<Candidate, &'static str> {
    let profit = unit_profit(arm.bid, c.ask.ok_or("placement requires an ask")?, exempt);
    let capital = total(arm.bid, c.qty)?;
    let mut placed = c.clone();
    let n = &mut placed.numbers;
    let roi = profit as f64 / arm.bid as f64;
    n.extend(numbers! {
        "bid":arm.bid,
        "unit_profit":profit,
        "profit_if_filled": total(c.qty,profit)?,
        "capital_tied":capital,
        "roi":roi,
        "margin_fraction":roi,
        "bid_arm":arm.name,
        "bid_ref":arm.r#ref,
        "control_bid":arm.control,
        "control_ep":c.ep,
    });
    if let Some(sold) = n.get("expected_sold_units").and_then(Value::as_i64) {
        let ep = total(profit, sold)?;
        n.extend(numbers! {"session_profit":ep, "ep":ep, "gross":ep});
        placed.ep = ep as f64;
    }
    if let Some(qty) = n.get("expected_unsold_qty") {
        let cost = if let Some(count) = qty.as_i64() {
            Value::from(total(count, arm.bid)?)
        } else {
            Value::from(qty.as_f64().ok_or("invalid expected unsold quantity")? * arm.bid as f64)
        };
        n.insert("expected_unsold_cost".into(), cost);
    }
    if let Some(exit) = n.get("stress_exit").and_then(Value::as_i64) {
        let loss = (arm.bid - net_proceeds(exit, exempt)).max(0);
        n.extend(numbers! {"exit_loss_per_unit":loss, "exit_loss":total(c.qty,loss)?});
    }
    placed.bid = Some(arm.bid);
    placed.unit_profit = Some(profit);
    placed.capital_tied = capital;
    placed.ep_per_capital = if capital == 0 {
        0.0
    } else {
        placed.ep / capital as f64
    };
    Ok(placed)
}

pub fn flip_with_arm(f: &Numbers, arm: &Arm, exempt: bool) -> Result<Numbers, &'static str> {
    let required = |field: &str| {
        f.get(field)
            .and_then(Value::as_i64)
            .ok_or("invalid volume flip")
    };
    let profit = unit_profit(arm.bid, required("ask")?, exempt);
    let ep = total(profit, required("sold")?)?;
    let max_buy = required("max_buy")?;
    let mut placed = f.clone();
    placed.extend(numbers! {
        "bid":arm.bid,
        "unit_profit":profit,
        "cost":total(arm.bid,max_buy)?,
        "quick_profit":total(max_buy,profit)?,
        "session_profit":ep,
        "ep":ep,
        "roi":profit as f64 / arm.bid as f64,
        "bid_arm":arm.name,
        "bid_ref":arm.r#ref,
        "control_bid":arm.control,
    });
    Ok(placed)
}

#[cfg(test)]
mod tests {
    use super::*;
    const NOW: i64 = 1_795_000_000;

    #[test]
    fn exact_grid_and_sha256_experiment_assignment() {
        for p in [1.0, 1.4] {
            assert!(arm_bids(p).is_none());
        }
        for (reference, expected) in [
            (1.6, [3, 2, 1]),
            (2.5, [3, 2, 1]),
            (99.5, [101, 100, 99]),
            (400.0, [401, 400, 399]),
            (401.0, [402, 401, 399]),
            (1200.0, [1201, 1200, 1197]),
            (100000.4, [100001, 100000, 99750]),
        ] {
            let bids = arm_bids(reference).unwrap();
            assert_eq!(ARMS.map(|k| bids[k]), expected);
        }
        let hour = NOW / HOUR * HOUR;
        for (h, expected) in ["deep", "plus1", "deep", "join", "deep", "plus1"]
            .iter()
            .enumerate()
        {
            for offset in [0, HOUR - 1] {
                assert_eq!(arm_for(4151, hour + h as i64 * HOUR + offset), *expected);
            }
        }
    }

    #[test]
    fn all_arms_must_pass_and_the_draw_changes_only_the_quote_math() {
        let n = numbers! {"newest_low":99.6,"hourly_buy_vol":1000,"hourly_sell_vol":1000,
        "expected_sold_units":40,"expected_unsold_qty":12.0,"stress_exit":90,"rank_ep":999.0};
        assert_eq!(choose(4151, 101, &n, NOW, |b| b != 99), None);
        assert_eq!(choose(4151, 101, &n, NOW, |b| b != 101), None);
        let arm = choose(4151, 101, &n, NOW, quote_passes(110, false, 3, 0.01)).unwrap();
        let c = Candidate {
            bid: Some(101),
            ask: Some(110),
            qty: 500,
            ep: 280.,
            numbers: n,
            ..Default::default()
        };
        let placed = with_arm(&c, &arm, false).unwrap();
        assert_eq!(
            (placed.bid, placed.qty, placed.capital_tied, placed.ep),
            (Some(99), 500, 49500, 360.)
        );
        assert_eq!(placed.numbers["expected_unsold_cost"], 1188.);
        assert_eq!(placed.numbers["exit_loss"], 5_000);
        assert_eq!(placed.numbers["rank_ep"], 999.);
        assert_eq!(placed.numbers["control_ep"], c.ep);
        assert!(!c.numbers.contains_key("bid_arm"));
        let flip =
            flip_with_arm(&numbers! {"ask":110,"sold":300,"max_buy":5000}, &arm, false).unwrap();
        assert_eq!(flip["ep"], 2700);
        assert_eq!(flip["cost"], 495_000);
        assert!(
            flip_with_arm(
                &numbers! {"ask":110,"sold":300,"max_buy":i64::MAX},
                &arm,
                false
            )
            .is_err()
        );
    }
}
