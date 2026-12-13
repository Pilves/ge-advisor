//! Session sizing and ranking. Keep the ranking flow separate from the
//! touch-curve estimate used to price and time the order shown to the player.

use crate::estimates::{float_value, numbers, product};
use crate::features::{BUCKET_5M, HOUR};
use crate::model::{Candidate, Context, Gp, ItemData, Numbers, Params};
use crate::pynum::{fsum, round};
use serde_json::Value;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

pub const BETA: f64 = 0.765;
pub const ALPHA: f64 = 0.545;
pub const RANK_CAPTURE: f64 = 0.1;
pub const MAX_ORDER_PER_SOLD_UNIT: i64 = 20;
pub const VOLUME_FLIP_ROWS: i64 = 10;

/// Shared allowances and independent items occupy different namespaces.
pub fn selection_key(c: &Candidate) -> (&'static str, i64) {
    match c.buy_limit_group {
        Some(group) => ("group", group),
        None => ("item", c.item_id),
    }
}

pub fn plan_slots(params: &Params, ctx: &Context) -> i64 {
    let n = ctx.slots.unwrap_or(params.slots).max(0);
    if params.members { n } else { n.min(3) }
}

pub fn slot_cash(params: &Params, ctx: &Context) -> i64 {
    ctx.liquid.max(0) / plan_slots(params, ctx).max(1)
}

pub fn slot_numbers(
    item: &ItemData,
    bid: i64,
    params: &Params,
    ctx: &Context,
) -> Result<Numbers, &'static str> {
    let limit = item
        .buy_limit
        .ok_or("maximum order requires a known buy limit")?;
    if bid <= 0 {
        return Err("maximum order requires a positive bid");
    }
    let cash = slot_cash(params, ctx);
    let cash_qty = cash / bid;
    let remaining = (limit - item.limit_used).max(0);
    Ok(numbers! {
        "max_order": 1,
        "cash_per_slot": cash,
        "cash_qty_cap": cash_qty,
        "buy_limit": limit,
        "limit_remaining": remaining,
        "q_slot": cash_qty.min(remaining),
    })
}

/// The first eligible bucket starts strictly after the decision. Reserve the
/// reaction gap between legs before dividing the remaining whole buckets.
pub fn handoff(
    now: i64,
    horizon_h: f64,
    reaction_minutes: f64,
    tz: &str,
    bid_life_min: f64,
) -> Option<Numbers> {
    let end = now.checked_add(round(horizon_h * HOUR as f64))?;
    let first = (now.div_euclid(BUCKET_5M) + 1) * BUCKET_5M;
    let stop = end.div_euclid(BUCKET_5M) * BUCKET_5M;
    let delay = (reaction_minutes * 60.0).ceil() as i64;
    let gap = (delay as f64 / BUCKET_5M as f64).ceil() as i64;
    let usable = (stop - first).div_euclid(BUCKET_5M) - gap;
    let buy_n = if bid_life_min > 0.0 {
        let life = (bid_life_min * 60.0 / BUCKET_5M as f64).floor() as i64;
        (usable - 1).min(life.max(1))
    } else {
        usable.div_euclid(2)
    };
    let sell_n = usable - buy_n;
    if buy_n < 1 || sell_n < 1 {
        return None;
    }
    let buy_end = first + buy_n * BUCKET_5M;
    let buckets = horizon_h * HOUR as f64 / BUCKET_5M as f64;
    Some(numbers! {
        "buy_end_at": buy_end,
        "sell_start_at": buy_end + delay,
        "sell_end_at": end,
        "schedule_tz": tz,
        "hold_h": (end - now) as f64 / HOUR as f64,
        "buy_window_h": (buy_n * BUCKET_5M) as f64 / HOUR as f64,
        "exit_window_h": (sell_n * BUCKET_5M) as f64 / HOUR as f64,
        "buy_phase": buy_n as f64 / buckets,
        "sell_phase": sell_n as f64 / buckets,
    })
}

pub(crate) struct Forecast {
    pub bought: f64,
    pub sold: f64,
    pub ep: f64,
}

/// Unsold stock stays on offer. Only units expected to sell this session
/// contribute to EP2.
pub(crate) fn forecast(qty: f64, unit_profit: i64, e_buy: f64, e_sell: f64) -> Forecast {
    let bought = qty.min(BETA * e_buy);
    let sold = ALPHA * bought.min(e_sell);
    Forecast {
        bought,
        sold,
        ep: unit_profit as f64 * sold,
    }
}

pub fn ep2(qty: f64, unit_profit: i64, e_buy: f64, e_sell: f64) -> Numbers {
    let fills = forecast(qty, unit_profit, e_buy, e_sell);
    numbers! { "B": fills.bought, "C": fills.sold, "EP": fills.ep }
}

pub fn leg_time_h(qty: f64, rate: f64) -> f64 {
    if qty <= 0.0 {
        0.0
    } else if rate <= 0.0 {
        f64::INFINITY
    } else {
        qty / rate
    }
}

pub(crate) fn sized_fields(
    n: &Numbers,
    bid: i64,
    profit: i64,
    qty: i64,
    params: &Params,
) -> Result<Numbers, &'static str> {
    let input = |key: &str| {
        n.get(key)
            .and_then(Value::as_f64)
            .ok_or("missing flow estimate")
    };
    let shown = forecast(qty as f64, profit, input("E_buy")?, input("E_sell")?);
    let sold = shown.sold.floor() as i64;
    let capital = Gp::try_from(bid)?
        .cost(qty)
        .ok_or("order exceeds the GP range")?
        .get();
    let gross = product(profit, qty).ok_or("profit exceeds the GP range")?;
    let session_profit = product(profit, sold).ok_or("profit exceeds the GP range")?;
    let sell_rate = BETA * input("touch_rate_sell")?;
    let mut buy_h = leg_time_h(qty as f64, BETA * input("touch_rate_buy")?);
    let sell_h = if params.bid_life_min > 0.0 {
        buy_h = buy_h.min(params.bid_life_min / 60.0);
        leg_time_h(shown.bought, sell_rate)
    } else {
        leg_time_h(qty as f64, sell_rate)
    };
    let bought = if shown.bought == qty as f64 {
        Value::from(qty)
    } else {
        Value::from(shown.bought)
    };
    let mut out = numbers! {
        "offer_qty": qty,
        "capital_tied": capital,
        "profit_if_filled": gross,
        "expected_bought_qty": bought,
        "expected_completed_qty": shown.sold,
        "expected_sold_units": sold,
        "credited_qty": shown.sold,
        "expected_unsold_qty": shown.bought - shown.sold,
        "expected_unsold_cost": (shown.bought - shown.sold) * bid as f64,
        "session_profit": session_profit,
        "ep": session_profit,
        "gross": session_profit,
        "buy_time_h": float_value(buy_h),
        "sell_time_h": float_value(sell_h),
        "cycle_h": float_value(buy_h + params.reaction_minutes / 60.0 + sell_h),
    };
    if let Some(loss) = n.get("exit_loss_per_unit").and_then(Value::as_i64) {
        out.insert("exit_loss".into(), product(qty, loss).into());
    }
    Ok(out)
}

pub fn size_numbers(c: &Candidate, qty: i64, params: &Params) -> Result<Numbers, &'static str> {
    let bid = c.bid.ok_or("missing bid")?;
    let profit = c.unit_profit.ok_or("missing unit profit")?;
    sized_fields(&c.numbers, bid, profit, qty, params)
}

pub fn resize(c: &Candidate, qty: i64, bound: &str, params: &Params) -> Candidate {
    let mut order = c.clone();
    let sized = match size_numbers(c, qty, params) {
        Ok(fields) => fields,
        Err(reason) => {
            order.passed = false;
            order.selected = false;
            order.reasons.push(reason.into());
            return order;
        }
    };
    order.qty = qty;
    order.capital_tied = sized["capital_tied"].as_i64().unwrap();
    order.ep = sized["ep"].as_f64().unwrap();
    order.ep_per_capital = if order.capital_tied == 0 {
        0.0
    } else {
        order.ep / order.capital_tied as f64
    };
    order.t_roundtrip_h = sized["cycle_h"].as_f64();
    order.numbers.extend(sized);
    order.numbers.insert("quantity_bound".into(), bound.into());
    order
}

pub fn rank_ep(c: &Candidate) -> f64 {
    let value = match c.numbers.get("rank_ep") {
        Some(value) => value.as_f64(),
        None => Some(c.ep),
    };
    value.filter(|v| v.is_finite()).unwrap_or(f64::NEG_INFINITY)
}

pub fn rank_key(c: &Candidate) -> (f64, i64) {
    let per_hour = c.numbers.get("rank_per_hold_h").and_then(Value::as_f64);
    (-per_hour.unwrap_or_else(|| rank_ep(c)), c.item_id)
}

fn by_rank(a: &Candidate, b: &Candidate) -> Ordering {
    rank_key(a)
        .partial_cmp(&rank_key(b))
        .unwrap_or(Ordering::Equal)
}

/// Both planners sort and modify only passing candidates. Keep the failed
/// rows and their explanation maps in input order in the original allocation.
/// A batch already filtered by the caller needs no temporary partition.
pub(crate) fn ranked_prefix(
    cands: &mut Vec<Candidate>,
    compare: impl FnMut(&Candidate, &Candidate) -> Ordering,
) -> &mut [Candidate] {
    let count = if let Some(first) = cands.iter().position(|c| !c.passed) {
        let rest: Vec<_> = cands.extract_if(first.., |c| c.passed).collect();
        let n = first + rest.len();
        cands.splice(first..first, rest);
        n
    } else {
        cands.len()
    };
    let passed = &mut cands[..count];
    passed.sort_by(compare);
    passed
}

fn limit(order: &Candidate) -> i64 {
    order
        .numbers
        .get("limit_remaining")
        .and_then(Value::as_i64)
        .unwrap_or(order.qty)
}

/// The largest order that can meet the 5% sales floor at the allowance limit.
pub fn session_qty_cap(order: &Candidate) -> i64 {
    let n = &order.numbers;
    let Some(buy) = n.get("E_buy").and_then(Value::as_f64) else {
        return 0;
    };
    let Some(sell) = n.get("E_sell").and_then(Value::as_f64) else {
        return 0;
    };
    let sold = forecast(
        limit(order) as f64,
        order.unit_profit.unwrap_or(0),
        buy,
        sell,
    )
    .sold;
    // The result is only used as an upper bound on an i64 quantity.
    (sold.floor() as i64).saturating_mul(MAX_ORDER_PER_SOLD_UNIT)
}

/// Repeatedly split the remaining cash across uncapped orders. Each capped
/// order consumes its exact cost and releases its unused share for the rest.
pub fn water_fill(orders: &[Candidate], pool: i64) -> Vec<i64> {
    let caps: Vec<_> = orders
        .iter()
        .map(|o| limit(o).min(session_qty_cap(o)))
        .collect();
    let mut qty = vec![0; orders.len()];
    let mut open: Vec<_> = (0..orders.len())
        .filter(|&i| orders[i].bid.is_some_and(|p| p > 0))
        .collect();
    let mut left = pool.max(0);
    while !open.is_empty() {
        let share = left / open.len() as i64;
        let before = open.len();
        open.retain(|&i| {
            let cost = i128::from(caps[i]) * i128::from(orders[i].bid.unwrap());
            if cost > i128::from(share) {
                return true;
            }
            qty[i] = caps[i];
            left -= i64::try_from(cost).expect("capped cost within share");
            false
        });
        if before == open.len() {
            for i in open {
                qty[i] = share / orders[i].bid.unwrap();
            }
            break;
        }
    }
    qty
}

fn distinct<'a>(passed: impl Iterator<Item = &'a Candidate>, n: i64) -> Vec<Candidate> {
    let mut taken = BTreeSet::new();
    passed
        .filter(|c| c.qty > 0 && rank_ep(c) > 0.0 && taken.insert(selection_key(c)))
        .take(n.max(0) as usize)
        .cloned()
        .collect()
}

pub fn top_offers(cands: &[Candidate], n: i64) -> Vec<Candidate> {
    let mut passed: Vec<_> = cands.iter().filter(|c| c.passed).collect();
    passed.sort_by(|a, b| by_rank(a, b));
    distinct(passed.into_iter(), n)
}

pub(crate) fn plan_meta(
    ranked: &[Candidate],
    slots: i64,
    ctx: &Context,
    overnight_cash: Option<i64>,
) -> Numbers {
    let selected: Vec<_> = ranked.iter().filter(|c| c.selected).collect();
    let budget = ctx.liquid.max(0);
    let capital: i128 = selected.iter().map(|c| i128::from(c.capital_tied)).sum();
    let profit: i128 = selected
        .iter()
        .map(|c| i128::from(c.qty) * i128::from(c.unit_profit.unwrap_or(0)))
        .sum();
    let ep = fsum(selected.iter().map(|c| c.ep));
    let mut meta = numbers! {
        "plan_min_ep": 0.0,
        "plan_ep_before_minimum": ep,
        "plan_below_minimum": false,
        "plan_budget": budget,
        "plan_slots": slots,
    };
    if let Some(cash) = overnight_cash {
        meta.insert("plan_slot_cash".into(), cash.into());
    }
    meta.extend(numbers! {
        "plan_selected": selected.len(),
        "plan_capital": i64::try_from(capital).ok(),
        "plan_profit_if_filled": i64::try_from(profit).ok(),
        "plan_ep": ep,
    });
    if overnight_cash.is_none() {
        meta.insert(
            "plan_rank_ep".into(),
            fsum(selected.iter().map(|c| rank_ep(c))).into(),
        );
    }
    let fraction = if budget > 0 {
        capital as f64 / budget as f64
    } else {
        0.0
    };
    meta.insert("plan_budget_used".into(), fraction.into());
    meta
}

pub fn plan(
    cands: &[Candidate],
    params: &Params,
    ctx: &Context,
    slots: i64,
) -> (Vec<Candidate>, Numbers) {
    plan_owned(cands.to_vec(), params, ctx, slots)
}

pub fn plan_owned(
    cands: Vec<Candidate>,
    params: &Params,
    ctx: &Context,
    slots: i64,
) -> (Vec<Candidate>, Numbers) {
    plan_with_limit(cands, params, ctx, slots, ctx.liquid.max(0))
}

/// Research callers that omit free_slots ask for a ranking at the configured
/// account capacity, even when the per-slot cash came from a smaller slot
/// count. Preserve that historical projection separately from funded plans.
pub fn rank_at_capacity(
    cands: &[Candidate],
    params: &Params,
    ctx: &Context,
) -> (Vec<Candidate>, Numbers) {
    rank_at_capacity_owned(cands.to_vec(), params, ctx)
}

pub fn rank_at_capacity_owned(
    cands: Vec<Candidate>,
    params: &Params,
    ctx: &Context,
) -> (Vec<Candidate>, Numbers) {
    let slots = if params.members {
        params.slots
    } else {
        params.slots.min(3)
    };
    plan_with_limit(cands, params, ctx, slots, i64::MAX)
}

fn plan_with_limit(
    mut cands: Vec<Candidate>,
    params: &Params,
    ctx: &Context,
    slots: i64,
    limit: i64,
) -> (Vec<Candidate>, Numbers) {
    let slots = slots.max(0);
    let passed = ranked_prefix(&mut cands, by_rank);
    let chosen = distinct(passed.iter(), slots);
    // Only the occupied slots' cash is pooled.
    let pool = i128::from(slot_cash(params, ctx)) * chosen.len() as i128;
    let pool = pool.min(i128::from(limit)) as i64;
    let sized = water_fill(&chosen, pool);
    let mut picked = BTreeMap::new();
    for (c, qty) in chosen.iter().zip(sized) {
        let bound = if c.numbers.get("limit_remaining").and_then(Value::as_i64) == Some(qty) {
            "buy limit"
        } else if qty == session_qty_cap(c) {
            "expected session sales"
        } else if qty > c.qty {
            "plan cash"
        } else {
            "cash"
        };
        let mut order = resize(c, qty, bound, params);
        order.selected = order.passed;
        picked.insert(c.item_id, order);
    }
    for c in passed.iter_mut() {
        if let Some(order) = picked.remove(&c.item_id) {
            *c = order;
        } else {
            c.selected = false;
        }
    }
    let meta = plan_meta(passed, slots, ctx, None);
    (cands, meta)
}

/// A second list of fast offers at the full remaining allowance or wallet cap.
/// This leaves the funded plan, including any overlapping offers, unchanged.
pub fn volume_flips(
    cands: &[Candidate],
    params: &Params,
    ctx: &Context,
    rows: i64,
) -> Vec<Numbers> {
    let budget = ctx.liquid.max(0);
    let mut flips = Vec::new();
    for c in cands {
        let n = &c.numbers;
        let Some(bid) = c.bid.filter(|&b| b > 0) else {
            continue;
        };
        let Some(profit) = c.unit_profit else {
            continue;
        };
        let Some(remaining) = n.get("limit_remaining").and_then(Value::as_i64) else {
            continue;
        };
        if !n.get("volume_flip_ok").is_some_and(|v| v == 1 || v == true) {
            continue;
        }
        let max_buy = remaining.min(budget / bid);
        let need =
            (params.volume_flip_turnover * max_buy as f64).max(params.volume_flip_min_units_h);
        let volume = |key| n.get(key).and_then(Value::as_f64).unwrap_or(0.0);
        let buy_vol = volume("hourly_buy_vol");
        let sell_vol = volume("hourly_sell_vol");
        if max_buy < 1
            || buy_vol.min(sell_vol) < need
            || (profit as f64) < params.volume_flip_min_margin * bid as f64
        {
            continue;
        }
        let Ok(sized) = size_numbers(c, max_buy, params) else {
            continue;
        };
        if sized["session_profit"].as_i64().unwrap() <= 0 {
            continue;
        }
        flips.push(numbers! {
            "item_id": c.item_id,
            "name": c.name,
            "bid": bid,
            "ask": c.ask,
            "unit_profit": profit,
            "max_buy": max_buy,
            "quantity_bound": if max_buy == remaining { "buy limit" } else { "cash" },
            "cost": sized["capital_tied"],
            "quick_profit": sized["profit_if_filled"],
            "session_profit": sized["session_profit"],
            "sold": sized["expected_sold_units"],
            "ep": sized["session_profit"],
            "roi": profit as f64 / bid as f64,
            "buy_time_h": sized["buy_time_h"],
            "sell_time_h": sized["sell_time_h"],
            "cycle_h": sized["cycle_h"],
            "hourly_buy_vol": buy_vol,
            "hourly_sell_vol": sell_vol,
            "buy_limit": n.get("buy_limit"),
            "limit_remaining": remaining,
            "flags": c.flags,
            "in_plan": c.selected,
            "quote_join": n.get("quote_join").and_then(Value::as_i64).unwrap_or(0),
        });
    }
    flips.sort_by_key(|r| {
        (
            std::cmp::Reverse(r["quick_profit"].as_i64()),
            r["item_id"].as_i64(),
        )
    });
    flips.truncate(rows.max(0) as usize);
    flips
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn offer(id: i64, bid: i64, limit: i64) -> Candidate {
        Candidate {
            item_id: id,
            bid: Some(bid),
            ask: Some(bid + 103),
            unit_profit: Some(100),
            qty: 100,
            passed: true,
            ep: 100.0,
            numbers: numbers! {
                "limit_remaining": limit,
                "E_buy": 1e6,
                "E_sell": 1e6,
                "touch_rate_buy": 5000,
                "touch_rate_sell": 5000,
            },
            ..Candidate::default()
        }
    }

    #[test]
    fn cashback_and_distinct_family_namespaces() {
        let p = Params::default();
        let ctx = Context {
            liquid: 900_000,
            slots: Some(3),
            ..Context::default()
        };
        let grouped = |id| Candidate {
            buy_limit_group: Some(3),
            ..offer(id, 1000, 50)
        };
        let orders = [
            grouped(2),
            grouped(1),
            offer(3, 1000, 1000),
            offer(4, 7, 1_000_000),
        ];
        let (ranked, meta) = plan(&orders, &p, &ctx, 3);
        let selected: Vec<_> = ranked
            .iter()
            .filter(|c| c.selected)
            .map(|c| (c.item_id, c.qty))
            .collect();
        assert_eq!(selected, [(1, 50), (3, 425), (4, 425_000 / 7)]);
        assert_eq!(meta["plan_selected"], 3);
    }

    proptest! {
        #[test]
        fn respects_the_wallet_limits_and_whole_unit_rounding(
            wallet in 0i64..=5_000_000_000,
            orders in prop::collection::vec((1i64..=1_000_000, 1i64..=5_000_000), 1..=8),
        ) {
            let orders: Vec<_> = orders.iter().enumerate()
                .map(|(i, &(bid, limit))| offer(i as i64, bid, limit))
                .collect();
            let quantities = water_fill(&orders, wallet);
            let mut spent = 0;
            let mut uncapped = Vec::new();
            for (order, qty) in orders.iter().zip(quantities) {
                let cap = limit(order).min(session_qty_cap(order));
                prop_assert!((0..=cap).contains(&qty));
                let bid = order.bid.unwrap();
                spent += bid * qty;
                if qty < cap { uncapped.push((qty, bid)); }
            }
            prop_assert!(spent <= wallet);
            if let Some(max_share) = uncapped.iter().map(|(qty, bid)| (qty + 1) * bid).min() {
                prop_assert!(uncapped.iter().all(|(qty, bid)| qty * bid <= max_share));
            }
            let ctx = Context { liquid: wallet, slots: Some(orders.len() as i64), ..Context::default() };
            let (ranked, meta) = plan(&orders, &Params::default(), &ctx, orders.len() as i64);
            let reserved: i64 = ranked.iter().filter(|c| c.selected).map(|c| c.capital_tied).sum();
            prop_assert!(reserved <= wallet);
            prop_assert_eq!(meta["plan_capital"].as_i64(), Some(reserved));
        }
    }
}
