//! Cash-funded standing bids scored on the item's own prior nights. A known
//! hour without a row is quiet. Unknown hours contribute no evidence.

use crate::estimates::{numbers, product};
use crate::features::{HOUR, mad_sigma, two_sided};
use crate::filters;
use crate::max_order::{plan_meta, ranked_prefix, selection_key, slot_cash};
use crate::model::{Bucket, Candidate, Context, Gp, ItemData, Numbers, Params};
use crate::overnight::{execution_schedule, window_hours};
use crate::pynum::{fsum, median, round, sum};
use crate::score::{DAY, exposure};
use crate::tax::{net_proceeds, off_round_ask};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

pub const UNITS_PER_CAPTURE: i64 = 5;
pub const SCORE_CAPTURE: f64 = 1.0 / UNITS_PER_CAPTURE as f64;
pub const LIMIT_WINDOW: i64 = 4 * HOUR;
pub const EVENING_HOURS: i64 = 4;
pub const TRAIL_DAYS: i64 = 7;
pub const MIN_TURNOVER_SHARE: f64 = 0.5;
pub const MIN_TWO_SIDED: f64 = 0.5;
pub const MIN_KNOWN_HOURS: i64 = 24;
pub const MAX_Z: f64 = 3.0;
pub const MAX_VOLUME_SPIKE: f64 = 3.0;
pub const MIN_NIGHTS: i64 = 7;
pub const EXIT_KNOWN_SHARE: f64 = 0.8;
pub const NO_EXIT_MARK: f64 = 0.05;

type Hourly = BTreeMap<i64, Bucket>;
pub type Night = (i64, Vec<i64>, Vec<i64>);

pub fn net(price: f64, exempt: bool) -> i64 {
    net_proceeds(price.floor() as i64, exempt)
}

fn evening<'a>(by_ts: &'a Hourly, known: &BTreeSet<i64>, t: i64) -> Vec<&'a Bucket> {
    (1..=EVENING_HOURS)
        .rev()
        .map(|k| t - k * HOUR)
        .filter(|h| known.contains(h))
        .filter_map(|h| by_ts.get(&h))
        .collect()
}

/// Maximum units before the exclusive deadline. The occupied part of an
/// existing allowance can start its next window only after release.
pub fn horizon_limit_qty(
    limit: i64,
    used: i64,
    now: i64,
    buy_end: i64,
    reset_at: Option<i64>,
) -> i64 {
    let limit = limit.max(0);
    let occupied = used.clamp(0, limit);
    let release = reset_at.unwrap_or_else(|| now.saturating_add(LIMIT_WINDOW));
    let windows = |start: i64| {
        let seconds = (i128::from(buy_end) - i128::from(start.max(now))).max(0);
        let window = i128::from(LIMIT_WINDOW);
        (seconds + window - 1) / window
    };
    let capacity =
        i128::from(limit - occupied) * windows(now) + i128::from(occupied) * windows(release);
    // Capacity is an upper bound on the i64 quantities the user can fund.
    i64::try_from(capacity).unwrap_or(i64::MAX)
}

/// Count captures only while the order can accept them. When a prior limit
/// window has an uncertain start, charge each fill for four hours from the
/// bucket end. In a fresh window the first fill starts the timer, with its
/// ambiguous expiry hour excluded.
pub fn night_bought(
    by_ts: &Hourly,
    buy_hours: &[i64],
    bid: i64,
    qty: i64,
    limit: i64,
    used: i64,
    reset_at: i64,
) -> i64 {
    let mut occupied = used.max(0).min(limit);
    let mut pending = VecDeque::<(i64, i64)>::new();
    let mut outstanding = 0;
    let mut available = limit;
    let mut earliest_reset: Option<i64> = None;
    let mut carry = 0.0;
    let mut bought = 0;
    for &h in buy_hours {
        if h >= reset_at {
            occupied = 0;
        }
        while pending.front().is_some_and(|(expiry, _)| *expiry <= h) {
            outstanding -= pending.pop_front().unwrap().1;
        }
        let uncertain = occupied > 0 || !pending.is_empty();
        if uncertain {
            available = limit - occupied - outstanding;
        } else if earliest_reset.is_none_or(|t| h >= t + HOUR) {
            available = limit;
            earliest_reset = None;
        } else if earliest_reset.is_some_and(|t| h >= t) {
            carry = 0.0;
            continue;
        }
        let Some(row) = by_ts.get(&h) else { continue };
        if available <= 0 || row.avg_low.is_none_or(|p| p > bid as f64) {
            continue;
        }
        let supply = carry + row.low_vol;
        let captures = (supply / UNITS_PER_CAPTURE as f64).floor() as i64;
        carry = supply.rem_euclid(UNITS_PER_CAPTURE as f64);
        let fill = available.min(captures).min(qty - bought);
        if fill <= 0 {
            continue;
        }
        bought += fill;
        if bought >= qty {
            break;
        }
        if fill == available {
            carry = 0.0;
        }
        if uncertain {
            pending.push_back((h + HOUR + LIMIT_WINDOW, fill));
            outstanding += fill;
        } else {
            earliest_reset.get_or_insert(h + LIMIT_WINDOW);
            available -= fill;
        }
    }
    bought
}

#[expect(
    clippy::too_many_arguments,
    reason = "matches the replay's public night_pnl signature"
)]
pub fn night_pnl(
    by_ts: &Hourly,
    exempt: bool,
    t: i64,
    buy_hours: &[i64],
    exit_hours: &[i64],
    known: &BTreeSet<i64>,
    depth: f64,
    limit: i64,
    qty: i64,
    used: i64,
    reset_after: i64,
) -> Option<(f64, bool)> {
    let lows: Vec<_> = evening(by_ts, known, t.div_euclid(HOUR) * HOUR)
        .iter()
        .filter_map(|b| b.avg_low)
        .collect();
    if lows.is_empty() {
        return None;
    }
    let bid = (median(&lows) * (1.0 - depth)).floor() as i64;
    if bid < 1 {
        return None;
    }
    let bought = night_bought(by_ts, buy_hours, bid, qty, limit, used, t + reset_after);
    if bought <= 0 {
        return Some((0.0, false));
    }

    let rows: Vec<_> = exit_hours
        .iter()
        .filter(|h| known.contains(h))
        .filter_map(|h| by_ts.get(h))
        .collect();
    let highs: Vec<_> = rows.iter().filter_map(|b| b.avg_high).collect();
    let sold = if highs.is_empty() {
        0
    } else {
        bought.min((SCORE_CAPTURE * sum(rows.iter().map(|b| b.high_vol))).floor() as i64)
    };
    let mut pnl = if sold == 0 {
        0
    } else {
        i128::from(sold) * i128::from(net(median(&highs), exempt) - bid)
    };
    let rest = bought - sold;
    if rest != 0 {
        let low_vol = sum(rows
            .iter()
            .filter(|b| b.avg_low.is_some())
            .map(|b| b.low_vol));
        if low_vol == 0.0 {
            // The study marks the entire lot at a loss when a remainder lacks a price.
            return Some((-NO_EXIT_MARK * bought as f64 * bid as f64, true));
        }
        let dump = sum(rows.iter().filter_map(|b| Some(b.avg_low? * b.low_vol))) / low_vol;
        pnl += i128::from(rest) * i128::from(net(dump, exempt) - bid);
    }
    Some((pnl as f64, true))
}

/// Only placements with full buy coverage, enough sell coverage and a completed
/// exit by the decision time are suitable for the backtest.
pub fn usable_nights(
    decision_at: i64,
    params: &Params,
    tz: &str,
    known: &BTreeSet<i64>,
) -> Vec<Night> {
    let mut out = Vec::new();
    for d in 1..=params.comparable_days {
        let t = decision_at - d * DAY;
        let Ok(schedule) = execution_schedule(
            t,
            params.horizon_h,
            params.play_start_h,
            params.play_end_h,
            tz,
        ) else {
            continue;
        };
        if schedule.sell_end_at > decision_at {
            continue;
        }
        let buy = window_hours(t, params.horizon_h);
        let sell = window_hours(
            schedule.sell_start_at,
            (schedule.sell_end_at - schedule.sell_start_at) as f64 / HOUR as f64,
        );
        if buy.is_empty() || sell.is_empty() {
            continue;
        }
        let covered = sell.iter().filter(|h| known.contains(h)).count();
        if buy.iter().all(|h| known.contains(h))
            && covered as f64 >= EXIT_KNOWN_SHARE * sell.len() as f64
        {
            out.push((t, buy, sell));
        }
    }
    out
}

/// Score a fresh bid or the units left in an already funded order.
pub fn evaluate(
    item: &ItemData,
    params: &Params,
    ctx: &Context,
    standing_qty: Option<i64>,
) -> Candidate {
    let mut c = Candidate {
        item_id: item.item_id,
        name: item.name.clone(),
        buy_limit_group: item.buy_limit_group,
        ..Candidate::default()
    };
    match evaluate_order(item, params, ctx, standing_qty, &mut c) {
        Ok(()) => c.passed = true,
        Err(reason) => c.reasons.push(reason),
    }
    c
}

fn evaluate_order(
    item: &ItemData,
    params: &Params,
    ctx: &Context,
    standing_qty: Option<i64>,
    c: &mut Candidate,
) -> Result<(), String> {
    let n = &mut c.numbers;
    if let Some(reason) = exposure(item, params, n) {
        return Err(reason);
    }
    let limit = item
        .buy_limit
        .ok_or("buy limit unknown; cannot size an overnight slot")?;
    let t0 = ctx.now.div_euclid(HOUR) * HOUR;
    let by_ts: Hourly = item.baseline.iter().map(|&b| (b.ts, b)).collect();
    let inferred;
    let known = if let Some(hours) = &item.baseline_ts {
        hours
    } else {
        inferred = by_ts.keys().copied().collect();
        &inferred
    };
    let recent = evening(&by_ts, known, t0);
    let lows: Vec<_> = recent.iter().filter_map(|b| b.avg_low).collect();
    let highs: Vec<_> = recent.iter().filter_map(|b| b.avg_high).collect();
    let trail: Vec<_> = (1..=TRAIL_DAYS * 24)
        .rev()
        .map(|k| t0 - k * HOUR)
        .filter(|h| known.contains(h))
        .collect();
    let rows: Vec<_> = trail.iter().filter_map(|h| by_ts.get(h)).collect();
    let traded = sum(rows
        .iter()
        .map(|b| b.avg_low.unwrap_or(0.0) * b.low_vol + b.avg_high.unwrap_or(0.0) * b.high_vol));
    let hours = trail.len().max(1) as f64;
    let gp_per_day = traded / (hours / 24.0);
    let mids: Vec<_> = rows
        .iter()
        .filter(|b| two_sided(b))
        .map(|b| (b.avg_low.unwrap() + b.avg_high.unwrap()) / 2.0)
        .collect();
    let two_sided_share = mids.len() as f64 / hours;
    let slot = slot_cash(params, ctx);
    n.extend(numbers! {
        "max_order": 1, "overnight_rule": 1,
        "depth": params.overnight_depth, "evening_hours": lows.len().min(highs.len()),
        "gp_per_day_7d": gp_per_day, "two_sided_share_7d": two_sided_share,
        "known_hours_7d": trail.len(), "cash_per_slot": slot, "buy_limit": limit,
        "hourly_buy_vol": sum(rows.iter().map(|b| b.low_vol)) / hours,
        "hourly_sell_vol": sum(rows.iter().map(|b| b.high_vol)) / hours,
    });
    if lows.len().min(highs.len()) < 2 {
        return Err("fewer than 2 of the last 4 hours with trades on each side".into());
    }
    if trail.len() < MIN_KNOWN_HOURS as usize {
        return Err("under 24 known hours in the last 7 days".into());
    }
    if gp_per_day < MIN_TURNOVER_SHARE * ctx.bankroll.max(0) as f64 {
        return Err("trades under half your bankroll per day (7-day average)".into());
    }
    if two_sided_share < MIN_TWO_SIDED {
        return Err("both sides traded in under half of the last 7 days' hours".into());
    }

    let (low, high) = (median(&lows), median(&highs));
    let bid = (low * (1.0 - params.overnight_depth)).floor() as i64;
    let ask = off_round_ask(round(high) - 1, item.exempt);
    let profit = net_proceeds(ask, item.exempt) - bid;
    n.extend(numbers! {
        "evening_low": low, "evening_high": high, "bid": bid, "ask": ask, "unit_profit": profit,
    });
    c.bid = Some(bid);
    c.ask = Some(ask);
    c.unit_profit = Some(profit);
    if bid < 1 {
        return Err("evening instant-sell price too low to bid below".into());
    }
    if let Some(reason) = filters::unit_profit_floor(profit, params.min_unit_profit) {
        return Err(reason);
    }
    let z = ((low + high) / 2.0 - median(&mids)) / mad_sigma(&mids).max(1.0);
    n.insert("z_7d".into(), z.into());
    if z.abs() > MAX_Z {
        return Err(format!(
            "price anomaly (z = {z:.1} against 7 days > {MAX_Z})"
        ));
    }

    let mut same_hours = Vec::new();
    for d in 1..=TRAIL_DAYS {
        let prior = t0 - d * DAY;
        if (1..=EVENING_HOURS).all(|k| known.contains(&(prior - k * HOUR))) {
            same_hours.push(sum(evening(&by_ts, known, prior)
                .iter()
                .map(|b| b.low_vol + b.high_vol)));
        }
    }
    if !same_hours.is_empty() {
        let base = median(&same_hours);
        if base > 0.0 {
            let spike = sum(recent.iter().map(|b| b.low_vol + b.high_vol)) / base;
            n.insert("volume_spike".into(), spike.into());
            if spike > MAX_VOLUME_SPIKE {
                return Err(format!("volume spike ({spike:.1}x the same hours > 3x)"));
            }
        }
    }

    let remaining = (limit - item.limit_used.max(0)).max(0);
    let schedule = execution_schedule(
        ctx.now,
        params.horizon_h,
        params.play_start_h,
        params.play_end_h,
        &ctx.display_tz,
    )?;
    let capacity = horizon_limit_qty(
        limit,
        item.limit_used,
        ctx.now,
        schedule.buy_end_at,
        item.limit_reset_at,
    );
    let cash_qty = slot / bid;
    let qty = capacity.min(standing_qty.unwrap_or(cash_qty));
    let bound = if qty == capacity {
        "buy limit"
    } else if standing_qty.is_some() {
        "standing order"
    } else {
        "cash"
    };
    let capital = Gp::try_from(bid)?
        .cost(qty)
        .ok_or("order exceeds the GP range")?
        .get();
    let profit_if_filled = product(qty, profit).ok_or("profit exceeds the GP range")?;
    let sell_hours = (schedule.sell_end_at - schedule.sell_start_at) as f64 / HOUR as f64;
    n.extend(numbers! {
        "horizon_limit_qty": capacity,
        "limit_reset_at": item.limit_reset_at,
        "limit_remaining": remaining,
        "cash_qty_cap": cash_qty,
        "offer_qty": qty,
        "quantity_bound": bound,
        "capital_tied": capital,
        "profit_if_filled": profit_if_filled,
        "roi": profit as f64 / bid as f64,
        "capture": SCORE_CAPTURE,
        "buy_end_at": schedule.buy_end_at,
        "sell_start_at": schedule.sell_start_at,
        "sell_end_at": schedule.sell_end_at,
        "schedule_tz": ctx.display_tz,
        "hold_h": schedule.hold_h(),
        "buy_time_h": (schedule.buy_end_at - ctx.now) as f64 / HOUR as f64,
        "exit_window_h": sell_hours,
        "sell_time_h": sell_hours,
        "cycle_h": schedule.hold_h(),
        "penalty": 0, "plan_min_ep": 0,
    });
    if qty < 1 {
        return Err(if capacity == 0 {
            "buy limit used up for this window"
        } else {
            "one unit costs more than one slot's share of cash"
        }
        .into());
    }

    let nights = usable_nights(ctx.now, params, &ctx.display_tz, known);
    let reset_after = item.limit_reset_at.map_or(LIMIT_WINDOW, |t| t - ctx.now);
    let outcomes: Vec<_> = nights
        .iter()
        .filter_map(|(t, buy, sell)| {
            night_pnl(
                &by_ts,
                item.exempt,
                *t,
                buy,
                sell,
                known,
                params.overnight_depth,
                limit,
                qty,
                item.limit_used,
                reset_after,
            )
        })
        .collect();
    let count = outcomes.len();
    n.extend(numbers! { "usable_nights": nights.len(), "nights_used": count });
    if count < MIN_NIGHTS as usize {
        return Err(format!(
            "too few backtest nights ({count} of {MIN_NIGHTS} needed)"
        ));
    }
    // Remove the single best night so one spike cannot carry the rank.
    let pnls = outcomes.iter().map(|&(p, _)| p);
    let best = pnls.clone().reduce(f64::max).unwrap();
    let score = (fsum(pnls) - best) / (count - 1) as f64;
    let fills = outcomes.iter().filter(|(_, filled)| *filled).count();
    n.extend(numbers! {
        "score": score, "rank_ep": score, "ep": score, "fill_frequency": fills as f64 / count as f64,
    });
    c.ep = score;
    if score <= 0.0 {
        return Err("trailing simulated profit per night is not positive".into());
    }
    c.flags.push("trailing backtest, not a forecast".into());
    c.qty = qty;
    c.capital_tied = capital;
    c.ep_per_capital = score / capital as f64;
    c.t_roundtrip_h = Some(schedule.hold_h());
    Ok(())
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
    mut cands: Vec<Candidate>,
    params: &Params,
    ctx: &Context,
    slots: i64,
) -> (Vec<Candidate>, Numbers) {
    let slots = slots.max(0);
    let ranked = ranked_prefix(&mut cands, |a, b| {
        b.ep.total_cmp(&a.ep).then(a.item_id.cmp(&b.item_id))
    });
    let mut taken = BTreeSet::new();
    for c in ranked.iter_mut() {
        c.selected = taken.len() < slots as usize
            && c.qty > 0
            && c.ep > 0.0
            && taken.insert(selection_key(c));
    }
    let meta = plan_meta(ranked, slots, ctx, Some(slot_cash(params, ctx)));
    (cands, meta)
}
