//! Session quotes, evidence gates, and expected profit per occupied slot.
//! Keep the ranking quote, the forward forecast and the displayed price distinct.

use crate::estimates::{float_value, numbers};
use crate::features::{self, BUCKET_5M, HOUR};
use crate::fill::{
    TOUCH_CAPTURE, crossing_volume, flow_blend, future_weight, touch_volume, window_weight,
};
use crate::model::{Bucket, Candidate, Context, ItemData, Numbers, Params, UpdateWindow};
use crate::pynum::{grouped, median, round, sum};
use crate::tax::{off_round_ask, tax, unit_profit};
use crate::{filters, max_order, overnight_rule, positions, risk};
use jiff::{Timestamp, ToSpan, civil::Time, tz::TimeZoneDatabase};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

pub const DAY: i64 = 86_400;
pub const STALE_SPREAD_SHARE: f64 = 0.10;
pub const JOIN_TICK_BP: i64 = 10;
pub const JOIN_MIN_UNIT_PROFIT: i64 = 1;
pub const PINNED_SHARE: (usize, usize) = (9, 10);
pub const PINNED_MIN_BUCKETS: usize = 6;

/// Display policies for callers comparing alternative flags or quote rounding.
/// None delegates to the original policy. These never change the rank quote.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EvaluationOptions {
    pub seller_flags: Option<Vec<String>>,
    pub edge_flags: Option<Vec<String>>,
    pub shown_ask: Option<i64>,
}

pub fn session_quotes(recent: &[Bucket]) -> Option<(f64, f64, i64, i64)> {
    let lows = features::lows(recent);
    let highs = features::highs(recent);
    if lows.is_empty() || highs.is_empty() {
        return None;
    }
    let med_low = median(&lows);
    let med_high = median(&highs);
    Some((
        med_low,
        med_high,
        round(med_low).checked_add(1)?,
        round(med_high).checked_sub(1)?,
    ))
}

/// Test overlap against local wall-clock occurrences, including the weeks on
/// both sides of this one for intervals spanning midnight or a week boundary.
pub fn in_update_window(now: i64, hold_h: f64, window: &UpdateWindow) -> bool {
    let Ok(zone) = TimeZoneDatabase::bundled().get(&window.tz) else {
        return false;
    };
    let Ok(instant) = Timestamp::from_second(now) else {
        return false;
    };
    let local = instant.to_zoned(zone.clone()).date();
    let Some((hh, mm)) = window.start.split_once(':') else {
        return false;
    };
    let (Ok(hh), Ok(mm)) = (hh.parse::<i8>(), mm.parse::<i8>()) else {
        return false;
    };
    let Ok(clock) = Time::new(hh, mm, 0, 0) else {
        return false;
    };
    let offset = window.weekday - i64::from(local.weekday().to_monday_zero_offset());
    let end = now as f64 + hold_h * HOUR as f64;
    (-1..=1).any(|week| {
        let Ok(day) = local.checked_add((offset + week * 7).days()) else {
            return false;
        };
        let Ok(start) = zone.to_timestamp(day.to_datetime(clock)) else {
            return false;
        };
        let start = start.as_second() as f64;
        start < end && (now as f64) < start + window.duration_h * HOUR as f64
    })
}

/// The newest traded instant-sell and the last three instant-buys set the live
/// quote. Keep the older medians for the rank unless the exit has gone stale.
pub fn fresh_quote(
    item: &ItemData,
    med_low: f64,
    med_high: f64,
    mut bid: i64,
    mut ask: i64,
    now: Option<i64>,
) -> (i64, i64, Numbers) {
    let now = now.unwrap_or_else(|| item.recent_ts.iter().max().copied().unwrap_or(0) + BUCKET_5M);
    let newest = item
        .recent_ts
        .iter()
        .copied()
        .filter(|t| t + BUCKET_5M <= now)
        .max()
        .unwrap_or(0);
    let highs = positions::recent_prices(&item.recent, "sell", now, newest - 2 * BUCKET_5M);
    let newest_low = item
        .recent
        .iter()
        .rev()
        .filter(|b| b.avg_low.is_some() && b.low_vol > 0.0 && b.ts <= newest)
        .max_by_key(|b| b.ts)
        .and_then(|b| b.avg_low);
    let mut fresh = numbers! {
        "rank_bid": bid,
        "rank_ask": ask,
        "newest_low": newest_low,
        "recent_exit_observations": highs.len(),
    };
    if let Some(low) = newest_low {
        bid = round(low).saturating_add(1);
    }
    if !highs.is_empty() {
        let high = median(&highs);
        fresh.insert("recent_high_15m".into(), high.into());
        let next_ask = round(high) - 1;
        if med_high > med_low && ask as f64 - high > STALE_SPREAD_SHARE * (med_high - med_low) {
            fresh.insert("rank_ask".into(), next_ask.into());
        }
        ask = next_ask;
    }
    (bid, ask, fresh)
}

pub fn supported_exit(median_high: Option<f64>, observations: i64, joined: bool) -> Option<i64> {
    if observations < positions::MIN_OBSERVATIONS {
        return None;
    }
    let high = median_high?;
    Some(if joined {
        round(high)
    } else {
        (high.floor() as i64 - 1).max(1)
    })
}

/// With a 90% threshold there can be only one qualifying price per side.
pub fn pinned(recent: &[Bucket]) -> bool {
    let (num, den) = PINNED_SHARE;
    [features::lows(recent), features::highs(recent)]
        .iter()
        .any(|prices| {
            prices.len() >= PINNED_MIN_BUCKETS
                && prices.iter().any(|price| {
                    price.fract() == 0.0
                        && den * prices.iter().filter(|p| *p == price).count() >= num * prices.len()
                })
        })
}

pub fn join_quote(
    item: &ItemData,
    params: &Params,
    fresh: &Numbers,
    bid: i64,
    profit: i64,
) -> Option<(i64, i64)> {
    let low = fresh.get("newest_low")?.as_f64()?;
    let high = fresh.get("recent_high_15m")?.as_f64()?;
    if i128::from(bid) * i128::from(JOIN_TICK_BP) > 10_000
        || (profit >= params.min_unit_profit
            && profit as f64 >= params.min_margin_fraction * bid as f64)
    {
        return None;
    }
    let join_bid = round(low);
    let join_ask = round(high);
    if join_ask <= join_bid
        || unit_profit(join_bid, join_ask, item.exempt) <= profit
        || pinned(&item.recent)
    {
        return None;
    }
    Some((join_bid, join_ask))
}

pub(crate) fn exposure(item: &ItemData, params: &Params, nums: &mut Numbers) -> Option<String> {
    if item.members && !params.members {
        return Some("members-only item (free-to-play account)".into());
    }
    if let Some(reason) = filters::resale_supported(item.item_id) {
        return Some(reason);
    }
    let scope = if item.buy_limit_group.is_some() {
        "shared buy-limit family"
    } else {
        "item"
    };
    if item.active_buy {
        return Some(format!("buy already active for this {scope}"));
    }
    if item.held_inventory {
        nums.insert("held_inventory".into(), 1.into());
        return Some(format!(
            "inventory already recorded or observed for this {scope}"
        ));
    }
    None
}

pub type RecentStage = (Vec<String>, Option<i64>, Option<i64>, Option<i64>);

pub fn recent_stage(
    item: &ItemData,
    params: &Params,
    nums: &mut Numbers,
    flags: Option<&mut Vec<String>>,
    now: Option<i64>,
) -> RecentStage {
    recent_with_options(
        item,
        params,
        nums,
        flags,
        now,
        &EvaluationOptions::default(),
    )
}

fn recent_with_options(
    item: &ItemData,
    params: &Params,
    nums: &mut Numbers,
    mut flags: Option<&mut Vec<String>>,
    now: Option<i64>,
    options: &EvaluationOptions,
) -> RecentStage {
    if let Some(reason) = exposure(item, params, nums) {
        return (vec![reason], None, None, None);
    }
    if item.buy_limit.is_none() {
        let reason = if item.buy_limit_group.is_some() {
            "shared buy limit unavailable or inconsistent"
        } else {
            "buy limit unknown; cannot size a maximum order"
        };
        return (vec![reason.into()], None, None, None);
    }
    let k = item.recent_ts.len() as i64;
    let n_ok = features::persistent_count(&item.recent_ts, &item.recent, item.exempt);
    nums.extend(numbers! {
        "K": k,
        "persistent_share": if k > 0 { n_ok as f64 / k as f64 } else { 0.0 },
    });
    if n_ok > 0
        && let Some(flags) = flags.as_deref_mut()
    {
        flags.extend(filters::persistence(n_ok, k, params));
    }
    let mut reasons: Vec<_> = [
        filters::recent_coverage(&item.recent_ts),
        filters::persistence_gate(n_ok, k, params),
    ]
    .into_iter()
    .flatten()
    .collect();
    let Some((low, high, bid, ask)) = session_quotes(&item.recent) else {
        reasons.push(filters::NO_QUOTES.into());
        return (reasons, None, None, None);
    };
    let (bid, ask, fresh) = fresh_quote(item, low, high, bid, ask, now);
    let joined = join_quote(
        item,
        params,
        &fresh,
        bid,
        unit_profit(bid, ask, item.exempt),
    );
    let (bid, ask) = joined.unwrap_or((bid, ask));
    let profit = unit_profit(bid, ask, item.exempt);
    let floor = if joined.is_some() {
        JOIN_MIN_UNIT_PROFIT
    } else {
        params.min_unit_profit
    };
    let exit = supported_exit(
        fresh.get("recent_high_15m").and_then(Value::as_f64),
        fresh["recent_exit_observations"].as_i64().unwrap(),
        joined.is_some(),
    );
    nums.extend(fresh);
    nums.extend(numbers! {
        "med_low": low, "med_high": high, "bid": bid, "ask": ask,
        "tax_on_ask": tax(ask, item.exempt), "unit_profit": profit,
        "min_unit_profit": floor, "quote_join": i64::from(joined.is_some()),
    });
    reasons.extend(filters::quotes(bid, ask, profit, floor));
    if let Some(flags) = flags {
        if let Some(custom) = &options.seller_flags {
            flags.extend_from_slice(custom);
        } else {
            flags.extend(filters::sellers_dominated(&item.recent));
        }
        if let Some(custom) = &options.edge_flags {
            flags.extend_from_slice(custom);
        } else {
            flags.extend(filters::edge_under_move(&item.recent, bid, profit));
        }
    }
    if let Some(recent_ask) = exit {
        let margin = unit_profit(bid, ask.min(recent_ask), item.exempt);
        nums.insert("margin_now".into(), margin.into());
        if profit >= floor && margin < floor {
            reasons.push("recent sell prices no longer support the quoted profit".into());
        }
    } else if reasons.is_empty() {
        reasons.push(
            "too little recent sell evidence (need 2 observations in the last 15 minutes)".into(),
        );
    }
    (reasons, Some(bid), Some(ask), Some(profit))
}

pub fn prefilter(item: &ItemData, params: &Params, now: Option<i64>) -> bool {
    recent_stage(item, params, &mut Numbers::new(), None, now)
        .0
        .is_empty()
}

fn observed_hours(item: &ItemData, now: i64) -> BTreeSet<i64> {
    let Some(first) = item.baseline.first() else {
        return BTreeSet::new();
    };
    let closed = |ts: &i64| first.ts <= *ts && *ts <= now - HOUR;
    match &item.baseline_ts {
        Some(known) => known.iter().copied().filter(closed).collect(),
        None => item.baseline.iter().map(|b| b.ts).filter(closed).collect(),
    }
}

pub fn baseline_stage(
    item: &ItemData,
    params: &Params,
    ctx: &Context,
    nums: &mut Numbers,
    flags: Option<&mut Vec<String>>,
) -> (Vec<String>, f64) {
    compare_baseline(
        item,
        params,
        ctx,
        nums,
        flags,
        &observed_hours(item, ctx.now),
    )
}

fn compare_baseline(
    item: &ItemData,
    params: &Params,
    ctx: &Context,
    nums: &mut Numbers,
    flags: Option<&mut Vec<String>>,
    known: &BTreeSet<i64>,
) -> (Vec<String>, f64) {
    let base = &item.baseline;
    let days = base
        .first()
        .map_or(0.0, |b| (ctx.now - b.ts) as f64 / DAY as f64);
    nums.insert("history_days".into(), days.into());
    if let Some(reason) = filters::history(days, params) {
        return (vec![reason], 0.0);
    }
    let (Some(first), Some(last)) = (base.first(), base.last()) else {
        return (vec![filters::NO_BASELINE_MIDS.into()], 0.0);
    };
    let observed = known.len() as i64;
    let expected = (ctx.now - first.ts).div_euclid(HOUR).max(1);
    let feed_age = known
        .last()
        .map_or(f64::INFINITY, |t| (ctx.now - t) as f64 / HOUR as f64);
    let price_age = (ctx.now - last.ts) as f64 / HOUR as f64;
    let age = feed_age.max(price_age);
    nums.extend(numbers! {
        "baseline_hours_observed": observed,
        "baseline_hours_expected": expected,
        "baseline_coverage": observed as f64 / expected as f64,
        "baseline_age_h": float_value(age),
        "baseline_last_trade_age_h": price_age,
    });
    if let Some(reason) = filters::baseline_coverage(observed, expected, age) {
        return (vec![reason], 0.0);
    }

    let base_mids = features::mids(base);
    if base_mids.is_empty() {
        return (vec![filters::NO_BASELINE_MIDS.into()], 0.0);
    }
    let recent_mids = features::mids(&item.recent);
    let Some(recent_spread) = features::vw_spread(&item.recent).filter(|_| !recent_mids.is_empty())
    else {
        return (vec![filters::NO_QUOTES.into()], 0.0);
    };
    let recent_mid = median(&recent_mids);
    let base_mid = median(&base_mids);
    // Flat and crossed historical prices retain a one-tick floor.
    let sigma_mid = features::mad_sigma(&base_mids).max(1.0);
    let z = (recent_mid - base_mid).abs() / sigma_mid;
    let recent_vol = features::hourly_volume(&item.recent, item.recent_ts.len() as i64);
    let available = item.baseline_ts.is_some().then_some(known);
    let base_vol = features::median_hourly_volume(base, available);
    let vol_ratio = (base_vol > 0.0).then(|| recent_vol / base_vol);
    // statistics.median returns the original value for an odd number of
    // observations, and a float mean for an even number. Preserve JSON types.
    let hours = base.first().map_or(0, |first| {
        available.map_or_else(
            || {
                ((base.last().unwrap().ts - first.ts).div_euclid(HOUR) + 1).max(base.len() as i64)
                    as usize
            },
            |known| known.range(first.ts..).count(),
        )
    });
    let volume_number = if hours % 2 == 1 && base_vol.fract() == 0.0 {
        Value::from(base_vol as i64)
    } else {
        Value::from(base_vol)
    };
    let base_spread = median(&features::spreads(base)).max(1.0);
    let spread_ratio = recent_spread / base_spread;
    let (low, high) = features::log_returns(base);
    let sigma_low = (!low.is_empty()).then(|| features::mad_sigma(&low));
    let sigma_high = (!high.is_empty()).then(|| features::mad_sigma(&high));
    nums.extend(numbers! {
        "recent_mid": recent_mid, "base_mid": base_mid, "sigma_mid": sigma_mid, "z": z,
        "recent_hourly_vol": recent_vol, "base_hourly_vol": volume_number, "vol_ratio": vol_ratio,
        "recent_spread": recent_spread, "base_spread": base_spread, "spread_ratio": spread_ratio,
        "n_returns_low": low.len(), "n_returns_high": high.len(),
        "sigma_low": sigma_low, "sigma_high": sigma_high,
    });
    if let Some(flags) = flags {
        flags.extend(filters::price_anomaly(z, params));
        flags.extend(filters::volume_spike(vol_ratio, params));
        flags.extend(filters::spread_spike(spread_ratio, params));
    }
    let reason = filters::returns_count(low.len() as i64, high.len() as i64);
    (
        reason.into_iter().collect(),
        sigma_low.unwrap_or(0.0).max(sigma_high.unwrap_or(0.0)),
    )
}

struct SessionFlow {
    ratio: f64,
    crossing: (f64, f64),
    touch: (f64, f64),
}

fn session_flow(
    item: &ItemData,
    params: &Params,
    ctx: &Context,
    candidate: &mut Candidate,
    ask: i64,
    known: &BTreeSet<i64>,
) -> Result<SessionFlow, &'static str> {
    let bid = candidate.bid.unwrap();
    let shown = candidate.ask.unwrap();
    let n = &mut candidate.numbers;
    let available = item.baseline_ts.is_some().then_some(known);
    let (w, complete) = features::profile_with_coverage(&item.baseline, &ctx.display_tz, available);
    if !complete {
        candidate
            .flags
            .push("missing clock-hour observations use average baseline activity".into());
    }
    let (mut x_buy, mut x_sell) = crossing_volume(
        &item.recent,
        n["rank_bid"].as_i64().unwrap(),
        n["rank_ask"].as_i64().unwrap(),
    );
    let (mut touch_buy, mut touch_sell) = touch_volume(&item.recent, bid, ask);
    // The historical pace and dip label are measured at the displayed ask.
    let observed_sell = if shown == ask {
        touch_sell
    } else {
        touch_volume(&item.recent, bid, shown).1
    };
    n.extend(numbers! { "touch_buy": touch_buy, "touch_sell": observed_sell });
    n.extend(features::side_hourly_volumes(
        &item.recent,
        item.recent_ts.len() as i64,
    ));
    let future = future_weight(ctx.now, params.horizon_h, &w, &ctx.display_tz)?;
    let ratio = future / window_weight(&item.recent_ts, &w, &ctx.display_tz);
    let weight = params.trailing_flow_weight;
    if weight < 1.0 {
        let (usual_buy, usual_sell) =
            features::median_hourly_side_volumes(&item.baseline, available);
        let buy_scale = flow_blend(
            sum(item.recent.iter().map(|b| b.low_vol)) * ratio,
            usual_buy * 24.0 * future,
            weight,
        );
        let sell_scale = flow_blend(
            sum(item.recent.iter().map(|b| b.high_vol)) * ratio,
            usual_sell * 24.0 * future,
            weight,
        );
        x_buy *= buy_scale;
        x_sell *= sell_scale;
        touch_buy *= buy_scale;
        touch_sell *= sell_scale;
        n.extend(numbers! { "flow_scale_buy": buy_scale, "flow_scale_sell": sell_scale });
    }
    Ok(SessionFlow {
        ratio,
        crossing: (x_buy, x_sell),
        touch: (touch_buy, touch_sell),
    })
}

fn size_session(
    item: &ItemData,
    params: &Params,
    ctx: &Context,
    c: &mut Candidate,
    flow: SessionFlow,
) -> Result<(), String> {
    let (bid, profit) = (c.bid.unwrap(), c.unit_profit.unwrap());
    let n = &mut c.numbers;
    n.extend(max_order::slot_numbers(item, bid, params, ctx)?);
    let qty = n["q_slot"].as_i64().unwrap();
    let remaining = n["limit_remaining"].as_i64().unwrap();
    n.extend(numbers! {
        "offer_qty": qty,
        "quantity_bound": if qty == remaining { "buy limit" } else { "cash" },
    });
    let horizon = params.horizon_h;
    let schedule = max_order::handoff(
        ctx.now,
        horizon,
        params.reaction_minutes,
        &ctx.display_tz,
        params.bid_life_min,
    )
    .ok_or("no complete buy and sell windows fit the session and reaction time")?;
    let buy_phase = schedule["buy_phase"].as_f64().unwrap();
    let sell_phase = schedule["sell_phase"].as_f64().unwrap();
    let hold_h = schedule["hold_h"].as_f64().unwrap();
    n.extend(schedule);
    let (x_buy, x_sell) = flow.crossing;
    let crossing_number = |v: f64| {
        if params.trailing_flow_weight >= 1.0 && v.fract() == 0.0 {
            Value::from(v as i64)
        } else {
            Value::from(v)
        }
    };
    let (touch_buy, touch_sell) = flow.touch;
    let ratio = flow.ratio;
    let rank_buy = max_order::RANK_CAPTURE * (x_buy * ratio * buy_phase);
    let rank_sell = max_order::RANK_CAPTURE * (x_sell * ratio * sell_phase);
    let margin = profit as f64 / bid as f64;
    n.extend(numbers! {
        "horizon_h": horizon,
        "capture": TOUCH_CAPTURE[TOUCH_CAPTURE.len() - 1],
        "rank_capture": max_order::RANK_CAPTURE,
        "reaction_minutes": params.reaction_minutes,
        "roi": margin, "margin_fraction": margin,
        "xvol_buy": crossing_number(x_buy), "xvol_sell": crossing_number(x_sell), "tod_ratio": ratio,
        "E_buy_rank": rank_buy, "E_sell_rank": rank_sell,
        "E_buy": touch_buy * ratio * buy_phase,
        "E_sell": touch_sell * ratio * sell_phase,
        "touch_rate_buy": touch_buy * ratio / horizon,
        "touch_rate_sell": touch_sell * ratio / horizon,
        "beta": max_order::BETA, "alpha": max_order::ALPHA,
        "penalty": 0, "plan_min_ep": 0, "volume_flip_ok": 1,
    });
    n.extend(risk::exit_scenario(item, bid));
    if in_update_window(ctx.now, hold_h, &ctx.update_window) {
        c.flags.push(filters::FLAG_UPDATE_WINDOW.into());
    }
    let ranked = max_order::forecast(qty as f64, profit, rank_buy, rank_sell);
    n.insert("rank_ep".into(), ranked.ep.into());
    // Rejected rows keep their preliminary rank score for diagnostics.
    c.ep = ranked.ep;
    if (profit as f64) < params.min_margin_fraction * bid as f64 {
        return Err(format!(
            "margin below {:.1}% of the buy price ({:.1}%)",
            params.min_margin_fraction * 100.0,
            margin * 100.0
        ));
    }
    if qty <= 0 {
        return Err(if remaining == 0 {
            "buy limit used up for this window"
        } else {
            "one unit costs more than one slot's share of cash"
        }
        .into());
    }
    if ranked.ep <= 0.0 {
        return Err("no recent trades reached the quote on one side".into());
    }
    n.extend(max_order::sized_fields(n, bid, profit, qty, params)?);
    let sold = n["expected_sold_units"].as_i64().unwrap();
    if sold < 1
        || i128::from(sold) * i128::from(max_order::MAX_ORDER_PER_SOLD_UNIT) < i128::from(qty)
    {
        return Err(format!(
            "too little expected to sell this session ({} of {})",
            grouped(sold),
            grouped(qty)
        ));
    }
    let cycle = n["cycle_h"].as_f64().ok_or("non-finite fill time")?;
    if params.rank_hold_floor_h > 0.0 {
        n.insert(
            "rank_per_hold_h".into(),
            (ranked.ep / params.rank_hold_floor_h.max(cycle)).into(),
        );
    }
    c.qty = qty;
    c.capital_tied = n["capital_tied"].as_i64().unwrap();
    c.ep = n["ep"].as_f64().unwrap();
    c.ep_per_capital = c.ep / c.capital_tied as f64;
    c.t_roundtrip_h = Some(cycle);
    Ok(())
}

pub fn evaluate(item: &ItemData, params: &Params, ctx: &Context) -> Candidate {
    evaluate_with_options(item, params, ctx, &EvaluationOptions::default())
}

pub fn evaluate_with_options(
    item: &ItemData,
    params: &Params,
    ctx: &Context,
    options: &EvaluationOptions,
) -> Candidate {
    let mut c = Candidate {
        item_id: item.item_id,
        name: item.name.clone(),
        buy_limit_group: item.buy_limit_group,
        ..Candidate::default()
    };
    if let Some(group) = item.buy_limit_group {
        c.numbers.extend(numbers! {
            "buy_limit_group": group,
            "shared_limit": item.buy_limit,
            "shared_used": item.limit_used,
        });
    } else if item.buy_limit.is_none() {
        c.flags.push(filters::FLAG_LIMIT_UNKNOWN.into());
    }

    let (reasons, bid, ask, profit) = recent_with_options(
        item,
        params,
        &mut c.numbers,
        Some(&mut c.flags),
        Some(ctx.now),
        options,
    );
    c.reasons = reasons;
    let (Some(bid), Some(ask), Some(profit)) = (bid, ask, profit) else {
        return c;
    };
    let shown = options
        .shown_ask
        .unwrap_or_else(|| off_round_ask(ask, item.exempt));
    if shown != ask {
        c.numbers
            .extend(numbers! { "ask": shown, "tax_on_ask": tax(shown, item.exempt) });
    }
    c.bid = Some(bid);
    c.ask = Some(shown);
    c.unit_profit = Some(profit);
    if let Some(t) = item.recent_ts.last()
        && filters::market_moved(item.latest, bid, ask, t + BUCKET_5M)
    {
        c.flags.push(filters::FLAG_MARKET_MOVED.into());
    }
    if !c.reasons.is_empty() {
        return c;
    }

    let known = observed_hours(item, ctx.now);
    let (reasons, sigma) = compare_baseline(
        item,
        params,
        ctx,
        &mut c.numbers,
        Some(&mut c.flags),
        &known,
    );
    c.reasons = reasons;
    if !c.reasons.is_empty() {
        return c;
    }
    if let Some(reason) = filters::price_anomaly(c.numbers["z"].as_f64().unwrap(), params) {
        c.flags.retain(|s| *s != reason);
        c.reasons.push(reason);
        return c;
    }
    c.numbers
        .insert("sigma".into(), sigma.max(1.0 / bid as f64).into());
    match session_flow(item, params, ctx, &mut c, ask, &known) {
        Err(reason) => c.reasons.push(reason.into()),
        Ok(flow) => match size_session(item, params, ctx, &mut c, flow) {
            Ok(()) => c.passed = true,
            Err(reason) => c.reasons.push(reason),
        },
    }
    c
}

pub fn rank_plan(
    candidates: &[Candidate],
    params: &Params,
    ctx: &Context,
    free_slots: Option<i64>,
    mode: &str,
) -> (Vec<Candidate>, Numbers) {
    rank_plan_owned(candidates.to_vec(), params, ctx, free_slots, mode)
}

/// Reuse the argument and its nested explanation maps when the caller
/// needs only the finished plan.
pub fn rank_plan_owned(
    candidates: Vec<Candidate>,
    params: &Params,
    ctx: &Context,
    free_slots: Option<i64>,
    mode: &str,
) -> (Vec<Candidate>, Numbers) {
    let mut slots = free_slots.unwrap_or(params.slots);
    if !params.members {
        slots = slots.min(3);
    }
    match mode {
        "overnight" => overnight_rule::plan_owned(candidates, params, ctx, slots),
        _ => max_order::plan_owned(candidates, params, ctx, slots),
    }
}
