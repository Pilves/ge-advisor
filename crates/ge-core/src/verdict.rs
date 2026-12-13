//! Calls for resting offers and carried stock. A stale price never creates a new quote.
use crate::{
    end_of_session::{Checked, amount, cancel_cash, freed_gp},
    filters::{TRADEABLE_BOND, general},
    model::{Bucket, Latest, Params},
    positions::{COMEBACK, CutCheck, cut_check, market_ask},
    pynum::grouped as gp,
    start_of_day::open_bid_call,
    tax::{TAX_CAP, TAX_RATE_PERCENT, checked_break_even_ask, net_proceeds, off_round_ask, tax},
};
use serde::{Deserialize, Serialize};
mod slot;
pub use slot::{SlotInput, slot_call};

pub const BUCKET_S: i64 = 300;
pub const FILLING_S: i64 = 600;
pub const RECENT_S: i64 = 900;
pub const LOOKBACK_S: i64 = 1800;
pub const DEAD_BUY_S: i64 = 900;
pub const DEAD_SELL_S: i64 = 1800;
pub const SELL_PATIENCE_S: i64 = 7200;
pub const RELIST_REST_S: i64 = 1800;
pub const RELIST_WINDOW_S: i64 = 1800;
pub const FINISHED: [&str; 4] = ["BOUGHT", "SOLD", "CANCELLED_BUY", "CANCELLED_SELL"];
const COMEBACK_WHY: &str = "Of 51,635 past asks this check called Behind, 76% were traded at again within 2 h (78% of your own lowered asks). A market-wide figure, not one for this item.";

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Trade {
    pub at: i64,
    pub price: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Exit {
    pub price: i64,
    pub basis: String,
    pub at: Option<i64>,
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Call {
    pub verdict: String,
    pub action: Option<String>,
    pub price: Option<i64>,
    pub qty: Option<i64>,
    pub unit_profit: Option<i64>,
    pub total_gp: Option<i64>,
    pub break_even: Option<i64>,
    pub collect_gp: Option<i64>,
    pub collect_qty: Option<i64>,
    pub market: Option<i64>,
    pub market_age_s: Option<i64>,
    pub exit_price: Option<i64>,
    pub idle_s: Option<i64>,
    pub reasons: Vec<String>,
    pub note: Option<String>,
    pub basis: Option<String>,
    pub collect_minimum: bool,
}
impl Call {
    fn with_reason(verdict: &str, reason: impl Into<String>) -> Self {
        Self {
            verdict: verdict.into(),
            reasons: vec![reason.into()],
            ..Self::default()
        }
    }
    fn with_earnings(mut self, unit: Option<i64>) -> Checked<Self> {
        self.unit_profit = unit;
        self.total_gp = unit.zip(self.qty).map(|(u, q)| product(u, q)).transpose()?;
        Ok(self)
    }
}
fn product(n: i64, p: i64) -> Checked<i64> {
    amount(n as i128 * p as i128)
}
fn be(cost: i64, exempt: bool) -> Checked<i64> {
    checked_break_even_ask(cost, exempt).ok_or("break-even ask outside the GP domain")
}
fn reaches(level: f64, price: i64, buy: bool) -> bool {
    let level = level.round_ties_even() as i64;
    if buy { level <= price } else { level >= price }
}
fn past(level: f64, buy: bool) -> i64 {
    let n = level.round_ties_even() as i64;
    if buy {
        n.saturating_add(1)
    } else {
        (n - 1).max(1)
    }
}
fn minutes(seconds: i64) -> i64 {
    ((seconds as f64 / 60.0).round_ties_even() as i64).max(1)
}
fn span(seconds: i64) -> String {
    let n = minutes(seconds);
    match (n / 60, n % 60) {
        (0, m) => format!("{m} min"),
        (h, 0) => format!("{h} h"),
        (h, m) => format!("{h} h {m} min"),
    }
}
fn ago(seconds: i64) -> String {
    if seconds < 60 {
        "just now".into()
    } else {
        format!("{} min ago", minutes(seconds))
    }
}
pub fn fund_bid_raise(call: &Call, bid: i64, escrow: i64, cash: i64) -> Checked<(Call, i64)> {
    let price = call
        .price
        .filter(|p| *p > 0)
        .ok_or("missing replacement bid")?;
    let orig = call.qty.ok_or("missing replacement quantity")?;
    let qty =
        amount((orig as i128).min((escrow as i128 + cash as i128).div_euclid(price as i128)))?;
    let reserved = amount((price as i128 * qty as i128 - escrow as i128).max(0))?;
    let mut out = call.clone();
    if qty == orig {
        return Ok((out, reserved));
    }
    let reason = format!(
        "The bid returns {} gp and {} gp is available from carried coins.",
        gp(escrow),
        gp(cash)
    );
    if qty == 0 {
        out.verdict = "hold".into();
        out.action = None;
        out.price = None;
        out.qty = None;
        out.total_gp = None;
        out.unit_profit = out
            .unit_profit
            .map(|u| amount(u as i128 + price as i128 - bid as i128))
            .transpose()?;
        out.note = Some("insufficient coins to raise".into());
        out.reasons = vec![
            reason,
            format!(
                "Keep the bid at {} gp until one unit at {} is affordable.",
                gp(bid),
                gp(price)
            ),
        ];
        return Ok((out, 0));
    }
    out.qty = Some(qty);
    out.reasons.push(reason);
    out.reasons.push(format!(
        "Replace the bid with {} units at {} gp.",
        gp(qty),
        gp(price)
    ));
    Ok((out.with_earnings(call.unit_profit)?, reserved))
}
pub fn trades(buckets: &[Bucket], latest: Option<Latest>, fills: &str, now: i64) -> Vec<Trade> {
    let buy = fills == "buy";
    let mut out = Vec::new();
    for b in buckets {
        let (price, vol) = if buy {
            (b.avg_low, b.low_vol)
        } else {
            (b.avg_high, b.high_vol)
        };
        let end = b.ts.saturating_add(BUCKET_S);
        if let Some(price) = price
            && price > 0.0
            && vol > 0.0
            && (0..=LOOKBACK_S).contains(&now.saturating_sub(end))
        {
            out.push(Trade { at: end, price });
        }
    }
    if let Some((hi, ht, lo, lt)) = latest {
        let (p, t) = if buy { (lo, lt) } else { (hi, ht) };
        if let (Some(price), Some(at)) = (p, t)
            && price > 0
            && (0..=LOOKBACK_S).contains(&now.saturating_sub(at))
        {
            out.push(Trade {
                at,
                price: price as f64,
            });
        }
    }
    out.sort_by_key(|t| t.at);
    out
}
pub fn is_finished(state: &str, qty: i64, filled: i64) -> bool {
    FINISHED.contains(&state) || (qty > 0 && filled >= qty)
}
pub fn list_price(buckets: &[Bucket], latest: Option<Latest>, now: i64) -> Option<Trade> {
    let last = trades(buckets, latest, "sell", now).pop()?;
    Some(Trade {
        at: last.at,
        price: past(last.price, false) as f64,
    })
}
pub fn buy_exit(
    buckets: &[Bucket],
    latest: Option<Latest>,
    quoted_ask: Option<i64>,
    now: i64,
) -> Option<Exit> {
    let market = market_ask(buckets, now);
    if let Some(price) = quoted_ask
        && Some(price) >= market
    {
        return Some(Exit {
            price,
            basis: "planned".into(),
            at: None,
        });
    }
    if let Some(price) = market {
        return Some(Exit {
            price,
            basis: "market".into(),
            at: None,
        });
    }
    let newest = list_price(buckets, latest, now)?;
    Some(Exit {
        price: newest.price as i64,
        basis: "print".into(),
        at: Some(newest.at),
    })
}

pub fn floor_gp(bid: i64, params: &Params) -> i64 {
    let bp = (params.min_margin_fraction * 10_000.0).round_ties_even() as i64;
    let floor = -(-(bid as i128) * bp as i128).div_euclid(10_000);
    floor.clamp(params.min_unit_profit as i128, i64::MAX as i128) as i64
}
pub fn hold_step(params: &Params, held_since: Option<i64>, now: i64) -> Option<&'static str> {
    let age = now.saturating_sub(held_since?) as f64 / 3600.0;
    if params.hold_dump_h > 0.0 && params.hold_dump_h <= age {
        Some("dump")
    } else if params.hold_market_h > 0.0 && params.hold_market_h <= age {
        Some("market")
    } else {
        None
    }
}
fn clock_why(step: &str, held_since: i64, now: i64, p: &Params) -> String {
    let (h, floor) = if step == "dump" {
        (p.hold_dump_h, ", under break-even if need be")
    } else {
        (p.hold_market_h, "")
    };
    format!(
        "Held {}: past {} h, so list at the 15-min price{floor}.",
        span(now - held_since),
        general(h)
    )
}
pub fn life_ends_at(
    placed_at: i64,
    p: &Params,
    placed_known: bool,
    test_until: Option<i64>,
    window_end: Option<i64>,
) -> Option<i64> {
    if p.bid_life_min <= 0.0 || window_end.is_some() || !placed_known {
        return None;
    }
    let end = (placed_at as f64 + p.bid_life_min * 60.0).ceil() as i64;
    Some(end.max(test_until.unwrap_or(end)))
}
fn cut_why(c: CutCheck, p: &Params) -> String {
    let loss = c.loss_fraction * 100.0;
    let cut = p.cut_loss_fraction * 100.0;
    let max = general(p.max_hold_h);
    if !c.cut() {
        let held = c.age_h.map_or_else(
            || "the buy time is unknown".into(),
            |age| format!("held {age:.1} h of the {max} h limit"),
        );
        let limit = if p.cut_loss_fraction >= 1.0 {
            "the loss cut is off".into()
        } else {
            format!("under the {cut:.1}% cut threshold")
        };
        return format!("Selling at the market would lose {loss:.1}% of cost ({limit}); {held}.");
    }
    let mut out = vec![];
    if c.too_lossy {
        out.push(format!(
            "selling at the market loses {loss:.1}% of cost, at least the {cut:.1}% cut threshold"
        ));
    }
    if c.too_old {
        out.push(format!(
            "held {:.1} h, at least the {max} h limit",
            c.age_h.unwrap()
        ));
    }
    format!(
        "Cut: {}. Take the loss and free the capital.",
        out.join(" and ")
    )
}
fn cut_note(c: CutCheck) -> String {
    if c.too_lossy {
        format!("cut at {:.1}% of cost", c.loss_fraction * 100.0)
    } else {
        format!("cut after {:.0} h held", c.age_h.unwrap())
    }
}

/// A planned exit remains the floor until the hold clock or an explicit cut overrides it.
#[allow(clippy::too_many_arguments)]
pub fn held_call(
    qty: i64,
    unit_cost: Option<i64>,
    now: i64,
    buckets: &[Bucket],
    stale: bool,
    exempt: bool,
    held_since: Option<i64>,
    p: &Params,
    quoted_ask: Option<i64>,
) -> Checked<Call> {
    let break_even = unit_cost.map(|cost| be(cost, exempt)).transpose()?;
    let no_list = |v: &str, why: &str| Call {
        break_even,
        ..Call::with_reason(v, why)
    };
    if stale {
        return Ok(no_list(
            "stale",
            "Market prices are stale, so there's no list price.",
        ));
    }
    let market = market_ask(buckets, now);
    if market.is_none() && quoted_ask.is_none() {
        return Ok(no_list(
            "no_trades",
            "Fewer than two instant-buy buckets in 15 min, so there's no list price.",
        ));
    }
    let step = market.and_then(|_| hold_step(p, held_since, now));
    let quoted = quoted_ask.filter(|_| step.is_none());
    let mut why = vec![];
    if let Some(price) = market {
        why.push(format!(
            "The 15-min price is {}: 1 gp under the median instant-buy.",
            gp(price)
        ));
    }
    if let Some(ask) = quoted {
        why.push(format!("This buy was planned to sell at {}.", gp(ask)));
    }
    if let Some(step) = step {
        why.push(clock_why(step, held_since.unwrap(), now, p));
    }
    let basis = if quoted >= market {
        "planned"
    } else {
        "market"
    };
    let wanted = quoted.max(market).unwrap();
    let price = off_round_ask(wanted, exempt);
    if price != wanted {
        why.push(format!("{} nets the same as {}.", gp(price), gp(wanted)));
    }
    let list = |v: &str, at: i64, basis: &str, reasons: Vec<String>, note: Option<String>| {
        Call {
            verdict: v.into(),
            action: Some("list".into()),
            price: Some(at),
            qty: Some(qty),
            break_even,
            reasons,
            note,
            basis: Some(basis.into()),
            ..Call::default()
        }
        .with_earnings(unit_cost.map(|cost| net_proceeds(at, exempt) - cost))
    };
    let (Some(cost), Some(floor)) = (unit_cost, break_even) else {
        why.push("Cost unknown, so no profit is claimed.".into());
        return list("list", price, basis, why, None);
    };
    let check = market
        .filter(|m| *m < floor)
        .map(|m| cut_check(cost, m, exempt, held_since, now, p));
    let loss = |ask| -> Checked<String> {
        let total = product(cost - net_proceeds(ask, exempt), qty)?;
        Ok(format!(
            "That's under your break-even of {}: listing at {} loses {} gp.",
            gp(floor),
            gp(ask),
            gp(total)
        ))
    };
    if let Some(c) = check
        && c.cut()
    {
        let ask = off_round_ask(market.unwrap(), exempt);
        why.push(loss(ask)?);
        why.push(cut_why(c, p));
        return list("cut", ask, "market", why, Some(cut_note(c)));
    }
    if price >= floor {
        return list("list", price, basis, why, None);
    }
    if step == Some("dump") {
        why.push(loss(price)?);
        return list(
            "cut",
            price,
            "market",
            why,
            Some(format!("held over {} h", general(p.hold_dump_h))),
        );
    }
    why.push(format!(
        "That's under your break-even of {}, so list at break-even instead.",
        gp(floor)
    ));
    if let Some(c) = check {
        why.push(COMEBACK_WHY.into());
        why.push(cut_why(c, p));
    }
    list("hold", floor, "break_even", why, Some(COMEBACK.into()))
}

#[allow(clippy::too_many_arguments)]
pub fn relist_call(
    qty: i64,
    ask: i64,
    unit_cost: i64,
    banked_at: i64,
    now: i64,
    buckets: &[Bucket],
    stale: bool,
    exempt: bool,
) -> Checked<(Call, i64)> {
    let break_even = Some(be(unit_cost, exempt)?);
    let wait = |reason: String| {
        Ok((
            Call {
                break_even,
                ..Call::with_reason("banked", reason)
            },
            0,
        ))
    };
    if stale {
        return wait("Market prices are stale, so no relist is judged.".into());
    }
    let rested = now - banked_at;
    if rested < RELIST_REST_S {
        return wait(format!(
            "Taken off the GE {}: a relist is looked at after {}, {} to go.",
            ago(rested),
            span(RELIST_REST_S),
            span(RELIST_REST_S - rested)
        ));
    }
    let closed = buckets
        .iter()
        .filter(|b| b.ts.saturating_add(BUCKET_S) <= now);
    let Some(low) = closed.clone().rev().find_map(|b| b.avg_low) else {
        return wait("No instant-sell price in the last hour, so no relist is judged.".into());
    };
    let mut paid = 0i128;
    let mut volume = 0i128;
    for b in closed.filter(|b| {
        b.ts > now - RELIST_WINDOW_S - BUCKET_S && b.avg_high.is_some_and(|x| x >= ask as f64)
    }) {
        paid += b.high_vol as i64 as i128;
        volume += (b.high_vol / 2.0).floor() as i64 as i128;
    }
    let units = amount(volume.min(qty as i128))?;
    let window = span(RELIST_WINDOW_S);
    if units == 0 {
        return wait(format!(
            "No buyer paid {0} in the last {window}: it stays off the GE and lists at {0} again once buyers pay it.",
            gp(ask)
        ));
    }
    let mark = unit_cost.min(net_proceeds(low.floor() as i64, exempt));
    let gain = net_proceeds(ask, exempt) - mark;
    if gain <= 0 {
        return wait(format!(
            "Buyers paid {}, but after tax that keeps no more than the units' mark of {}: it stays off the GE.",
            gp(ask),
            gp(mark)
        ));
    }
    let reasons = vec![
        format!(
            "Buyers paid {} or more for {} in the last {window}; half of each bucket, {} of your {}, counts as within reach.",
            gp(ask),
            gp(amount(paid)?),
            gp(units),
            gp(qty)
        ),
        format!(
            "List at {}. If it hasn't traded there in {window}, take it off again.",
            gp(ask)
        ),
    ];
    let call = Call {
        verdict: "list".into(),
        action: Some("list".into()),
        price: Some(ask),
        qty: Some(qty),
        break_even,
        reasons,
        note: Some(format!(
            "buyers paid your ask; off again after {window} without a trade"
        )),
        basis: Some("relist".into()),
        ..Call::default()
    }
    .with_earnings(Some(net_proceeds(ask, exempt) - unit_cost))?;
    Ok((call, product(units, gain)?))
}
pub fn last_reach(
    price: i64,
    placed_at: i64,
    now: i64,
    buckets: &[Bucket],
    latest: Option<Latest>,
) -> Option<i64> {
    let last = buckets
        .iter()
        .filter(|b| {
            b.high_vol > 0.0
                && b.ts >= placed_at
                && b.ts.saturating_add(BUCKET_S) <= now
                && b.avg_high.is_some_and(|h| reaches(h, price, false))
        })
        .map(|b| b.ts + BUCKET_S)
        .max();
    if let Some((Some(hi), Some(at), _, _)) = latest
        && placed_at < at
        && at <= now
        && hi >= price
    {
        return last.max(Some(at));
    }
    last
}
/// Only aggregate proceeds are known for a completed sell. Distribute per-unit
/// tax increments to get both attainable extremes, respecting the per-unit cap.
pub fn sale_tax_bounds(limit: i64, n: i64, gross: i64, exempt: bool) -> Checked<(i64, i64)> {
    let base = tax(limit, exempt) as i128;
    let n = n as i128;
    let cap = TAX_CAP as i128;
    if exempt || n == 0 || base == cap {
        let each = amount(n * base)?;
        return Ok((each, each));
    }
    let extra = gross as i128 - n * limit as i128;
    let step = (100 / TAX_RATE_PERCENT) as i128;
    let first = step - (limit as i128).rem_euclid(step);
    let increments = n.min(extra.div_euclid(first));
    let high = (n * cap).min(n * base + increments + (extra - increments * first).div_euclid(step));
    let taxable = (extra - n * (first - 1)).max(0);
    let low = n * base + (cap - base).min(-(-taxable).div_euclid(step));
    Ok((amount(low)?, amount(high)?))
}
