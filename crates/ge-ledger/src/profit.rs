//! Exact event-ledger results. Changes in inventory are kept separate from
//! realised results. All money is whole GP, including split order sizes.
use std::collections::{BTreeMap, BTreeSet};

use crate::{Error, Result, offer_ledger::average_price, wire::Fields};
use ge_core::{filters::resale_supported, tax::net_proceeds};
use num_bigint::BigInt;
use num_rational::{BigRational, Ratio};
use num_traits::ToPrimitive;
use serde::Serialize;
use serde_json::{Value, json};

pub const BUCKET_S: i64 = 300;
pub const MARK_MAX_AGE_S: i64 = 24 * 3600;
pub const FAMILY_WINDOW_S: i64 = 3600;

pub type Marks = BTreeMap<i64, Vec<(i64, i64)>>;
pub type Families = BTreeMap<i64, BTreeMap<i64, i64>>;
pub type TwoSided = BTreeMap<i64, Vec<i64>>;
pub type DirectPrices = BTreeMap<i64, i64>;
pub type Unit = Ratio<i128>;
pub type Flow = (i64, i64, i64, i64);
pub type Positions = BTreeMap<i64, (i64, i64)>;
pub type Stock = BTreeMap<i64, Vec<(i64, Option<i64>)>>;

pub(crate) fn checked(value: i128) -> Result<i64> {
    i64::try_from(value).map_err(|_| Error::Overflow)
}

/// Python true division rounds after forming the rational. For integers
/// beyond 53 significant bits converting each operand first can round twice.
pub(crate) fn ratio(a: i128, b: i128) -> f64 {
    if a.unsigned_abs() <= 1 << 53 && b.unsigned_abs() <= 1 << 53 {
        a as f64 / b as f64
    } else {
        BigRational::new(BigInt::from(a), BigInt::from(b))
            .to_f64()
            .expect("finite ledger ratio")
    }
}

pub fn logged_in(
    marks: impl IntoIterator<Item = (i64, String, Option<i64>)>,
    open_end: i64,
) -> Vec<(i64, i64)> {
    let mut out = Vec::new();
    let mut start = None::<i64>;
    for (t, kind, before) in marks {
        if let Some(first) = start.take() {
            let end = if kind == "logout" {
                t
            } else {
                first.max(before.unwrap_or(first))
            };
            out.push((first, end));
        }
        if kind != "logout" {
            start = Some(t);
        }
    }
    if let Some(first) = start {
        out.push((first, open_end.max(first)));
    }
    out
}

pub fn seconds_within(intervals: &[(i64, i64)], start: i64, end: i64) -> i64 {
    intervals
        .iter()
        .map(|&(a, b)| (b.min(end) - a.max(start)).max(0))
        .sum()
}

pub fn per_hour(gp: i64, seconds: i64) -> Option<i64> {
    if seconds <= 0 {
        return None;
    }
    // A sub-minute rate can exceed i64 even when the GP entry itself fits.
    // Leave that derived rate unavailable without changing the GP ledger.
    ratio(i128::from(gp) * 3600, seconds.into())
        .round_ties_even()
        .to_i64()
}

#[derive(Debug, Serialize)]
pub struct Trip {
    pub buy_offer_id: i64,
    pub item_id: i64,
    pub qty: i64,
    pub cost_gp: i64,
    pub gross_gp: i64,
    pub profit_gp: i64,
    pub first_sold_ts: i64,
    pub last_sold_ts: i64,
    pub held_qty_s: i64,
}

fn bought(piece: &Value) -> i64 {
    piece["buy_placed_ts"]
        .as_i64()
        .unwrap_or_else(|| piece.int("bought_ts"))
}

pub fn trips<'a>(pieces: impl IntoIterator<Item = &'a Value>) -> Result<BTreeMap<i64, Trip>> {
    let mut out = BTreeMap::new();
    for p in pieces {
        let (Some(offer), Some(gp)) = (p["buy_offer_id"].as_i64(), p["profit_gp"].as_i64()) else {
            continue;
        };
        let sold = p.int("sold_ts");
        let trip = out.entry(offer).or_insert_with(|| Trip {
            buy_offer_id: offer,
            item_id: p.int("item_id"),
            qty: 0,
            cost_gp: 0,
            gross_gp: 0,
            profit_gp: 0,
            first_sold_ts: sold,
            last_sold_ts: sold,
            held_qty_s: 0,
        });
        let qty = p.int("qty");
        trip.qty = trip.qty.checked_add(qty).ok_or(Error::Overflow)?;
        trip.cost_gp = trip
            .cost_gp
            .checked_add(p.int("cost_gp"))
            .ok_or(Error::Overflow)?;
        trip.gross_gp = trip
            .gross_gp
            .checked_add(p.int("gross_gp"))
            .ok_or(Error::Overflow)?;
        trip.profit_gp = trip.profit_gp.checked_add(gp).ok_or(Error::Overflow)?;
        trip.first_sold_ts = trip.first_sold_ts.min(sold);
        trip.last_sold_ts = trip.last_sold_ts.max(sold);
        trip.held_qty_s =
            checked(i128::from(trip.held_qty_s) + i128::from(qty) * i128::from(sold - bought(p)))?;
    }
    Ok(out)
}

pub fn trip_summary(profits: impl IntoIterator<Item = i64>) -> Result<Value> {
    let (mut wins, mut losses) = (0i64, 0i64);
    let (mut win, mut loss) = (0i128, 0i128);
    for gp in profits {
        if gp > 0 {
            wins += 1;
            win += i128::from(gp);
        } else {
            losses += 1;
            loss -= i128::from(gp);
        }
    }
    let count = wins + losses;
    let avg_win = if wins > 0 {
        Some(checked(win / i128::from(wins))?)
    } else {
        None
    };
    let avg_loss = if losses > 0 {
        Some(checked(loss / i128::from(losses))?)
    } else {
        None
    };
    Ok(json!({"count":count,"wins":wins,
        "hit_rate":(count>0).then(||wins as f64/count as f64),
        "avg_win_gp":avg_win,"avg_loss_gp":avg_loss,
        "profit_factor":(loss>0).then(||ratio(win,loss))}))
}

pub fn recent_trips(by_offer: &BTreeMap<i64, Trip>) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for trip in by_offer.values() {
        let mut row = serde_json::to_value(trip)?;
        row["buy_price"] = average_price(trip.cost_gp, trip.qty).into();
        row["sell_price"] = average_price(trip.gross_gp, trip.qty).into();
        row["hold_s"] = trip.held_qty_s.div_euclid(trip.qty).into();
        rows.push(row);
    }
    rows.sort_by_key(|r| std::cmp::Reverse((r.int("last_sold_ts"), r.int("buy_offer_id"))));
    Ok(rows)
}

pub fn weighted_median(values: &[(i64, i64)]) -> Option<i64> {
    let mut ordered = values.to_vec();
    ordered.sort();
    let total: i128 = ordered.iter().map(|&(_, w)| i128::from(w)).sum();
    let mut seen = 0i128;
    for (value, weight) in ordered {
        seen += i128::from(weight);
        if 2 * seen >= total {
            return Some(value);
        }
    }
    None
}

pub fn per_item(pieces: &[Value], held: &BTreeMap<i64, i64>) -> Result<Vec<Value>> {
    #[derive(Default)]
    struct Item {
        profit: i128,
        units: i128,
        cost: i128,
        offers: BTreeSet<i64>,
        waits: Vec<(i64, i64)>,
    }
    let mut items = BTreeMap::<i64, Item>::new();
    for p in pieces {
        let Some(gp) = p["profit_gp"].as_i64() else {
            continue;
        };
        let item = items.entry(p.int("item_id")).or_default();
        item.profit += i128::from(gp);
        item.units += i128::from(p.int("qty"));
        item.cost += i128::from(p.int("cost_gp"));
        if let Some(id) = p["buy_offer_id"].as_i64() {
            item.offers.insert(id);
        }
        item.waits
            .push(((p.int("sold_ts") - bought(p)).div_euclid(60), p.int("qty")));
    }
    let mut rows = Vec::new();
    for (id, item) in items {
        rows.push(
            json!({"item_id":id,"profit_gp":checked(item.profit)?,"units":checked(item.units)?,
            "cost_gp":checked(item.cost)?,"round_trips":item.offers.len(),
            "margin":(item.cost!=0).then(||ratio(item.profit,item.cost)),
            "median_min":weighted_median(&item.waits),"held":held.get(&id).copied().unwrap_or(0)}),
        );
    }
    rows.sort_by_key(|r| (std::cmp::Reverse(r.int("profit_gp")), r.int("item_id")));
    Ok(rows)
}

/// Last bucket closed by this decision and younger than the mark limit.
pub fn mark(prices: &[(i64, i64)], at: i64) -> Option<i64> {
    let closed = at - BUCKET_S;
    let index = prices
        .partition_point(|&(t, _)| t <= closed)
        .checked_sub(1)?;
    let (ts, price) = prices[index];
    (ts > closed - MARK_MAX_AGE_S).then_some(price)
}

/// Unit marks include only tradeable stocks. Reversible dose families use
/// their best after-tax price per dose among sufficiently liquid variants.
pub struct Market<'a> {
    pub marks: &'a Marks,
    pub exempt: &'a BTreeSet<i64>,
    pub families: &'a Families,
    pub two_sided: &'a TwoSided,
}

impl Market<'_> {
    pub fn unit_value(&self, item: i64, at: i64) -> Option<Unit> {
        if resale_supported(item).is_some() {
            return None;
        }
        let net = |id: i64| {
            mark(self.marks.get(&id)?, at)
                .map(|p| i128::from(net_proceeds(p, self.exempt.contains(&id))))
        };
        if let Some(family) = self.families.get(&item) {
            let closed = at - BUCKET_S;
            let best = family
                .iter()
                .filter_map(|(&variant, &doses)| {
                    let sided = self.two_sided.get(&variant)?;
                    let hour = sided.partition_point(|&ts| ts <= closed)
                        - sided.partition_point(|&ts| ts <= closed - FAMILY_WINDOW_S);
                    if 2 * (hour as i64) < FAMILY_WINDOW_S / BUCKET_S {
                        return None;
                    }
                    Some(Ratio::new(net(variant)?, i128::from(doses)))
                })
                .max();
            if let Some(best) = best {
                return Some(best * i128::from(family[&item]));
            }
        }
        net(item).map(Ratio::from_integer)
    }
}

pub fn unrealised(qty: i64, cost: i64, price: i64, exempt: bool) -> Result<i64> {
    checked(i128::from(qty) * i128::from(net_proceeds(price, exempt)) - i128::from(cost))
}

pub(crate) fn market_value(unit: &Unit, qty: i64) -> Result<i64> {
    checked(
        unit.numer()
            .checked_mul(i128::from(qty))
            .ok_or(Error::Overflow)?
            .div_euclid(*unit.denom()),
    )
}

#[derive(Debug, Serialize)]
pub struct Curve {
    pub ts: Vec<i64>,
    pub realised: Vec<i64>,
    pub marked: Vec<i64>,
    pub unpriced: Vec<i64>,
}

pub fn equity_curve(
    start: i64,
    end: i64,
    opening: &Positions,
    flows: &[Flow],
    sales: &[(i64, i64)],
    market: &Market<'_>,
) -> Result<Curve> {
    let mut held = opening.clone();
    let mut flows = flows.iter().copied().peekable();
    let mut sales = sales.to_vec();
    sales.sort();
    let mut sales = sales.into_iter().peekable();
    let mut realised = 0i128;
    let mut base = 0i128;
    let mut curve = Curve {
        ts: vec![],
        realised: vec![],
        marked: vec![],
        unpriced: vec![],
    };
    let mut at = start;
    loop {
        while let Some((_, item, qty, cost)) = flows.next_if(|f| f.0 <= at) {
            let pos = held.entry(item).or_default();
            pos.0 = pos.0.checked_add(qty).ok_or(Error::Overflow)?;
            pos.1 = pos.1.checked_add(cost).ok_or(Error::Overflow)?;
            if *pos == (0, 0) {
                held.remove(&item);
            }
        }
        while let Some((_, gp)) = sales.next_if(|s| s.0 <= at) {
            realised += i128::from(gp);
        }
        let mut value = 0i128;
        let mut missing = 0;
        for (&id, &(qty, cost)) in &held {
            if qty <= 0 {
                continue;
            }
            if let Some(unit) = market.unit_value(id, at) {
                value += i128::from(market_value(&unit, qty)?) - i128::from(cost);
            } else {
                missing += 1;
            }
        }
        if at == start {
            base = value;
        }
        curve.ts.push(at);
        curve
            .realised
            .push(if at == start { 0 } else { checked(realised)? });
        curve.marked.push(if at == start {
            0
        } else {
            checked(realised + value - base)?
        });
        curve.unpriced.push(missing);
        if at >= end {
            break;
        }
        at = ((at.div_euclid(BUCKET_S) + 1) * BUCKET_S).min(end);
    }
    Ok(curve)
}

pub fn drawdown(values: &[i64]) -> Result<i64> {
    let mut peak = i64::MIN;
    let mut worst = 0;
    for &gp in values {
        peak = peak.max(gp);
        worst = worst.max(peak.checked_sub(gp).ok_or(Error::Overflow)?);
    }
    Ok(worst)
}

pub fn since(curve: &Curve, start: i64) -> Result<Curve> {
    let first = curve
        .ts
        .partition_point(|&ts| ts <= start)
        .saturating_sub(1);
    let rebase = |series: &[i64]| {
        series[first..]
            .iter()
            .map(|v| v.checked_sub(series[first]).ok_or(Error::Overflow))
            .collect::<Result<Vec<_>>>()
    };
    Ok(Curve {
        ts: curve.ts[first..].to_vec(),
        realised: rebase(&curve.realised)?,
        marked: rebase(&curve.marked)?,
        unpriced: curve.unpriced[first..].to_vec(),
    })
}

pub fn unsold(
    lots: &Stock,
    bid: &DirectPrices,
    ask: &DirectPrices,
    exempt: &BTreeSet<i64>,
    values: Option<&BTreeMap<i64, Unit>>,
) -> Result<Value> {
    let (mut units, mut cost, mut unknown) = (0i128, 0i128, 0i128);
    let (mut priced, mut at_bid, mut at_ask, mut ask_cost) = (0i128, 0i128, 0i128, 0i128);
    let (mut unpriced, mut bonds) = (0i64, 0i128);
    for (&id, rows) in lots {
        let mut qty = 0i128;
        let mut basis = 0i128;
        for &(q, c) in rows {
            units += i128::from(q);
            if let Some(c) = c {
                qty += i128::from(q);
                basis += i128::from(c);
            } else {
                unknown += i128::from(q);
            }
        }
        if qty == 0 {
            continue;
        }
        cost += basis;
        if resale_supported(id).is_some() {
            unpriced += 1;
            bonds += qty;
            continue;
        }
        if let Some(&price) = ask.get(&id) {
            ask_cost += basis;
            at_ask += qty * i128::from(net_proceeds(price, exempt.contains(&id)));
        }
        if let Some(values) = values {
            let Some(unit) = values.get(&id) else {
                unpriced += 1;
                continue;
            };
            at_bid += i128::from(market_value(unit, checked(qty)?)?);
        } else if let Some(&price) = bid.get(&id) {
            at_bid += qty * i128::from(net_proceeds(price, exempt.contains(&id)));
        } else {
            unpriced += 1;
            continue;
        }
        priced += basis;
    }
    Ok(
        json!({"units":checked(units)?,"cost_gp":checked(cost)?,"unknown_cost_units":checked(unknown)?,
        "priced_cost_gp":checked(priced)?,"at_bid_gp":checked(at_bid)?,"at_ask_gp":checked(at_ask)?,
        "priced_ask_cost_gp":checked(ask_cost)?,"unpriced_items":unpriced,"unpriced_bond_units":checked(bonds)?}),
    )
}

pub fn by_pick(buys: &[Value]) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for status in ["app", "none", "unknown"] {
        let (mut capital, mut realised, mut time, mut held) = (0i128, 0i128, 0i128, 0i128);
        let (mut count, mut unknown) = (0i64, 0i64);
        let mut profits = vec![];
        for buy in buys.iter().filter(|r| r["status"] == status) {
            count += 1;
            time += i128::from(buy.int("slot_s"));
            if buy.int("qty_sold") != 0 {
                capital += i128::from(buy.int("cost_gp"));
                realised += i128::from(buy.int("profit_gp"));
                profits.push(buy.int("profit_gp"));
            }
            if let Some(gp) = buy["held_gp"].as_i64() {
                held += i128::from(gp);
            } else {
                unknown += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let summary = trip_summary(profits)?;
        rows.push(json!({"status":status,"buys":count,"capital_gp":checked(capital)?,
            "realised_gp":checked(realised)?,"slot_s":checked(time)?,"held_gp":checked(held)?,"held_unpriced":unknown,
            "round_trips":summary["count"],"hit_rate":summary["hit_rate"],
            "return":(capital!=0).then(||ratio(realised,capital)),
            "gp_per_slot_hour":per_hour(checked(realised)?,checked(time)?)}));
    }
    Ok(rows)
}

/// Fractional order scaling is exact. Half ties round to the even integer,
/// including for losses and for inputs larger than f64 can represent.
pub fn raw_plan_profit(
    quoted: i64,
    expected_sold: f64,
    ordered: i64,
    recommended: i64,
) -> Result<i64> {
    if recommended <= 0
        || !expected_sold.is_finite()
        || !(0.0..(1u64 << 63) as f64).contains(&expected_sold)
    {
        return Err(Error::Corrupt("invalid projected order size"));
    }
    let full = i128::from(quoted) * i128::from(expected_sold.floor() as i64);
    let denominator = i128::from(recommended);
    let take = i128::from(ordered.min(recommended));
    // Divide first to avoid constructing a three-integer product.
    let remainder = full.rem_euclid(denominator) * take;
    let q = full.div_euclid(denominator) * take + remainder.div_euclid(denominator);
    let twice = 2 * remainder.rem_euclid(denominator);
    checked(q + i128::from(twice > denominator || (twice == denominator && q % 2 != 0)))
}

#[derive(Default)]
struct Day {
    buys: i64,
    shown: i128,
    fill: i128,
    price: i128,
    realised: i128,
    held: i128,
    unpriced: i64,
}

impl Day {
    fn add(&mut self, shown: i64, at_quote: i128, profit: i64, held: Option<i64>) {
        self.buys += 1;
        self.shown += i128::from(shown);
        self.fill += at_quote - i128::from(shown);
        self.price += i128::from(profit) - at_quote;
        self.realised += i128::from(profit);
        if let Some(gp) = held {
            self.held += i128::from(gp);
        } else {
            self.unpriced += 1;
        }
    }
    fn row(&self, day: Option<&str>) -> Result<Value> {
        Ok(
            json!({"day":day,"buys":self.buys,"shown_gp":checked(self.shown)?,"fill_gap_gp":checked(self.fill)?,
            "price_gap_gp":checked(self.price)?,"realised_gp":checked(self.realised)?,"held_gp":checked(self.held)?,
            "held_unpriced":self.unpriced}),
        )
    }
}

pub fn plan_outcome(buys: &[Value]) -> Result<Value> {
    let mut days = BTreeMap::<&str, Day>::new();
    let mut total = Day::default();
    for buy in buys {
        let quoted = net_proceeds(buy.int("rec_ask"), buy.yes("exempt")) - buy.int("rec_bid");
        let predicted = buy["expected_sold_qty"]
            .as_f64()
            .ok_or(Error::Corrupt("missing forecast"))?;
        let shown = raw_plan_profit(quoted, predicted, buy.int("total"), buy.int("rec_qty"))?;
        let at_quote = i128::from(buy.int("qty_sold")) * i128::from(quoted);
        for row in [days.entry(buy.text("day")).or_default(), &mut total] {
            row.add(
                shown,
                at_quote,
                buy.int("profit_gp"),
                buy["held_gp"].as_i64(),
            );
        }
    }
    let rows = days
        .into_iter()
        .map(|(day, data)| data.row(Some(day)))
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({"days":rows,"total":total.row(None)?}))
}
