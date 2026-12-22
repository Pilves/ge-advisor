//! Exact GE Bridge log fold. Events are applied in (millisecond, event id)
//! order. Ordinary fills, bounded offline fills, missing counter deltas and
//! pre-existing inventory remain distinct. No queries or clocks here.
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use ge_core::{filters::resale_supported, tax::tax};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{Value, json};

use crate::{
    Error, Result,
    offer_ledger::{EXPOSURE_INTERVAL_S, average_price, share},
    wire::Fields,
};

pub const VERSION: i64 = 6;
/// Rules added inside version 6: a state folded without them is folded again from the events, once.
pub const RULES: i64 = 1;
pub const LINK_LOOKBACK_S: i64 = 30 * 60;
const SLOT_TYPES: [&str; 7] = [
    "baseline",
    "placed",
    "fill",
    "cancelled",
    "completed",
    "collected",
    "cleared",
];

#[derive(Debug)]
pub struct Context<'a> {
    pub exempt: &'a BTreeSet<i64>,
    pub names: BTreeMap<i64, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct State {
    pub next_id: i64,
    pub last_event_id: i64,
    pub last_t: i64,
    pub trading: bool,
    pub slots: IndexMap<i64, Offer>,
    #[serde(serialize_with = "keep_open_lots")]
    pub lots: IndexMap<i64, VecDeque<Lot>>,
    pub notes: IndexMap<String, i64>,
    #[serde(default)]
    pub forgotten: Vec<Forgotten>,
    /// Orders closed by another PC's stale memory of their slot, until the slot's next event.
    #[serde(default)]
    pub stale: IndexMap<i64, Offer>,
    #[serde(default)]
    pub rules: i64,
}

impl Default for State {
    fn default() -> Self {
        Self {
            next_id: 1,
            last_event_id: 0,
            last_t: 0,
            trading: false,
            slots: IndexMap::new(),
            lots: IndexMap::new(),
            notes: IndexMap::new(),
            forgotten: Vec::new(),
            stale: IndexMap::new(),
            rules: RULES,
        }
    }
}

fn keep_open_lots<S: Serializer>(
    lots: &IndexMap<i64, VecDeque<Lot>>,
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    s.collect_map(lots.iter().filter(|(_, v)| !v.is_empty()))
}

impl State {
    fn note(&mut self, issue: &str) {
        *self.notes.entry(issue.to_owned()).or_default() += 1;
    }

    fn lot_id(&mut self) -> Result<i64> {
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or(Error::Overflow)?;
        Ok(id)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Offer {
    pub id: i64,
    pub slot: i64,
    pub side: String,
    pub item_id: i64,
    pub price: i64,
    pub total: i64,
    pub placed_t: Option<i64>,
    pub first_t: i64,
    pub last_t: i64,
    pub done: i64,
    pub spent: i64,
    pub done_before: i64,
    pub spent_before: i64,
    pub ended: Option<String>,
    pub ended_t: Option<i64>,
    pub cleared_t: Option<i64>,
    pub unobserved: bool,
    pub opening: bool,
    /// When a logged-in PC last saw this order. What a PC finds at its login does not count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seen_t: Option<i64>,
}

impl Offer {
    fn open(id: i64, event: &Value, opening: bool) -> Self {
        let t = event.int("t");
        Self {
            id,
            slot: event.int("slot"),
            side: event.text("side").to_owned(),
            item_id: event.int("itemId"),
            price: event.int("price"),
            total: event.int("total"),
            placed_t: (event["type"] == "placed").then_some(t),
            first_t: t,
            last_t: t,
            done: 0,
            spent: 0,
            done_before: 0,
            spent_before: 0,
            ended: None,
            ended_t: None,
            cleared_t: None,
            unobserved: false,
            opening,
            seen_t: None,
        }
    }

    /// A "placed" found at a login can be the order that another PC has followed.
    fn continues(&self, event: &Value) -> bool {
        (event["type"] != "placed" || event.yes("offline"))
            && event["side"] == self.side
            && event["itemId"] == self.item_id
            && event["price"] == self.price
            && event["total"] == self.total
            && event.int("done") >= self.done
            && event.int("spent") >= self.spent
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Lot {
    pub id: i64,
    pub qty: i64,
    pub cost: Option<i64>,
    pub t: i64,
    pub offer: Option<i64>,
    pub placed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partial_doses: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub partial_cost: Option<i64>,
}

impl Lot {
    /// Preserve the entire remaining basis, including rounding remainders.
    fn consume(&mut self, qty: i64) -> Option<i64> {
        let cost = self.cost.map(|c| share(c, self.qty, 0, qty));
        self.qty -= qty;
        if let (Some(left), Some(cost)) = (&mut self.cost, cost) {
            *left -= cost;
        }
        cost
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Forgotten {
    pub t: i64,
    pub item_id: i64,
    pub qty: i64,
    pub cost: Option<i64>,
}

#[derive(Debug)]
pub struct Fill {
    pub fill_id: i64,
    pub event_id: i64,
    pub offer_id: i64,
    pub side: String,
    pub item_id: i64,
    pub ts: i64,
    pub low_ts: Option<i64>,
    pub qty: i64,
    pub gp: i64,
    pub gp_known: bool,
    pub basis: &'static str,
}

#[derive(Debug)]
pub struct Trip {
    pub sell_fill_id: i64,
    pub seq: i64,
    pub item_id: i64,
    pub qty: i64,
    pub lot_id: Option<i64>,
    pub buy_offer_id: Option<i64>,
    pub sell_offer_id: i64,
    pub cost_gp: Option<i64>,
    pub gross_gp: Option<i64>,
    pub tax_gp: Option<i64>,
    pub profit_gp: Option<i64>,
    pub bought_ts: Option<i64>,
    pub buy_placed_ts: Option<i64>,
    pub sold_ts: i64,
}

#[derive(Debug)]
pub struct Decant {
    pub event_id: i64,
    pub seq: i64,
    pub kind: &'static str,
    pub item_id: i64,
    pub lot_id: i64,
    pub buy_offer_id: Option<i64>,
    pub qty: i64,
    pub cost_gp: Option<i64>,
    pub ts: i64,
}

#[derive(Debug, Default)]
pub struct Changes {
    pub offers: IndexMap<i64, Offer>,
    pub fills: Vec<Fill>,
    pub trips: Vec<Trip>,
    pub decants: Vec<Decant>,
}

/// Accept validated event pairs, plus owner forget entries (which have no event id).
pub fn fold<'a>(
    state: &mut State,
    events: impl IntoIterator<Item = (Option<i64>, &'a Value)>,
    ctx: &Context<'_>,
) -> Result<Changes> {
    let mut changes = Changes::default();
    for (id, event) in events {
        if let Some(id) = id {
            apply(state, &mut changes, id, event, ctx)?;
            state.last_event_id = state.last_event_id.max(id);
        } else {
            forget(state, event);
        }
        state.last_t = state.last_t.max(event.int("t"));
    }
    Ok(changes)
}

pub fn ge_item(id: i64, names: &BTreeMap<i64, String>) -> Option<i64> {
    [id, id - 1].into_iter().find(|k| names.contains_key(k))
}

pub fn doses(item: i64, names: &BTreeMap<i64, String>) -> Option<i64> {
    let suffix = names.get(&item)?.strip_suffix(')')?.rsplit_once('(')?.1;
    if suffix.len() != 1 {
        return None;
    }
    suffix.parse::<i64>().ok().filter(|&n| n > 0)
}

fn apply(st: &mut State, ch: &mut Changes, id: i64, e: &Value, ctx: &Context<'_>) -> Result<()> {
    let kind = e.text("type");
    if kind == "decant" {
        st.trading = true;
        return decant(st, ch, id, e, ctx);
    }
    if !SLOT_TYPES.contains(&kind) {
        return Ok(());
    }
    let opening = kind == "baseline" && !st.trading;
    st.trading |= kind != "baseline";
    let t = e.int("t");
    let slot = e.int("slot");
    let done = e.int("done");
    let spent = e.int("spent");
    // A stale clear is undone only by the slot's very next event sighting the same order.
    if let Some(mut offer) = st.stale.shift_remove(&slot)
        && kind == "placed"
        && !st.slots.contains_key(&slot)
        && offer.continues(e)
    {
        offer.unobserved = false;
        offer.cleared_t = None;
        st.slots.insert(slot, offer);
        st.note("seen_by_two_pcs");
    }
    if st.slots.get(&slot).is_some_and(|offer| !offer.continues(e)) {
        let mut old = st.slots.shift_remove(&slot).unwrap();
        old.unobserved = true;
        old.cleared_t = Some(t);
        if kind == "cleared" && e.yes("unobserved") {
            st.stale.insert(slot, old.clone());
        }
        ch.offers.insert(old.id, old);
    }
    let (mut own_qty, mut own_gp) = if kind == "fill" {
        (e.int("qty"), e.int("gp"))
    } else {
        (0, 0)
    };
    let mut offer = if let Some(current) = st.slots.get(&slot) {
        current.clone()
    } else {
        if kind == "cleared" {
            st.note("cleared_unknown_offer");
            return Ok(());
        }
        let mut new = Offer::open(id, e, opening);
        if done < own_qty || spent < own_gp {
            st.note("fill_exceeds_counters");
            own_qty = done;
            own_gp = spent;
        }
        new.done_before = done - own_qty;
        new.spent_before = spent - own_gp;
        if new.done_before > 0 {
            if !opening || new.side == "buy" {
                let basis = if opening { "opening" } else { "gap" };
                fill(
                    st,
                    ch,
                    ctx,
                    &new,
                    id,
                    new.done_before,
                    new.spent_before,
                    t,
                    new.placed_t,
                    basis,
                )?;
            }
        } else if new.spent_before > 0 {
            st.note("spend_without_fill");
        }
        new.done = new.done_before;
        new.spent = new.spent_before;
        new
    };
    let gap_qty = done - offer.done - own_qty;
    let gap_gp = spent - offer.spent - own_gp;
    if gap_qty < 0 || gap_gp < 0 {
        // Cumulative counters outrank a contradictory delta.
        st.note("fill_disagrees_with_counters");
        own_qty = done - offer.done;
        own_gp = spent - offer.spent;
    } else if gap_qty > 0 {
        fill(
            st,
            ch,
            ctx,
            &offer,
            id,
            gap_qty,
            gap_gp,
            t,
            Some(offer.last_t),
            // A "placed" gets here only as a second sighting of an order: it filled while
            // no PC was watching.
            if kind == "placed" { "offline" } else { "gap" },
        )?;
    } else if gap_gp > 0 {
        st.note("spend_without_fill");
    }
    if own_qty > 0 {
        let (low, basis) = if e.yes("offline") {
            // Another PC may have seen the order after this one logged out.
            let since = e["since"]
                .as_i64()
                .map(|since| since.max(offer.seen_t.unwrap_or(since)));
            (since, "offline")
        } else {
            (None, "exact")
        };
        fill(st, ch, ctx, &offer, id, own_qty, own_gp, t, low, basis)?;
    }
    offer.done = done;
    offer.spent = spent;
    offer.last_t = t;
    if !e.yes("offline") {
        offer.seen_t = Some(t);
    }
    // What a PC finds at its login does not move an end that another PC saw happen.
    if matches!(kind, "completed" | "cancelled") && !(e.yes("offline") && offer.ended.is_some()) {
        offer.ended = Some(kind.to_owned());
        offer.ended_t = Some(t);
    }
    if kind == "cleared" {
        offer.unobserved |= e.yes("unobserved");
        offer.cleared_t = Some(t);
        st.slots.shift_remove(&slot);
    } else {
        st.slots.insert(slot, offer.clone());
    }
    ch.offers.insert(offer.id, offer);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn fill(
    st: &mut State,
    ch: &mut Changes,
    ctx: &Context<'_>,
    offer: &Offer,
    event_id: i64,
    qty: i64,
    gp: i64,
    t: i64,
    low: Option<i64>,
    basis: &'static str,
) -> Result<()> {
    let fill_id = st.lot_id()?;
    let bound = i128::from(offer.price) * i128::from(qty);
    let known = gp > 0
        && if offer.side == "buy" {
            i128::from(gp) <= bound
        } else {
            i128::from(gp) >= bound
        };
    if !known {
        st.note("gp_outside_limit");
    }
    let fill = Fill {
        fill_id,
        event_id,
        offer_id: offer.id,
        side: offer.side.clone(),
        item_id: offer.item_id,
        ts: t / 1000,
        low_ts: low.map(|v| v / 1000),
        qty,
        gp,
        gp_known: known,
        basis,
    };
    if offer.side == "buy" {
        st.lots.entry(offer.item_id).or_default().push_back(Lot {
            id: fill_id,
            qty,
            cost: known.then_some(gp),
            t,
            offer: Some(offer.id),
            placed: Some(offer.placed_t.unwrap_or(offer.first_t)),
            partial_doses: None,
            partial_cost: None,
        });
    } else {
        sell(st, ch, ctx, offer, &fill)?;
    }
    ch.fills.push(fill);
    Ok(())
}

fn sell(
    st: &mut State,
    ch: &mut Changes,
    ctx: &Context<'_>,
    offer: &Offer,
    fill: &Fill,
) -> Result<()> {
    let item = offer.item_id;
    let priced = resale_supported(item).is_none();
    let unit_tax = fill
        .gp_known
        .then(|| tax(average_price(fill.gp, fill.qty), ctx.exempt.contains(&item)));
    let listed = offer.placed_t.unwrap_or(offer.first_t);
    let mut paired = 0;
    let mut seq = 0;
    while paired < fill.qty {
        let mut take = fill.qty - paired;
        let mut cost = None;
        let mut matched = None;
        if let Some(lots) = st.lots.get_mut(&item)
            && let Some(lot) = lots.front_mut().filter(|v| v.t <= listed)
        {
            take = take.min(lot.qty);
            cost = lot.consume(take);
            matched = Some(lot.clone());
            if lot.qty == 0 {
                lots.pop_front();
            }
        }
        let gross = fill
            .gp_known
            .then(|| share(fill.gp, fill.qty, paired, take));
        let taxes = unit_tax
            .map(|unit| unit.checked_mul(take).ok_or(Error::Overflow))
            .transpose()?;
        let profit = match (priced, gross, taxes, cost) {
            (true, Some(g), Some(t), Some(c)) => Some(
                g.checked_sub(t)
                    .and_then(|net| net.checked_sub(c))
                    .ok_or(Error::Overflow)?,
            ),
            _ => None,
        };
        let lot = matched.as_ref();
        ch.trips.push(Trip {
            sell_fill_id: fill.fill_id,
            seq,
            item_id: item,
            qty: take,
            lot_id: lot.map(|v| v.id),
            buy_offer_id: lot.and_then(|v| v.offer),
            sell_offer_id: offer.id,
            cost_gp: cost,
            gross_gp: gross,
            tax_gp: taxes,
            profit_gp: profit,
            bought_ts: lot.map(|v| v.t / 1000),
            buy_placed_ts: lot.and_then(|v| v.placed).map(|t| t / 1000),
            sold_ts: fill.ts,
        });
        paired += take;
        seq += 1;
    }
    Ok(())
}

/// Leave the oldest listed units in place, then drop the requested units with
/// no realised result. Any remaining newer lots continue to back inventory.
fn forget(st: &mut State, event: &Value) {
    let id = event.int("itemId");
    let mut skip: i64 = st
        .slots
        .values()
        .filter(|o| o.side == "sell" && o.item_id == id && o.ended.is_none())
        .map(|o| o.total - o.done)
        .sum();
    let mut left = event.int("qty");
    if let Some(lots) = st.lots.get_mut(&id) {
        for lot in lots.iter_mut() {
            if left == 0 {
                break;
            }
            let free = lot.qty - skip;
            skip = (-free).max(0);
            let take = free.clamp(0, left);
            if take > 0 {
                st.forgotten.push(Forgotten {
                    t: event.int("t"),
                    item_id: id,
                    qty: take,
                    cost: lot.consume(take),
                });
                left -= take;
            }
        }
        lots.retain(|v| v.qty > 0);
    }
    if left > 0 {
        st.note("forget_beyond_lots");
    }
}

type Part = (i64, i64, i64);

fn parts(items: &[Value], ctx: &Context<'_>, total: i64) -> Option<Vec<Part>> {
    let mut count = 0i128;
    let mut parts = Vec::new();
    for item in items {
        let id = ge_item(item.int("id"), &ctx.names)?;
        let per = doses(id, &ctx.names)?;
        let units = item.int("quantity");
        count += i128::from(per) * i128::from(units);
        parts.push((id, per, units));
    }
    (count == i128::from(total)).then_some(parts)
}

fn decant(st: &mut State, ch: &mut Changes, id: i64, e: &Value, ctx: &Context<'_>) -> Result<()> {
    let total = e.int("doses");
    let (Some(inputs), Some(outputs)) = (
        parts(e.list("from"), ctx, total),
        parts(e.list("to"), ctx, total),
    ) else {
        st.note("decant_unreadable");
        return Ok(());
    };
    let t = e.int("t");
    let mut moves = Vec::new();
    let mut known = 0i64;
    let mut cost = 0i64;
    let mut origin = (None, None);
    for (item, per, mut left) in inputs {
        let Some(lots) = st.lots.get_mut(&item) else {
            continue;
        };
        while left > 0 {
            let Some(lot) = lots.front_mut() else {
                break;
            };
            let take = lot.qty.min(left);
            let gp = lot.consume(take);
            if let Some(value) = gp.or(lot.partial_cost) {
                cost = cost.checked_add(value).ok_or(Error::Overflow)?;
                known += lot.partial_doses.unwrap_or(take * per);
                if origin == (None, None) {
                    origin = (lot.offer, lot.placed);
                }
            }
            moves.push(Decant {
                event_id: id,
                seq: moves.len() as i64,
                kind: "consumed",
                item_id: item,
                lot_id: lot.id,
                buy_offer_id: lot.offer,
                qty: take,
                cost_gp: gp,
                ts: t / 1000,
            });
            left -= take;
            if lot.qty == 0 {
                lots.pop_front();
            }
        }
    }

    // Reserve all fully priced units first. A leftover known dose can
    // survive a mixed, unpriced unit and be recovered by a later decant.
    let mut unassigned = known;
    let mut assigned = Vec::new();
    for (item, per, units) in outputs {
        let full = units.min(unassigned / per);
        unassigned -= full * per;
        assigned.push((item, per, full, units - full));
    }
    let mut used = 0;
    for (item, per, full, mut rest) in assigned {
        let mut groups = Vec::new();
        if full > 0 {
            let gp = share(cost, known, used, full * per);
            used += full * per;
            groups.push((full, Some(gp), None, None));
        }
        if rest > 0 && unassigned > 0 {
            let partial = share(cost, known, known - unassigned, unassigned);
            groups.push((1, None, Some(unassigned), Some(partial)));
            rest -= 1;
            unassigned = 0;
        }
        if rest > 0 {
            groups.push((rest, None, None, None));
        }
        for (qty, gp, partial_doses, partial_cost) in groups {
            let lot_id = st.lot_id()?;
            st.lots.entry(item).or_default().push_back(Lot {
                id: lot_id,
                qty,
                cost: gp,
                t,
                offer: origin.0,
                placed: origin.1,
                partial_doses,
                partial_cost,
            });
            moves.push(Decant {
                event_id: id,
                seq: moves.len() as i64,
                kind: "created",
                item_id: item,
                lot_id,
                buy_offer_id: origin.0,
                qty,
                cost_gp: gp,
                ts: t / 1000,
            });
        }
    }
    ch.decants.extend(moves);
    Ok(())
}

fn served_ms(row: &Value) -> i64 {
    row["served_ms"]
        .as_i64()
        .unwrap_or_else(|| row.int("shown_ts") * 1000)
}

/// Link a placed buy to the exact price shown, then to the nearest advice
/// within max(2 gp, 0.5%). A concurrent ML pick disqualifies a bid test.
pub fn link_buy<'a>(
    item: i64,
    price: i64,
    placed: i64,
    shown: impl IntoIterator<Item = &'a Value>,
    covered_from: Option<i64>,
) -> Value {
    let start = placed - LINK_LOOKBACK_S;
    let mut matches: Vec<_> = shown
        .into_iter()
        .filter(|row| {
            let bid = row.int("rec_buy_price");
            let delta = price.abs_diff(bid);
            row["item_id"] == item
                && (start * 1000..(placed + 1) * 1000).contains(&served_ms(row))
                && (delta <= 2 || i128::from(delta) * 200 <= i128::from(bid))
        })
        .collect();
    if matches.is_empty() {
        let status = if covered_from.is_some_and(|t| t <= start) {
            "none"
        } else {
            "unknown"
        };
        return json!({"status":status});
    }
    let exact = matches.iter().any(|r| r["rec_buy_price"] == price);
    if exact {
        matches.retain(|r| r["rec_buy_price"] == price);
    }
    let latest = matches.iter().map(|r| served_ms(r)).max().unwrap();
    let concurrent_ml = |r: &&Value| {
        !r["ml_model"].is_null() && served_ms(r) >= latest - EXPOSURE_INTERVAL_S * 1000
    };
    let ml = matches.iter().any(concurrent_ml);
    if ml {
        matches.retain(concurrent_ml);
    }
    let rank = |r: &&Value| {
        (
            -served_ms(r),
            price.abs_diff(r.int("rec_buy_price")),
            r.int("rec_id"),
            -r.int("shown_ts"),
        )
    };
    let best = *matches.iter().min_by_key(|r| rank(r)).unwrap();
    let mut armed = matches
        .iter()
        .copied()
        .filter(|r| exact && !r["bid_arm"].is_null());
    let (arm, reference, test) = if ml {
        (Value::Null, Value::Null, Value::Null)
    } else if let Some(choice) = armed.clone().min_by_key(rank) {
        let unique = armed.all(|r| r["bid_arm"] == choice["bid_arm"]);
        (
            choice["bid_arm"].clone(),
            choice["bid_ref"].clone(),
            Value::from(i64::from(unique)),
        )
    } else {
        (
            best["bid_arm"].clone(),
            best["bid_ref"].clone(),
            if best["bid_arm"].is_null() {
                Value::Null
            } else {
                0.into()
            },
        )
    };
    let mut result = json!({
        "status":"app","rec_id":best["rec_id"],"mode":best["mode"],"shown_ts":best["shown_ts"],
        "rec_bid":best["rec_buy_price"],"rec_ask":best["rec_sell_price"],"rec_qty":best["rec_qty"],
        "expected_sold_qty":best["expected_sold_qty"],"liquidity_tier":best["liquidity_tier"],
        "bid_arm":arm,"bid_ref":reference,"bid_test":test,
    });
    for key in [
        "forecast_json",
        "shadow_a8",
        "shadow_a8_version",
        "shadow_fill5",
        "shadow_fill5_version",
        "ml_model",
    ] {
        if let Some(value) = best.get(key) {
            result[key] = value.clone();
        }
    }
    result
}
