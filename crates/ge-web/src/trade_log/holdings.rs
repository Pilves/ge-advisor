//! Match observed units to original lots before pricing them. A bank
//! observation loses authority as soon as a later sale might have used it.
use std::collections::{BTreeMap, BTreeSet};

use ge_core::{
    filters::resale_supported,
    positions::market_ask,
    tax::{checked_break_even_ask, net_proceeds},
    verdict::{Call, RELIST_WINDOW_S, SELL_PATIENCE_S, held_call, hold_step, relist_call},
};
use ge_ledger::{Fields, bank_snapshot, bridge_views, offer_ledger::SELL_STATES};
use ge_store::db::row_value;
use rusqlite::{Connection, OptionalExtension};
use serde_json::{Value, json};

use super::{Snapshot, ceil_div, checked};
use crate::{Error, Result};

const LEFTOVER_DIVISOR: i128 = 1000;

pub fn holding_watch_rows(
    snap: &Snapshot<'_>,
    ge: Option<&Value>,
    held: &Value,
) -> Result<(Vec<Value>, Vec<Value>)> {
    let watches = &snap.holding_watches;
    if watches.is_empty() {
        return Ok((vec![], vec![]));
    }
    let carried = held
        .list("rows")
        .iter()
        .filter(|r| watches.contains_key(&r.int("item_id")))
        .map(|r| (r.int("item_id"), r))
        .collect::<BTreeMap<_, _>>();
    let mut banked = BTreeMap::new();
    if carried.len() != watches.len()
        && let Some(bank) = bank_snapshot::load(snap.conn)?
        && (0..=3600).contains(&(snap.now - bank.int("saved_at")))
    {
        let saved = bank.int("saved_at");
        for item in bank.list("items") {
            let id = item.int("item_id");
            if watches.contains_key(&id) && !carried.contains_key(&id) {
                banked.insert(id, item.int("qty"));
            }
        }
        if !banked.is_empty() {
            let mut sales=snap.conn.prepare_cached("SELECT item_id FROM event_fills WHERE side='sell' AND ts>=? UNION
                SELECT l.item_id FROM offer_fill_events f JOIN offer_lifecycles l USING(lifecycle_id)
                WHERE l.side='SELL' AND f.interval_high_ts>=?")?;
            for row in sales.query_map([saved, saved], |r| r.get::<_, i64>(0))? {
                banked.remove(&row?);
            }
            if let Some(ge) = ge.filter(|s| s.int("saved_at") >= saved) {
                for slot in ge
                    .list("slots")
                    .iter()
                    .filter(|s| SELL_STATES.contains(&s.text("state")))
                {
                    banked.remove(&slot.int("item_id"));
                }
            }
        }
    }
    let lots = if banked.is_empty() {
        BTreeMap::new()
    } else {
        bridge_views::split_listed(
            &bridge_views::open_lots(snap.conn)?,
            ge.map(|s| s.list("slots")).unwrap_or_default(),
        )
    };
    let (mut kept, mut plans) = (vec![], vec![]);
    for (&id, watch) in watches {
        let row = carried.get(&id).copied();
        let location = if row.is_some() {
            Some("inventory")
        } else if banked.contains_key(&id) {
            Some("bank")
        } else {
            None
        };
        let qty = row
            .map(|r| r.int("qty"))
            .or_else(|| banked.get(&id).copied());
        let observed = if row.is_some() {
            ge.is_some_and(|s| s.yes("inventory_known"))
        } else {
            location == Some("bank")
        };
        let (cost, units) = if let Some(row) = row {
            (row["cost_gp"].as_i64().unwrap_or(0), row.int("cost_qty"))
        } else {
            let available = lots
                .get(&id)
                .map_or(&[][..], |(_, units, _)| units.as_slice());
            let (matched, _) = bridge_views::take(available, qty.unwrap_or(0), true);
            let cost = checked(
                matched
                    .iter()
                    .filter_map(|l| l.cost_gp)
                    .map(i128::from)
                    .sum(),
            )?;
            let units = matched
                .iter()
                .filter(|l| l.cost_gp.is_some())
                .map(|l| l.qty)
                .sum();
            (cost, units)
        };
        let break_even = if location.is_some() && units != 0 && resale_supported(id).is_none() {
            Some(
                checked_break_even_ask(ceil_div(cost, units), snap.exempt.contains(&id))
                    .ok_or(Error::Overflow)?,
            )
        } else {
            None
        };
        let ask = if location.is_some() {
            market_ask(&snap.recent_buckets(id)?, snap.now)
        } else {
            None
        };
        let mut plan = watch.clone();
        plan["location"] = json!(location);
        plan["qty"] = json!(qty);
        plan["review"] = json!(observed && watch.yes("review"));
        plan["break_even"] = json!(break_even);
        plan["market_15m"] = json!(ask);
        if let Some(row) = row {
            let mut item = row.clone();
            item.as_object_mut()
                .unwrap()
                .extend(plan.as_object().unwrap().clone());
            kept.push(item);
        }
        plans.push(plan);
    }
    plans.sort_by_key(|r| (!r.yes("review"), r.text("name").to_lowercase()));
    Ok((kept, plans))
}

pub(super) fn quoted_ask(conn: &Connection, id: i64, offers: &[i64]) -> Result<Option<i64>> {
    if offers.is_empty() {
        return Ok(None);
    }
    Ok(conn
        .prepare_cached(
            "SELECT min(l.rec_ask) FROM event_offer_links l JOIN event_offers o USING (offer_id)
        WHERE l.status='app' AND o.side='buy' AND o.item_id=?
        AND l.offer_id IN (SELECT value FROM json_each(?))",
        )?
        .query_row((id, serde_json::to_string(offers)?), |r| r.get(0))?)
}

fn apply_costed(row: &mut Value, call: Call, units: i64, exempt: bool) -> Result<()> {
    row["break_even"] = json!(call.break_even);
    row["suggested_ask"] = json!(call.price);
    row["verdict"] = json!(call.verdict);
    row["reasons"] = json!(call.reasons);
    row["note"] = json!(call.note);
    row["basis"] = json!(call.basis);
    if let Some(price) = call.price {
        let profit = i128::from(units) * i128::from(net_proceeds(price, exempt))
            - i128::from(row.int("cost_gp"));
        row["expected_profit_gp"] = json!(checked(profit)?);
    }
    Ok(())
}

pub fn holdings_view(
    snap: &Snapshot<'_>,
    ge: Option<&Value>,
    bankroll: Option<i64>,
) -> Result<Value> {
    let watches = snap
        .holding_watches
        .keys()
        .copied()
        .collect::<BTreeSet<_>>();
    let mut held = bridge_views::holdings(snap.conn, ge, snap.now, &watches)?;
    let (kept, plans) = holding_watch_rows(snap, ge, &held)?;
    held["kept"] = Value::Array(kept);
    held["hold_plans"] = Value::Array(plans);
    let mut rows = std::mem::take(held["rows"].as_array_mut().unwrap());
    rows.retain(|row| !watches.contains(&row.int("item_id")));
    let mut visible = vec![];
    let mut leftovers = vec![];
    for mut row in rows {
        let id = row.int("item_id");
        let (qty, cost_qty) = (row.int("qty"), row.int("cost_qty"));
        let held_since = row["bought_ts"].as_i64();
        let exempt = snap.exempt.contains(&id);
        let buckets = snap.recent_buckets(id)?;
        let call = |qty, cost, ask| {
            held_call(
                qty,
                cost,
                snap.now,
                &buckets,
                snap.recent_ts.is_empty(),
                exempt,
                held_since,
                snap.params,
                ask,
            )
        };
        let market = call(qty, None, None)?;
        row["avg_cost"] = Value::Null;
        row["break_even"] = Value::Null;
        row["suggested_ask"] = Value::Null;
        row["verdict"] = json!(market.verdict);
        row["expected_profit_gp"] = Value::Null;
        row["reasons"] = json!(market.reasons);
        row["note"] = Value::Null;
        row["basis"] = json!(market.basis);
        row["market_ask"] = json!(market.price);
        row["market_15m"] = json!(market_ask(&buckets, snap.now));
        row["age_s"] = json!(held_since.map(|t| snap.now - t));
        if cost_qty > 0 {
            let average = ceil_div(row.int("cost_gp"), cost_qty);
            row["avg_cost"] = json!(average);
            let ids = row
                .list("buy_offer_ids")
                .iter()
                .filter_map(Value::as_i64)
                .collect::<Vec<_>>();
            let costed = call(cost_qty, Some(average), quoted_ask(snap.conn, id, &ids)?)?;
            apply_costed(&mut row, costed, cost_qty, exempt)?;
        }
        let flags = [
            ("partial_cost", row["cost_status"] == "partial"),
            ("unknown_cost", row["cost_status"] == "unknown"),
            ("possibly_sold", row.yes("possibly_sold")),
            ("in_buy_slot", row.int("in_buy_slot_qty") > 0),
        ]
        .into_iter()
        .filter_map(|(name, on)| on.then_some(name))
        .collect::<Vec<_>>();
        row["flags"] = json!(flags);
        let small = market.price.zip(bankroll).is_some_and(|(price, cash)| {
            let value = i128::from(qty) * i128::from(price);
            let paid = i128::from(row["cost_gp"].as_i64().unwrap_or(0));
            cash > 0 && value.max(paid) * LEFTOVER_DIVISOR < i128::from(cash)
        });
        if small {
            leftovers.push(row);
        } else {
            visible.push(row);
        }
    }
    if snap.params.bank_relist {
        apply_banked(snap, &mut visible)?;
        held["banked"] = Value::Array(
            visible
                .iter()
                .filter(|r| waiting_banked(r))
                .cloned()
                .collect(),
        );
    }
    held["rows"] = Value::Array(visible);
    held["leftovers"] = Value::Array(leftovers);
    Ok(held)
}

/// Shorter same-price relists inherit the original listing's patience.
/// Walk backwards iteratively so an arbitrary relist history is safe.
fn banked_from(conn: &Connection, item: i64, mut before: Option<i64>) -> Result<Option<Value>> {
    let mut latest = None::<Value>;
    let mut previous=conn.prepare_cached(
        "SELECT lifecycle_id,limit_price,opened_max_ts,closed_max_ts,state,filled_qty,total_quantity
         FROM offer_lifecycles WHERE side='SELL' AND item_id=?
         AND (? IS NULL OR lifecycle_id<?) ORDER BY lifecycle_id DESC LIMIT 1")?;
    let mut bought = conn.prepare_cached(
        "SELECT 1 FROM offer_lifecycles WHERE side='BUY' AND item_id=? AND filled_qty>0
         AND lifecycle_id>? AND (? IS NULL OR lifecycle_id<?)",
    )?;
    loop {
        let Some(row) = previous
            .query_row((item, before, before), row_value)
            .optional()?
        else {
            return Ok(None);
        };
        let Some(closed) = row["closed_max_ts"].as_i64() else {
            return Ok(None);
        };
        let id = row.int("lifecycle_id");
        let listed = closed - row.int("opened_max_ts");
        if row["state"] != "CANCELLED"
            || row.int("filled_qty") >= row.int("total_quantity")
            || listed < RELIST_WINDOW_S
            || latest
                .as_ref()
                .is_some_and(|lot| lot["ask"] != row["limit_price"])
            || bought.exists((item, id, before, before))?
        {
            return Ok(None);
        }
        latest.get_or_insert_with(
            || json!({"ask":row["limit_price"],"at":closed,"opened":row["opened_max_ts"]}),
        );
        if listed >= SELL_PATIENCE_S {
            return Ok(latest);
        }
        before = Some(id);
    }
}

pub(super) fn is_relist(conn: &Connection, item: i64, lifecycle: i64, price: i64) -> Result<bool> {
    Ok(banked_from(conn, item, Some(lifecycle))?.is_some_and(|lot| lot["ask"] == price))
}

/// Only one qualifying item lists again at a time. Ties prefer time off
/// market and then the lower item id.
fn apply_banked(snap: &Snapshot<'_>, rows: &mut [Value]) -> Result<()> {
    let mut query = snap.conn.prepare_cached(
        "SELECT lifecycle_id,item_id,limit_price FROM offer_lifecycles
        WHERE state='OPEN' AND side='SELL'",
    )?;
    let mut sales = query.query([])?;
    let mut relisting = false;
    while let Some(row) = sales.next()? {
        if is_relist(snap.conn, row.get(1)?, row.get(0)?, row.get(2)?)? {
            relisting = true;
            break;
        }
    }
    let mut ready = vec![];
    for (idx, row) in rows.iter_mut().enumerate() {
        let bought = row["bought_ts"].as_i64();
        if row["verdict"] == "cut"
            || row["cost_status"] != "full"
            || hold_step(snap.params, bought, snap.now).is_some()
        {
            continue;
        }
        let id = row.int("item_id");
        let Some(mut lot) = banked_from(snap.conn, id, None)? else {
            continue;
        };
        if bought.is_none_or(|t| t > lot.int("opened")) {
            continue;
        }
        let (call, score) = relist_call(
            row.int("qty"),
            lot.int("ask"),
            row.int("avg_cost"),
            lot.int("at"),
            snap.now,
            &snap.recent_buckets(id)?,
            snap.recent_ts.is_empty(),
            snap.exempt.contains(&id),
        )?;
        lot["relist"] = json!(false);
        lot["reasons"] = json!(call.reasons);
        if score > 0 {
            ready.push((std::cmp::Reverse(score), lot.int("at"), id, idx, call));
        }
        row["banked"] = lot;
    }
    ready.sort_by_key(|t| (t.0, t.1, t.2));
    for (rank, (_, _, id, idx, call)) in ready.into_iter().enumerate() {
        let row = &mut rows[idx];
        if relisting || rank > 0 {
            row["banked"]["reasons"] =
                json!(["Buyers are paying its ask, and another relist goes first: one at a time."]);
        } else {
            row["banked"]["relist"] = json!(true);
            apply_costed(row, call, row.int("qty"), snap.exempt.contains(&id))?;
        }
    }
    Ok(())
}

pub fn waiting_banked(row: &Value) -> bool {
    row.get("banked").is_some_and(|lot| !lot.yes("relist"))
}

pub(super) fn reserved_sell_slots(
    snap: &Snapshot<'_>,
    ge: &Value,
    bankroll: i64,
    already: &BTreeSet<i64>,
) -> Result<i64> {
    let held = holdings_view(snap, Some(ge), Some(bankroll))?;
    Ok(held
        .list("rows")
        .iter()
        .filter(|r| !waiting_banked(r) && !already.contains(&r.int("item_id")))
        .count() as i64)
}
