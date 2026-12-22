//! Read views use the exact event log while current, otherwise slot diffs.
//! Combining the two would double count sales.
use std::collections::{BTreeMap, BTreeSet};

use crate::{
    Error, Result, bank_snapshot, ge_events,
    offer_ledger::{BUY_STATES, share},
    wire::{Fields, ensure},
};
use ge_core::filters::{self, TRADEABLE_BOND, UNTRADEABLE_BOND};
use indexmap::IndexMap;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const TRADEABLE_LOOKBACK_S: i64 = 24 * 3600;
pub const PROFIT_PERIOD_S: i64 = 7 * 86400;
pub const COINS: [i64; 2] = [995, 13204];
/// How long a cleared slot settles before its units can be called gone.
const SETTLE_S: i64 = 600;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lot {
    pub buy_event_id: i64,
    pub qty: i64,
    pub cost_gp: Option<i64>,
    pub bought_ts: i64,
    pub buy_offer_id: Option<i64>,
}
pub type Lots = BTreeMap<i64, Vec<Lot>>;
pub type SplitLots = BTreeMap<i64, (Vec<Lot>, Vec<Lot>, i64)>;

impl Lot {
    fn part(self, qty: i64, front: bool) -> Self {
        let cost_gp = self.cost_gp.map(|total| {
            let front_cost = share(total, self.qty, 0, if front { qty } else { self.qty - qty });
            if front {
                front_cost
            } else {
                total - front_cost
            }
        });
        Self {
            qty,
            cost_gp,
            ..self
        }
    }
}

/// Split the oldest or newest units. Both outputs remain oldest first.
pub fn take(lots: &[Lot], mut qty: i64, newest: bool) -> (Vec<Lot>, Vec<Lot>) {
    let (mut taken, mut left) = (Vec::new(), Vec::new());
    for idx in 0..lots.len() {
        let lot = lots[if newest { lots.len() - idx - 1 } else { idx }];
        let n = lot.qty.min(qty);
        qty -= n;
        if n > 0 {
            taken.push(lot.part(n, !newest));
        }
        if lot.qty > n {
            left.push(lot.part(lot.qty - n, newest));
        }
    }
    if newest {
        taken.reverse();
        left.reverse();
    }
    (taken, left)
}

pub fn open_lots(conn: &Connection) -> Result<Lots> {
    if let Some(exact) = ge_events::open_lots(conn)? {
        return Ok(exact);
    }
    let mut lots = Lots::new();
    let mut query = conn.prepare_cached(
        "SELECT e.event_id,l.item_id,e.qty_delta,e.spent_delta,e.spend_known,e.interval_high_ts,
                coalesce((SELECT sum(quantity) FROM offer_fill_pairs p
                          WHERE p.buy_event_id=e.event_id),0) AS paired
         FROM offer_fill_events e JOIN offer_lifecycles l USING(lifecycle_id)
         WHERE l.side='BUY' ORDER BY e.interval_high_ts,e.event_id",
    )?;
    let mut rows = query.query([])?;
    while let Some(row) = rows.next()? {
        let qty: i64 = row.get(2)?;
        let paired: i64 = row.get(6)?;
        if qty <= paired {
            continue;
        }
        let total: i64 = row.get(3)?;
        lots.entry(row.get(1)?).or_default().push(Lot {
            buy_event_id: row.get(0)?,
            qty: qty - paired,
            cost_gp: row
                .get::<_, bool>(4)?
                .then(|| total - share(total, qty, 0, paired)),
            bought_ts: row.get(5)?,
            buy_offer_id: None,
        });
    }
    Ok(lots)
}

pub fn listed_quantities(slots: &[Value]) -> BTreeMap<i64, i64> {
    let mut listed = BTreeMap::new();
    for s in slots.iter().filter(|s| s["state"] == "SELLING") {
        *listed.entry(s.int("item_id")).or_default() += s.int("qty") - s.int("filled");
    }
    listed
}

pub fn split_listed(lots: &Lots, slots: &[Value]) -> SplitLots {
    let listed = listed_quantities(slots);
    let mut out = SplitLots::new();
    for (&id, rows) in lots {
        let count = listed.get(&id).copied().unwrap_or_default();
        let (backing, held) = take(rows, count, false);
        out.insert(id, (backing, held, count));
    }
    for (id, count) in listed {
        out.entry(id).or_insert_with(|| (vec![], vec![], count));
    }
    out
}

pub fn dismiss(conn: &Connection, id: i64, quantity: i64, now: i64) -> Result<()> {
    ensure(quantity > 0, "quantity must be a whole number > 0")?;
    conn.execute(
        "INSERT INTO holding_dismissals(item_id,quantity,dismissed_at) VALUES (?,?,?)
         ON CONFLICT(item_id) DO UPDATE SET quantity=excluded.quantity,dismissed_at=excluded.dismissed_at",
        [id,quantity,now])?;
    Ok(())
}

pub fn restore(conn: &Connection, id: i64) -> Result<bool> {
    Ok(conn.execute("DELETE FROM holding_dismissals WHERE item_id=?", [id])? > 0)
}

fn names(conn: &Connection) -> Result<BTreeMap<i64, String>> {
    Ok(conn
        .prepare_cached("SELECT item_id,name FROM items")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?)
}

fn name(items: &BTreeMap<i64, String>, id: i64) -> String {
    items
        .get(&id)
        .cloned()
        .unwrap_or_else(|| format!("Item {id}"))
}

fn carried_item(item: &Value, items: &BTreeMap<i64, String>) -> Option<i64> {
    let id = item.int("item_id");
    if id == UNTRADEABLE_BOND {
        return None;
    }
    if items.contains_key(&id) {
        return Some(id);
    }
    // A noted stack can be one id higher. Require a corroborating item name.
    let actual = item["name"].as_str()?.to_lowercase();
    // A free world names a members' item "... (Members)".
    let actual = actual.strip_suffix(" (members)").unwrap_or(&actual);
    let listed = items.get(&(id - 1))?.to_lowercase();
    (!actual.is_empty() && (listed == actual || listed.starts_with(&format!("{actual} ("))))
        .then_some(id - 1)
}

fn basis(lots: &[Lot]) -> Result<(i64, Option<i64>)> {
    let mut count = 0i64;
    let mut cost = 0i64;
    for lot in lots {
        if let Some(gp) = lot.cost_gp {
            count = count.checked_add(lot.qty).ok_or(Error::Overflow)?;
            cost = cost.checked_add(gp).ok_or(Error::Overflow)?;
        }
    }
    Ok((count, (count != 0).then_some(cost)))
}

/// When each item last left a GE slot: its logged clearing, or `seen_at` when the snapshot shows
/// an offer's slot emptied or reused before the log has said so.
fn left_slot(conn: &Connection, slots: &[Value], seen_at: i64) -> Result<BTreeMap<i64, i64>> {
    let mut left = BTreeMap::new();
    let mut offers =
        conn.prepare_cached("SELECT item_id,slot,side,cleared_ts,price,total FROM event_offers")?;
    let mut rows = offers.query([])?;
    while let Some(row) = rows.next()? {
        let (item, slot, side): (i64, i64, String) = (row.get(0)?, row.get(1)?, row.get(2)?);
        let (price, total): (i64, i64) = (row.get(4)?, row.get(5)?);
        let cleared = row.get::<_, Option<i64>>(3)?.or_else(|| {
            let held = slots.iter().any(|s| {
                s.int("slot") == slot
                    && s.int("item_id") == item
                    && s.int("price") == price
                    && s.int("qty") == total
                    && s.text("state") != "EMPTY"
                    && BUY_STATES.contains(&s.text("state")) == (side == "buy")
            });
            (!held).then_some(seen_at)
        });
        if let Some(at) = cleared {
            let last = left.entry(item).or_insert(at);
            *last = at.max(*last);
        }
    }
    Ok(left)
}

pub fn holdings(
    conn: &Connection,
    ge: Option<&Value>,
    now: i64,
    include: &BTreeSet<i64>,
) -> Result<Value> {
    let slots = ge.map(|g| g.list("slots")).unwrap_or_default();
    let split = split_listed(&open_lots(conn)?, slots);
    let inventory = ge
        .filter(|g| g.yes("inventory_loaded"))
        .and_then(|g| g["inventory"].as_array());
    let mut forgotten = ge_events::forgotten(conn)?;
    let names = if inventory.is_some() || !forgotten.is_empty() {
        names(conn)?
    } else {
        BTreeMap::new()
    };
    for row in &mut forgotten {
        row["name"] = name(&names, row.int("item_id")).into();
    }
    let Some(inventory) = inventory else {
        return Ok(
            json!({"source":"none","inventory_age_s":null,"rows":[],"unrecognised":[],
            "not_carried":null,"gone":{},"gone_rows":[],"forgotten":forgotten}),
        );
    };
    let mut carried = IndexMap::<i64, i64>::new();
    let mut unrecognised = Vec::new();
    for item in inventory {
        if COINS.contains(&item.int("item_id")) {
            continue;
        }
        if let Some(id) = carried_item(item, &names) {
            *carried.entry(id).or_default() += item.int("qty");
        } else {
            unrecognised.push(json!({"item_id":item["item_id"],"qty":item["qty"]}));
        }
    }
    // Units waiting in a slot: bought and not collected, or a cancelled sell's remainder.
    let mut in_slots = BTreeMap::<i64, i64>::new();
    for slot in slots {
        let state = slot.text("state");
        let qty = if BUY_STATES.contains(&state) {
            slot.int("filled")
        } else if state == "CANCELLED_SELL" {
            slot.int("qty") - slot.int("filled")
        } else {
            continue;
        };
        *in_slots.entry(slot.int("item_id")).or_default() += qty;
    }
    let mut banked = BTreeSet::<i64>::new();
    if let Some(bank) = bank_snapshot::load(conn)? {
        banked.extend(bank.list("items").iter().map(|r| r.int("item_id")));
    }
    if banked.contains(&UNTRADEABLE_BOND) {
        banked.insert(TRADEABLE_BOND);
    }
    // Units collected to the bank look gone until the bank is seen again, and the inventory's
    // own age is unknown, so a clearing has to be some minutes old too.
    let seen_at = ge.map_or(now, |g| g.int("saved_at"));
    let left = left_slot(conn, slots, seen_at)?;
    let bank_at = bank_snapshot::load(conn)?.map(|bank| bank.int("saved_at"));
    let mut awaiting_bank = 0;
    let mut gone = BTreeMap::new();
    let mut gone_rows = Vec::new();
    for (&id, (_, held, _)) in &split {
        // A sequence of large decants can exceed one SQLite integer even
        // though each individual lot passed validation.
        let mut extra = crate::profit::checked(held.iter().map(|lot| i128::from(lot.qty)).sum())?
            - carried.get(&id).copied().unwrap_or_default()
            - in_slots.get(&id).copied().unwrap_or_default();
        if id == TRADEABLE_BOND {
            extra -= inventory
                .iter()
                .filter(|i| i["item_id"] == UNTRADEABLE_BOND)
                .map(|i| i.int("qty"))
                .sum::<i64>();
        }
        if extra > 0 && !banked.contains(&id) {
            if let Some(&left) = left.get(&id) {
                if bank_at.is_none_or(|at| at <= left) {
                    // Without any bank view yet, "open your bank" may be advice that can't work.
                    awaiting_bank += i64::from(bank_at.is_some());
                    continue;
                }
                if seen_at - left < SETTLE_S {
                    continue;
                }
            }
            gone.insert(id, extra);
            let (qty, cost) = basis(&take(held, extra, false).0)?;
            gone_rows.push(json!({"item_id":id,"name":name(&names,id),"qty":extra,"cost_gp":cost,"cost_qty":qty}));
        }
    }
    gone_rows.sort_by_key(|r| r.text("name").to_lowercase());
    let dismissed = conn
        .prepare_cached("SELECT item_id,quantity FROM holding_dismissals")?
        .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)))?
        .collect::<rusqlite::Result<BTreeMap<_, _>>>()?;
    let ids = serde_json::to_string(&carried.keys().collect::<Vec<_>>())?;
    let tradeable = conn
        .prepare_cached(
            "SELECT DISTINCT b.item_id FROM bucket_1h b JOIN items i USING(item_id)
         WHERE b.ts>=? AND b.item_id IN (SELECT value FROM json_each(?))
         AND b.high_vol>0 AND b.low_vol>0",
        )?
        .query_map(params![now - TRADEABLE_LOOKBACK_S, ids], |r| r.get(0))?
        .collect::<rusqlite::Result<BTreeSet<i64>>>()?;
    let mut rows = Vec::new();
    for (id, qty) in carried {
        if !include.contains(&id) && (!tradeable.contains(&id) || dismissed.get(&id) == Some(&qty))
        {
            continue;
        }
        let (held, listed) = split
            .get(&id)
            .map_or((&[][..], 0), |(_, lots, n)| (lots.as_slice(), *n));
        let matched = if filters::resale_supported(id).is_some() {
            vec![]
        } else {
            take(held, qty, true).0
        };
        let (cost_qty, cost_gp) = basis(&matched)?;
        let status = if cost_qty == qty {
            "full"
        } else if cost_qty > 0 {
            "partial"
        } else {
            "unknown"
        };
        let offers = matched
            .iter()
            .filter(|lot| lot.cost_gp.is_some())
            .filter_map(|lot| lot.buy_offer_id)
            .collect::<BTreeSet<_>>();
        rows.push(json!({"item_id":id,"qty":qty,"listed_qty":listed,"cost_qty":cost_qty,"cost_gp":cost_gp,
            "cost_status":status,"bought_ts":matched.iter().map(|lot|lot.bought_ts).min(),"buy_offer_ids":offers,
            "in_buy_slot_qty":0,"possibly_sold":false,"name":name(&names,id)}));
    }
    rows.sort_by_key(|r| r.text("name").to_lowercase());
    let mut out = json!({"source":"inventory","inventory_age_s":now-ge.unwrap().int("saved_at"),"rows":rows,
        "unrecognised":unrecognised,"not_carried":gone.len(),"gone":gone,"gone_rows":gone_rows,"forgotten":forgotten});
    if awaiting_bank > 0 {
        out["awaiting_bank"] = awaiting_bank.into();
    }
    Ok(out)
}

mod reports;
pub use reports::{GAP_WINDOW_S, SILENT_MIN_S, flip_profit, log_gaps, profit_report};
