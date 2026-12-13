//! Private data for one visit. Future proceeds and pending collections are
//! never spendable. Read slots, inventory and allowance from the same snapshot.

use crate::{Error, Result, checkin_market::Chart, screener};
use ge_core::{
    checkins::HOUR,
    filters::{TRADEABLE_BOND, UNTRADEABLE_BOND},
    tax::{self, TAX_RATE_PERCENT},
    visit_rank::{self, Model},
    visit_sizes::{self, Order},
};
use ge_ledger::{bridge_views, ge_bridge, ge_events, holding_watch, membership, offer_ledger};
use ge_store::{db, ignore_list, prices::PRICE_MAX_AGE_S, settings};
use rusqlite::{Connection, OptionalExtension};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

const BONDS: [i64; 2] = [TRADEABLE_BOND, UNTRADEABLE_BOND];
pub const PRICE_STEP: i64 = (100 + TAX_RATE_PERCENT - 1) / TAX_RATE_PERCENT;

#[derive(Debug, Default, Serialize)]
pub struct Account {
    pub snapshot: Option<i64>,
    pub expires: Option<i64>,
    pub reason: Option<&'static str>,
    pub cash: i64,
    pub bank: Option<i64>,
    pub capital: i64,
    pub free: i64,
    pub reserved: i64,
    pub tasks: Vec<Task>,
    #[serde(skip)]
    pub excluded: BTreeSet<i64>,
    #[serde(skip)]
    pub used: BTreeMap<i64, i64>,
    pub preview: i64,
}

#[derive(Debug, Default, Serialize)]
pub struct Task {
    pub slot: Option<i64>,
    pub item: i64,
    pub state: String,
    pub price: Option<i64>,
    pub age: Option<i64>,
    pub due: Option<i64>,
    pub qty: i64,
    pub filled: Option<i64>,
    pub action: &'static str,
    #[serde(flatten)]
    pub sale: Sale,
}

#[derive(Debug, Default, PartialEq, Eq, Serialize)]
pub struct Sale {
    pub ask: Option<i64>,
    pub floor: Option<i64>,
    pub profit: Option<i64>,
}

pub struct Policy<'a> {
    pub method: &'a str,
    pub model: Option<&'a Model>,
    pub preview: Option<i64>,
    pub sizing: &'a str,
    pub seconds: i64,
    pub skip_cheap: bool,
}

fn int(value: &Value, key: &str) -> Result<i64> {
    value[key]
        .as_i64()
        .ok_or(Error::Corrupt("Missing account field"))
}

fn checked(n: i128) -> Result<i64> {
    i64::try_from(n).map_err(|_| Error::Overflow)
}

/// Recent oversized bids, including cancellations and zero fills. An
/// observed sale belongs only to its linked purchase.
pub fn standing_history(conn: &Connection, now: i64) -> Result<Vec<Value>> {
    let start = now - 14 * 86400;
    let mut stmt = conn.prepare(
        "WITH bids AS (
            SELECT o.offer_id,o.item_id,i.name,i.buy_limit,o.price,o.total,o.done,
                   o.placed_ts,o.ended,o.unobserved
              FROM event_offers o JOIN items i USING(item_id)
             WHERE o.side='buy' AND o.opening=0 AND o.placed_ts>? AND o.placed_ts<=?
               AND o.item_id NOT IN (?,?) AND i.buy_limit>0 AND o.total>i.buy_limit
             ORDER BY o.placed_ts DESC,o.offer_id DESC LIMIT 8
        ), sales AS (
            SELECT buy_offer_id,item_id,sum(qty) AS sold,
                   CASE WHEN count(*)=count(profit_gp) THEN sum(profit_gp) END AS profit
              FROM event_trips
             WHERE sold_ts>? AND sold_ts<=? AND buy_offer_id IN (SELECT offer_id FROM bids)
             GROUP BY buy_offer_id,item_id
        )
        SELECT b.*,s.sold,s.profit FROM bids b LEFT JOIN sales s
            ON b.offer_id=s.buy_offer_id AND b.item_id=s.item_id
        ORDER BY b.placed_ts DESC,b.offer_id DESC",
    )?;
    Ok(stmt
        .query_map(
            [start, now, TRADEABLE_BOND, UNTRADEABLE_BOND, start, now],
            db::row_value,
        )?
        .collect::<rusqlite::Result<_>>()?)
}

pub fn benchmark(conn: &Connection, now: i64, visits: i64) -> Result<Value> {
    let price=conn.query_row(
        "SELECT high,high_time FROM latest WHERE item_id=? AND high>0 AND high_time BETWEEN ? AND ?",
        [TRADEABLE_BOND,now-PRICE_MAX_AGE_S,now],|row|Ok((row.get::<_,i64>(0)?,row.get::<_,i64>(1)?))).optional()?;
    let (count, known, net): (i64, i64, Option<i64>) = conn.query_row(
        "SELECT count(*),count(profit_gp),sum(profit_gp) FROM event_trips
         WHERE item_id NOT IN (?,?) AND sold_ts>? AND sold_ts<=?",
        [TRADEABLE_BOND, UNTRADEABLE_BOND, now - 14 * 86400, now],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )?;
    let plan = membership::load(conn)?;
    let renewal = plan
        .as_ref()
        .map(|plan| membership::view(conn, plan, now))
        .transpose()?;
    let days = renewal
        .as_ref()
        .map(|v| int(v, "days"))
        .transpose()?
        .unwrap_or(14);
    let bonds = plan
        .as_ref()
        .map(|v| int(v, "bonds"))
        .transpose()?
        .unwrap_or(1);
    if visits < 1 || days < 1 {
        return Err(Error::Corrupt("Invalid visit schedule"));
    }
    let need = |times: i64| -> Result<Option<i64>> {
        let divisor = i128::from(days) * i128::from(times);
        price
            .map(|(price, _)| {
                checked((i128::from(price) * i128::from(bonds) + divisor - 1) / divisor)
            })
            .transpose()
    };
    Ok(json!({
        "days":days,"bonds":bonds,"price":price.map(|v|v.0),"seen":price.map(|v|v.1),
        "daily":need(1)?,"per_visit":need(visits)?,"net":net,"unknown":count-known,
        "renewal":renewal,"recent":standing_history(conn,now)?,"event_log_current":ge_events::active(conn)?,
    }))
}

pub fn pause_reason(
    conn: &Connection,
    ge: Option<&Value>,
    now: i64,
) -> Result<Option<&'static str>> {
    let Some(ge) = ge.filter(|g| g["fresh"] == true) else {
        return Ok(Some(
            "Log in and open the GE to refresh your offers and cash.",
        ));
    };
    if ["slots_known", "inventory_known", "cash_known"]
        .iter()
        .any(|k| ge[*k] != true)
    {
        return Ok(Some(
            "Waiting for GE Bridge to confirm all eight slots, your inventory and cash.",
        ));
    }
    let changes = ge_events::unconfirmed_buys(conn, Some(ge), now)?;
    if changes.waiting || !changes.slots.is_empty() {
        return Ok(Some(
            "A new buy is ahead of the saved board. Refresh after GE Bridge catches up.",
        ));
    }
    Ok(None)
}

pub fn last_cash(conn: &Connection, now: i64) -> Result<i64> {
    Ok(conn.query_row(
        "SELECT inventory_cash FROM cash_series WHERE inventory_cash IS NOT NULL AND ts<=? ORDER BY ts DESC LIMIT 1",
        [now],|r|r.get(0)).optional()?.filter(|&v|v!=0).unwrap_or(settings::DEFAULT_OPENING_LIQUID))
}

/// Do not attribute an older offer's age to a reused slot.
pub fn slot_age(life: Option<&Value>, slot: &Value, now: i64) -> Option<i64> {
    let life = life?;
    let side = if offer_ledger::BUY_STATES.contains(&slot["state"].as_str()?) {
        "BUY"
    } else {
        "SELL"
    };
    if life["item_id"] != slot["item_id"]
        || life["limit_price"] != slot["price"]
        || life["total_quantity"] != slot["qty"]
        || life["side"] != side
    {
        return None;
    }
    now.checked_sub(life["opened_max_ts"].as_i64()?)
}

pub fn listing_cost(split: &bridge_views::SplitLots, item: i64, qty: i64) -> Result<Option<i64>> {
    let Some((lots, _, listed)) = split.get(&item) else {
        return Ok(None);
    };
    if qty <= 0
        || qty != *listed
        || lots.iter().map(|lot| i128::from(lot.qty)).sum::<i128>() != i128::from(qty)
    {
        return Ok(None);
    }
    lots.iter()
        .map(|lot| lot.cost_gp.map(i128::from))
        .sum::<Option<i128>>()
        .map(checked)
        .transpose()
}

pub fn sale(chart: &Chart, recipe: &str, item: i64, qty: i64, cost: Option<i64>) -> Result<Sale> {
    let ask = chart
        .asks
        .get(&item)
        .and_then(|asks| asks.get(recipe))
        .copied()
        .filter(|&v| v > 0);
    let Some(product) = chart.items.get(&item) else {
        return Ok(Sale::default());
    };
    if BONDS.contains(&item) || qty < 1 {
        return Ok(Sale::default());
    }
    let Some(ask) = ask else {
        return Ok(Sale::default());
    };
    let Some(cost) = cost.filter(|&c| c != 0) else {
        return Ok(Sale {
            ask: Some(ask),
            ..Sale::default()
        });
    };
    let unit = checked((i128::from(cost) + i128::from(qty) - 1) / i128::from(qty))?;
    let floor = tax::checked_break_even_ask(unit, product.exempt).ok_or(Error::Overflow)?;
    let profit = checked(
        i128::from(qty) * i128::from(tax::net_proceeds(ask, product.exempt)) - i128::from(cost),
    )?;
    Ok(Sale {
        ask: Some(ask),
        floor: Some(floor),
        profit: Some(profit),
    })
}

fn sale_action(cost: Option<i64>, sale: &Sale, leave: bool, listed: bool) -> &'static str {
    if cost.unwrap_or(0) == 0 {
        "Check cost"
    } else if sale.ask.is_none() {
        "Check market"
    } else if leave {
        "Leave listed"
    } else if sale.profit.is_some_and(|profit| profit < 0) {
        "Review loss"
    } else if listed {
        "Update ask"
    } else {
        "List for sale"
    }
}

pub fn account(
    conn: &Connection,
    now: i64,
    chart: Option<&Chart>,
    recipe: &str,
    deadline: Option<&dyn Fn(i64) -> Result<i64>>,
) -> Result<Account> {
    let ge = ge_bridge::load(conn, now)?;
    let mut result = Account {
        snapshot: ge.as_ref().and_then(|g| g["saved_at"].as_i64()),
        reason: pause_reason(conn, ge.as_ref(), now)?,
        preview: last_cash(conn, now)?,
        excluded: ignore_list::ids(conn)?,
        ..Account::default()
    };
    result.excluded.extend(holding_watch::watched_ids(conn)?);
    result.excluded.extend(BONDS);
    if result.reason.is_some() {
        return Ok(result);
    }
    let ge = ge.ok_or(Error::Corrupt("Missing GE Bridge data"))?;
    let chart = chart.ok_or(Error::Corrupt("Missing market chart"))?;
    let bank = (ge["total_cash_known"] == true)
        .then(|| int(&ge, "bank_cash"))
        .transpose()?;
    let mut expires = int(&ge, "saved_at")?.min(int(&ge, "checked_at")?) + ge_bridge::MAX_AGE;
    if bank.unwrap_or_default() != 0 {
        expires = expires.min(int(&ge, "bank_seen")? + ge_bridge::BANK_CASH_MAX_AGE);
    }
    result.expires = Some(expires);
    result.bank = bank;
    result.cash = int(&ge, "inventory_cash")?
        .checked_add(bank.unwrap_or(0))
        .ok_or(Error::Overflow)?;
    let mut capital = i128::from(result.cash);
    let slots: Vec<_> = ge["slots"]
        .as_array()
        .ok_or(Error::Corrupt("Missing GE Bridge slots"))?
        .iter()
        .filter(|s| s["state"] != "EMPTY")
        .cloned()
        .collect();
    let free = screener::free_slots(conn, &settings::load_params("session"), Some(now))?;
    let mut lives = BTreeMap::new();
    for row in conn
        .prepare("SELECT * FROM offer_lifecycles WHERE state='OPEN'")?
        .query_map([], db::row_value)?
    {
        let life = row?;
        lives.insert(int(&life, "slot_index")?, life);
    }
    let split = bridge_views::split_listed(&bridge_views::open_lots(conn)?, &slots);
    for slot in &slots {
        let item = int(slot, "item_id")?;
        let state = slot["state"]
            .as_str()
            .ok_or(Error::Corrupt("Missing GE Bridge slot state"))?;
        let number = int(slot, "slot")?;
        let qty = int(slot, "qty")?;
        let price = int(slot, "price")?;
        let filled = int(slot, "filled")?;
        let remaining = qty - filled;
        let age = slot_age(lives.get(&number), slot, now);
        let due = age.zip(deadline).map(|(age, f)| f(now - age)).transpose()?;
        let young = due.map_or_else(|| age.is_some_and(|a| a < 4 * HOUR), |due| now < due);
        let mut task = Task {
            slot: Some(number + 1),
            item,
            state: state.into(),
            price: Some(price),
            age,
            due,
            qty,
            filled: Some(filled),
            ..Task::default()
        };
        task.action = if result.excluded.contains(&item) {
            "Review separately"
        } else if remaining == 0 || !matches!(state, "BUYING" | "SELLING") {
            "Collect and refresh"
        } else if state == "BUYING" {
            capital += i128::from(remaining) * i128::from(price);
            if age.is_none() {
                "Check bid age"
            } else if young {
                "Leave bid"
            } else {
                "Cancel rest and collect"
            }
        } else if slots
            .iter()
            .filter(|s| s["state"] == "SELLING" && s["item_id"] == item)
            .count()
            > 1
        {
            "Check multiple listings"
        } else {
            let cost = listing_cost(&split, item, remaining)?;
            capital += i128::from(cost.unwrap_or(0));
            task.sale = sale(chart, recipe, item, remaining, cost)?;
            sale_action(
                cost,
                &task.sale,
                young || task.sale.ask == Some(price),
                true,
            )
        };
        result.tasks.push(task);
    }
    let holdings = bridge_views::holdings(conn, Some(&ge), now, &BTreeSet::new())?;
    let carried = holdings["rows"]
        .as_array()
        .ok_or(Error::Corrupt("Missing inventory rows"))?;
    for row in carried {
        let item = int(row, "item_id")?;
        let Some(bought) = row["bought_ts"].as_i64() else {
            continue;
        };
        if result.excluded.contains(&item) {
            continue;
        }
        result.reserved += 1;
        let qty = int(row, "qty")?;
        let cost = row["cost_gp"]
            .as_i64()
            .filter(|_| row["cost_status"] == "full");
        capital += i128::from(cost.unwrap_or(0));
        let quote = sale(chart, recipe, item, qty, cost)?;
        result.tasks.push(Task {
            item,
            state: "INVENTORY".into(),
            age: Some(now - bought),
            qty,
            action: sale_action(cost, &quote, false, false),
            sale: quote,
            ..Task::default()
        });
    }
    for row in slots.iter().chain(carried) {
        result.excluded.insert(int(row, "item_id")?);
    }
    result
        .excluded
        .extend(screener::active_buy_items(conn, now)?);
    result
        .excluded
        .extend(screener::held_item_ids(conn, now, 0.0)?);
    result.used = screener::load_limit_used(conn, now)?;
    result.free = (free - result.reserved).max(0);
    result.capital = checked(capital)?;
    Ok(result)
}

pub fn buy_plan(chart: &Chart, account: &Account, policy: Policy<'_>) -> Result<Vec<Order>> {
    let params = settings::load_params("session");
    let empty = BTreeMap::new();
    let bonds = BTreeSet::from(BONDS);
    let (cash, capital, free, used, excluded) = if let Some(cash) = policy.preview {
        let slots = params.slots.min(if params.members { 8 } else { 3 });
        (cash, cash, slots, &empty, &bonds)
    } else {
        if account.reason.is_some() {
            return Ok(vec![]);
        }
        (
            account.cash,
            account.capital,
            account.free,
            &account.used,
            &account.excluded,
        )
    };
    if cash == 0 || free == 0 {
        return Ok(vec![]);
    }
    let forbidden = excluded
        .iter()
        .filter_map(|id| chart.items.get(id).map(|item| item.family))
        .collect();
    let allowances = chart
        .items
        .iter()
        .filter(|(_, v)| params.members || !v.members)
        .map(|(&id, item)| {
            let remaining = item
                .limit
                .unwrap_or(0)
                .saturating_sub(used.get(&id).copied().unwrap_or(0));
            (id, remaining.max(0))
        })
        .collect();
    let tickets = visit_rank::tickets(&chart.menus, capital).map_err(Error::Corrupt)?;
    let orders = tickets
        .into_iter()
        .filter(|ticket| !policy.skip_cheap || ticket.bid >= PRICE_STEP);
    let ranking =
        visit_rank::ranked(orders, policy.method, policy.model).map_err(Error::Corrupt)?;
    let bounds = visit_sizes::capacities(&chart.menus, capital, policy.seconds, policy.sizing)
        .map_err(Error::Corrupt)?;
    visit_sizes::allocate(
        &ranking,
        cash,
        free,
        &forbidden,
        &allowances,
        &bounds,
        policy.sizing,
    )
    .map_err(Error::Corrupt)
}
