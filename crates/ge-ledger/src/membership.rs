//! Bond renewal plans. A purchase changes stock. A redemption records a
//! term, whose cost is accrued over time without losing GP to rounding.
use std::collections::VecDeque;

use ge_core::filters::TRADEABLE_BOND;
use ge_store::prices::PRICE_MAX_AGE_S;
use jiff::{Timestamp, civil::Date};
use rusqlite::{Connection, OptionalExtension};
use serde_json::{Value, json};

use crate::{
    Error, Result, ge_events,
    profit::checked,
    wire::{Fields, ensure, setting, spaced},
};

pub const DAY: i64 = 86400;
pub const KEY: &str = "bond_membership";
pub const DAYS: [(i64, i64); 2] = [(1, 14), (3, 45)];
pub type Lots = VecDeque<(i64, Option<i64>)>;

pub fn days(bonds: i64) -> Result<i64> {
    DAYS.iter()
        .find(|t| t.0 == bonds)
        .map(|t| t.1)
        .ok_or_else(|| {
            Error::Invalid("Choose a 1-bond or 3-bond plan, expiry date and bond count.".into())
        })
}

pub fn load(conn: &Connection) -> Result<Option<Value>> {
    setting(conn, KEY)
}

pub fn save(conn: &Connection, plan: &Value) -> Result<()> {
    conn.execute(
        "INSERT INTO settings(key,value_json) VALUES (?,?)
        ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
        (KEY, spaced(plan)?),
    )?;
    Ok(())
}

fn count(lots: &Lots) -> Result<i64> {
    checked(lots.iter().map(|l| i128::from(l.0)).sum())
}

/// Consume the oldest bonds first. On a partial take the remaining lot
/// retains the rounding remainder.
fn take_bonds(lots: &mut Lots, mut count: i64) -> Result<(i64, i64)> {
    let (mut known, mut unknown) = (0i128, 0);
    while count > 0 {
        let Some((qty, cost)) = lots.pop_front() else {
            break;
        };
        if qty <= 0 {
            return Err(Error::Corrupt("invalid bond lot size"));
        }
        let used = qty.min(count);
        let remaining = if let Some(cost) = cost {
            let spent = i128::from(cost) * i128::from(used) / i128::from(qty);
            known += spent;
            Some(cost - checked(spent)?)
        } else {
            unknown += used;
            None
        };
        if qty > used {
            lots.push_front((qty - used, remaining));
        }
        count -= used;
    }
    Ok((checked(known)?, unknown + count))
}

/// A checkpoint can precede a delayed upload. Include fills with a new
/// event id even if the purchase itself predates the last redemption.
pub fn stock(conn: &Connection, plan: &Value, now: i64) -> Result<Lots> {
    let mut lots = serde_json::from_value::<Lots>(plan["lots"].clone())?;
    let mut stmt = conn.prepare_cached(
        "SELECT f.side,f.qty,f.gp,f.gp_known FROM event_offers o
         JOIN event_fills f ON f.offer_id=o.offer_id WHERE o.item_id=?
         AND f.ts>=? AND (f.ts>? OR f.event_id>?) AND f.ts<=? AND f.basis!='opening'
         ORDER BY f.ts,f.event_id,f.fill_id",
    )?;
    let mut rows = stmt.query([
        TRADEABLE_BOND,
        plan.int("counted_at"),
        plan.int("as_of"),
        plan.int("cursor"),
        now,
    ])?;
    while let Some(row) = rows.next()? {
        let qty = row.get(1)?;
        if row.get::<_, String>(0)? == "buy" {
            let gp = if row.get::<_, bool>(3)? {
                row.get(2)?
            } else {
                None
            };
            lots.push_back((qty, gp));
        } else {
            take_bonds(&mut lots, qty)?;
        }
    }
    Ok(lots)
}

pub fn view(conn: &Connection, plan: &Value, now: i64) -> Result<Value> {
    let mut lots = stock(conn, plan, now)?;
    let held = count(&lots)?;
    let bonds = plan.int("bonds");
    let days = days(bonds)?;
    let (paid, unpriced) = take_bonds(&mut lots, bonds)?;
    let price = conn
        .query_row(
            "SELECT high FROM latest WHERE item_id=? AND high>0 AND high_time BETWEEN ? AND ?",
            [TRADEABLE_BOND, now - PRICE_MAX_AGE_S, now],
            |r| r.get::<_, i64>(0),
        )
        .optional()?;
    let total = if unpriced == 0 {
        Some(paid)
    } else {
        price
            .map(|p| checked(i128::from(paid) + i128::from(p) * i128::from(unpriced)))
            .transpose()?
    };
    let daily = total.map(|v| ((i128::from(v) + i128::from(days / 2)) / i128::from(days)) as i64);
    Ok(
        json!({"plan":plan,"days":days,"held":held,"missing":(bonds-held).max(0),
        "spent":paid,"unpriced":unpriced,"price":price,"total":total,"daily":daily,
        "due":now>=plan.int("due")}),
    )
}

fn checkpoint(conn: &Connection, plan: &mut Value, now: i64, lots: &Lots) -> Result<()> {
    let cursor = conn.query_row(
        "SELECT coalesce(max(last_event_id),0) FROM event_ledger_state",
        [],
        |r| r.get::<_, i64>(0),
    )?;
    plan["as_of"] = json!(now);
    plan["cursor"] = json!(cursor);
    plan["lots"] = json!(lots);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn configure(
    conn: &Connection,
    plan: Option<&Value>,
    now: i64,
    tz: &str,
    due_date: Date,
    bonds: i64,
    mut held: i64,
    displayed_held: Option<i64>,
) -> Result<Value> {
    let days = days(bonds)?;
    ensure(
        held >= 0,
        "Confirm how many bonds you hold before recording the redemption.",
    )?;
    let due = due_date.at(0, 0, 0, 0).in_tz(tz)?.timestamp().as_second();
    let initial = plan.is_none();
    let (mut plan, mut lots) = if let Some(plan) = plan {
        let lots = stock(conn, plan, now)?;
        if displayed_held == Some(held) {
            held = count(&lots)?;
        }
        if !plan.list("renewals").is_empty() {
            ensure(
                due_date == Timestamp::from_second(plan.int("due"))?.in_tz(tz)?.date(),
                "The expiry date comes from your recorded renewal.",
            )?;
        }
        (plan.clone(), lots)
    } else {
        let mut rows = ge_events::held_lots(conn)?.unwrap_or_default();
        rows.sort_by_key(|r| r.int("bought_ts"));
        let lots = rows
            .iter()
            .filter(|r| r["item_id"] == TRADEABLE_BOND)
            .map(|r| (r.int("qty"), r["cost_gp"].as_i64()))
            .collect();
        (json!({"renewals":[],"version":0}), lots)
    };
    // A manually supplied count matches the newest known purchases.
    let extra = count(&lots)? - held;
    if extra > 0 {
        take_bonds(&mut lots, extra)?;
    } else if extra < 0 {
        lots.push_front((-extra, None));
    }
    if initial || extra != 0 {
        plan["counted_at"] = json!(now);
        checkpoint(conn, &mut plan, now, &lots)?;
    }
    plan["bonds"] = json!(bonds);
    plan["version"] = json!(plan.int("version") + 1);
    if plan.list("renewals").is_empty() {
        plan["due"] = json!(due);
        let first = conn.query_row("SELECT min(t_ms) FROM ge_bridge_events", [], |r| {
            r.get::<_, Option<i64>>(0)
        })?;
        let start = now.min(due).min(first.map_or(now, |t| t / 1000));
        if plan["estimate"]["cost"].is_null() {
            plan["estimate"] = json!({"days":days,"cost":view(conn,&plan,now)?["total"]});
        }
        plan["estimate"]["start"] = json!(start);
        plan["estimate"]["end"] = json!(due);
    }
    Ok(plan)
}

pub fn redeem(conn: &Connection, plan: &mut Value, now: i64, paid_gp: Option<i64>) -> Result<()> {
    let mut lots = stock(conn, plan, now)?;
    let bonds = plan.int("bonds");
    ensure(
        count(&lots)? >= bonds,
        "Confirm how many bonds you hold before recording the redemption.",
    )?;
    let (mut cost, unknown) = take_bonds(&mut lots, bonds)?;
    if unknown != 0 {
        cost = paid_gp.filter(|p| *p > cost).ok_or_else(|| {
            Error::Invalid(
                "Enter the full purchase cost of the redeemed bonds, including known fills.".into(),
            )
        })?;
    }
    let start = now.max(plan.int("due"));
    let end = start
        .checked_add(days(bonds)? * DAY)
        .ok_or(Error::Overflow)?;
    checkpoint(conn, plan, now, &lots)?;
    plan["renewals"]
        .as_array_mut()
        .ok_or(Error::Corrupt("invalid renewal history"))?
        .push(json!({"start":start,"end":end,"cost":cost}));
    plan["due"] = json!(end);
    plan["version"] = json!(plan.int("version") + 1);
    Ok(())
}

fn elapsed(ts: i64, term: &Value) -> i128 {
    (i128::from(ts.min(term.int("end"))) - i128::from(term.int("start"))).max(0)
}

/// Differences of cumulative accruals. Adjacent windows add up exactly.
pub fn expense(plan: &Value, start: i64, end: i64) -> Result<Option<i64>> {
    let initial = &plan["estimate"];
    let mut total = 0i128;
    let (before, after) = (elapsed(start, initial), elapsed(end, initial));
    if after > before {
        let Some(cost) = initial["cost"].as_i64() else {
            return Ok(None);
        };
        let duration = i128::from(initial.int("days")) * i128::from(DAY);
        if duration <= 0 {
            return Err(Error::Corrupt("invalid renewal estimate"));
        }
        total = after * i128::from(cost) / duration - before * i128::from(cost) / duration;
    }
    for term in plan.list("renewals") {
        if term.int("start") >= end || term.int("end") <= start {
            continue;
        }
        let duration = i128::from(term.int("end")) - i128::from(term.int("start"));
        if duration <= 0 {
            return Err(Error::Corrupt("invalid renewal term"));
        }
        let cost = i128::from(term.int("cost"));
        total += elapsed(end, term) * cost / duration - elapsed(start, term) * cost / duration;
    }
    Ok(Some(checked(total)?))
}

pub fn apply_to_report(report: &mut Value, plan: &Value, now: i64) -> Result<()> {
    if report.yes("empty") {
        return Ok(());
    }
    let estimate = &plan["estimate"];
    report["membership_estimated"] = json!(
        estimate.int("end") > report["period"].int("start_ts") && now > estimate.int("start")
    );
    let after = |gp: i64, cost: Option<i64>| {
        cost.map(|cost| gp.checked_sub(cost).ok_or(Error::Overflow))
            .transpose()
    };
    for key in ["today", "period"] {
        let window = &mut report[key];
        let cost = expense(plan, window.int("start_ts"), now)?;
        window["membership_gp"] = json!(cost);
        window["after_membership_gp"] = json!(after(window.int("realised_gp"), cost)?);
    }
    let curve = &mut report["curve"];
    let times = curve.list("ts");
    let gps = curve.list("realised");
    if times.len() != gps.len() {
        return Err(Error::Corrupt("profit curve length mismatch"));
    }
    let mut net = vec![];
    for (ts, gp) in times.iter().zip(gps) {
        let cost = expense(plan, times[0].as_i64().unwrap(), ts.as_i64().unwrap())?;
        net.push(after(gp.as_i64().unwrap(), cost)?);
    }
    curve["after_membership"] = json!(net);
    Ok(())
}
