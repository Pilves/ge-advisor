//! Sell and offer rows, their priority in the dashboard and the exact sell
//! instructions shown to the player. A cached row can only survive a refresh
//! while its stack, offer and required funding still exist.
use super::*;
use ge_core::{
    day_range::day_range,
    features::HOUR,
    overnight_signals::{self, HeldCall},
    pynum::round,
    tax::net_proceeds,
};
use ge_ledger::{bank_alerts, bridge_views};
use once_cell::unsync::OnceCell;

const BANK_FLOOR_FRACTION: f64 = 0.001;
#[derive(Default)]
pub(super) struct ActionCache {
    holdings: OnceCell<Value>,
    actions: OnceCell<Vec<Value>>,
    holds: OnceCell<Vec<Value>>,
    bank: OnceCell<Value>,
}

pub(super) fn finished(row: &Value) -> bool {
    matches!(
        row["verdict"].as_str(),
        Some("buy_complete" | "sell_complete")
    )
}

fn slot_rank(row: &Value, stale: bool) -> (i64, bool) {
    let estimate = &row["probable_fill"]["estimate"];
    if finished(row) || estimate == "likely_filled" {
        return (0, true);
    }
    if estimate == "partly" {
        return (1, true);
    }
    if stale {
        return (5, false);
    }
    if matches!(row["action"].as_str(), Some("reprice" | "cancel")) {
        return (2, true);
    }
    (
        match row["verdict"].as_str() {
            Some("no_trades") => 4,
            Some("filling" | "at_market" | "hold") => 5,
            _ => 6,
        },
        false,
    )
}
fn held_rank(row: &Value, stale: bool) -> (i64, bool) {
    if row["cost_status"] == "unknown" {
        return (7, false);
    }
    if stale {
        return (3, !row["break_even"].is_null());
    }
    match row["verdict"].as_str() {
        Some("no_trades") => (4, false),
        Some("cut") => (2, true),
        _ => (1, true),
    }
}
pub(super) fn action_rows(board: &[Value], held: &Value, market_stale: bool) -> Vec<Value> {
    let mut rows = Vec::with_capacity(board.len() + held.list("rows").len());
    for e in board {
        let (rank, needs) = slot_rank(e, market_stale);
        let mut row = e.clone();
        extend(
            &mut row,
            json!({"kind":"slot","key":format!("slot-{}",e.int("slot")),"rank":rank,"needs":needs}),
        );
        rows.push(row);
    }
    for h in held
        .list("rows")
        .iter()
        .filter(|h| !trade_log::waiting_banked(h))
    {
        let (rank, needs) = held_rank(h, market_stale);
        let mut row = h.clone();
        extend(
            &mut row,
            json!({"kind":"held","key":format!("held-{}",h.int("item_id")),"rank":rank,"needs":needs,"to_list":h["qty"]}),
        );
        rows.push(row);
    }
    rows.sort_by_cached_key(|row| {
        (
            row.int("rank"),
            row["slot"].as_i64().unwrap_or(99),
            row.text("name").to_lowercase(),
        )
    });
    rows
}

fn sells(row: &Value) -> bool {
    if row["kind"] == "held" {
        return true;
    }
    if row.yes("bond_purchase") {
        return false;
    }
    if finished(row) {
        return row["collect_qty"].as_i64().is_some_and(|q| q > 0);
    }
    row["side"] == "sell"
}

/// An instruction must contain a whole, positive gp price and quantity.
/// Preserve false and zero in the evidence, dropping only absent fields.
fn sell_call(
    panel: &str,
    slot: Option<i64>,
    row: &Value,
    price: Option<i64>,
    qty: Option<i64>,
    action: &str,
    mut record: Value,
) -> Option<Value> {
    let price = price.filter(|v| *v > 0)?;
    let qty = qty.filter(|v| *v > 0)?;
    record.as_object_mut()?.retain(|_, v| !v.is_null());
    Some(
        json!({"panel":panel,"slot":slot,"item_id":row["item_id"],"price":price,"qty":qty,
        "verdict":row["verdict"],"action":action,"record":record}),
    )
}

fn reprice_action(row: &Value) -> &'static str {
    if row["verdict"] == "cut" {
        "cut"
    } else {
        "reprice"
    }
}

pub(super) fn sell_calls(
    actions: &[Value],
    market_stale: bool,
    inventory_stale: bool,
) -> Vec<Value> {
    let mut out = vec![];
    for r in actions {
        let paused = market_stale && !finished(r);
        let mut extra = json!({"break_even":r["break_even"],"basis":r["basis"],"note":r["note"]});
        if r["kind"] == "held" {
            if inventory_stale {
                continue;
            }
            let price = match (r["cost_status"] == "unknown", paused) {
                (true, true) => None,
                (true, false) => r["market_ask"].as_i64(),
                (false, true) => r["break_even"].as_i64(),
                (false, false) => r["suggested_ask"].as_i64(),
            };
            extend(
                &mut extra,
                json!({"market":r["market_ask"],"cost":r["cost_status"],"paused":paused}),
            );
            out.extend(sell_call(
                "sell",
                None,
                r,
                price,
                r["to_list"].as_i64(),
                "list",
                extra,
            ));
            continue;
        }
        let estimate = &r["probable_fill"]["estimate"];
        if (paused && estimate.as_str().is_none_or(str::is_empty)) || estimate == "likely_filled" {
            continue;
        }
        extend(
            &mut extra,
            json!({"listed":r["price"],"market":r["market"],"estimate":estimate}),
        );
        let slot = r["slot"].as_i64();
        let action = if r["side"] == "buy" {
            if r["verdict"] != "buy_complete" || r["action"] != "list" || r["collect_gp"].is_null()
            {
                continue;
            }
            "list"
        } else {
            if matches!(
                r["verdict"].as_str(),
                Some("sell_complete" | "stale" | "no_price")
            ) || r["action"] == "cancel"
            {
                continue;
            }
            if r["action"] != "reprice" {
                out.extend(sell_call(
                    "sell",
                    slot,
                    r,
                    r["price"].as_i64(),
                    r["remaining"].as_i64(),
                    "keep",
                    extra,
                ));
                continue;
            }
            reprice_action(r)
        };
        out.extend(sell_call(
            "sell",
            slot,
            r,
            r["action_price"].as_i64(),
            r["action_qty"].as_i64(),
            action,
            extra,
        ));
    }
    out
}

pub(super) fn checklist_sell_calls(plan: &Value, panel: &str, inventory_stale: bool) -> Vec<Value> {
    let mut out = vec![];
    for e in plan.list("sells") {
        let extra = json!({"listed":e["price"],"market":e["market"],"break_even":e["break_even"]});
        let slot = e["slot"].as_i64();
        if e["action"] == "reprice" && e["action_price"].as_i64().is_some_and(|x| x != 0) {
            out.extend(sell_call(
                panel,
                slot,
                e,
                e["action_price"].as_i64(),
                e["action_qty"].as_i64(),
                reprice_action(e),
                extra,
            ));
        } else if e["action"] != "cancel" {
            out.extend(sell_call(
                panel,
                slot,
                e,
                e["price"].as_i64(),
                e.int("qty").checked_sub(e.int("filled")),
                "keep",
                extra,
            ));
        }
    }
    if !inventory_stale {
        for h in plan
            .list("held")
            .iter()
            .filter(|h| h["verb"].as_str().is_some_and(|s| !s.is_empty()))
        {
            let action = if h["verb"] == "Cut" { "cut" } else { "list" };
            out.extend(sell_call(
                panel,
                None,
                h,
                h["price"].as_i64(),
                h["qty"].as_i64(),
                action,
                json!({"why":h["why"],"deadline":h["deadline"]}),
            ));
        }
    }
    for e in plan
        .list("collect")
        .iter()
        .filter(|e| e["side"] == "buy" && e["action"] == "list")
    {
        out.extend(sell_call(
            panel,
            e["slot"].as_i64(),
            e,
            e["action_price"].as_i64(),
            e["action_qty"].as_i64(),
            "list",
            json!({"break_even":e["break_even"],"basis":e["basis"]}),
        ));
    }
    out
}

pub(super) fn bank_sell_calls(bank: &Value, market_stale: bool) -> Vec<Value> {
    if market_stale {
        return vec![];
    }
    bank.list("rows")
        .iter()
        .filter_map(|r| {
            sell_call(
                "bank",
                None,
                r,
                r["ask"].as_i64(),
                r["qty"].as_i64(),
                "list",
                json!({"usual":r["usual"],"proceeds":r["proceeds"]}),
            )
        })
        .collect()
}

pub(super) fn hold_view(
    row: &Value,
    call: Option<HeldCall>,
    exempt: &BTreeSet<i64>,
) -> Result<Value> {
    let (id, qty, cost) = (row.int("item_id"), row.int("qty"), row["avg_cost"].as_i64());
    let mut view = json!({"item_id":id,"name":row["name"],"qty":qty,"avg_cost":cost,"verdict":null,
        "ask":null,"value":0,"vs_cost":null});
    if let Some(call) = call {
        let proceeds = net_proceeds(call.ask, exempt.contains(&id));
        let gross = product(qty, proceeds)?;
        let vs_cost = cost.map(|paid| product(qty, proceeds - paid)).transpose()?;
        extend(
            &mut view,
            json!({"verdict":call.verdict,"ask":call.ask,"going":call.going,"usual":call.usual,
            "depth":call.depth,"value":gross,"vs_cost":vs_cost}),
        );
    }
    Ok(view)
}

fn near_high(rows: &[Value]) -> i64 {
    rows.iter()
        .filter(|r| r["day"].yes("near_high"))
        .map(|r| r.int("item_id"))
        .collect::<BTreeSet<_>>()
        .len() as i64
}
fn action_count(rows: &[Value]) -> i64 {
    rows.iter().filter(|r| r.yes("needs")).count() as i64
}

impl Cockpit<'_> {
    pub(super) fn holdings(&self) -> Result<Value> {
        self.actions
            .holdings
            .get_or_try_init(|| {
                trade_log::holdings_view(&self.snap, self.observed(), Some(self.ctx.bankroll))
            })
            .cloned()
    }
    fn day_ranges(&self, held: &Value) -> Result<BTreeMap<i64, Value>> {
        let mut out = BTreeMap::new();
        if self.stale() {
            return Ok(out);
        }
        let ids = held
            .list("rows")
            .iter()
            .chain(self.board.iter().filter(|e| sells(e)))
            .map(|r| r.int("item_id"))
            .collect::<BTreeSet<_>>();
        if ids.is_empty() {
            return Ok(out);
        }
        let ids = Vec::from_iter(ids);
        let (mut hours, known) = screener::recent_hours(self.conn, &ids, self.now, self.cfg)?;
        for id in ids {
            let by_ts = hours
                .remove(&id)
                .unwrap_or_default()
                .into_iter()
                .map(|b| (b.ts, b))
                .collect();
            if let Some(range) = day_range(&by_ts, &known, &self.snap.recent_buckets(id)?, self.now)
            {
                let mut day = json!(range);
                day["near_high"] = range.near_high().into();
                out.insert(id, day);
            }
        }
        Ok(out)
    }
    fn build_actions(&self) -> Result<Vec<Value>> {
        let held = self.holdings()?;
        let mut rows = action_rows(&self.board, &held, self.stale());
        let relative = screener::relative_flags(self.conn, self.now, self.cfg)?;
        let ranges = self.day_ranges(&held)?;
        for r in &mut rows {
            let id = r.int("item_id");
            if r["kind"] == "held" && self.ge.yes("logged_in") && !self.ge.yes("fresh") {
                r["needs"] = false.into();
            }
            if r["kind"] == "slot"
                && let Some(flag) = relative.get(&id)
            {
                r["relative"] = json!(flag);
            }
            if sells(r)
                && let Some(day) = ranges.get(&id)
            {
                r["day"] = day.clone();
            }
        }
        Ok(rows)
    }
    fn action_slice(&self) -> Result<&[Value]> {
        Ok(self
            .actions
            .actions
            .get_or_try_init(|| self.build_actions())?)
    }
    pub(super) fn actions(&self) -> Result<Vec<Value>> {
        Ok(self.action_slice()?.to_vec())
    }
    pub(super) fn near_high(&self) -> Result<i64> {
        Ok(near_high(self.action_slice()?))
    }
    pub(super) fn action_count(&self) -> Result<i64> {
        Ok(action_count(self.action_slice()?))
    }
    pub(super) fn holds(&self) -> Result<Vec<Value>> {
        self.actions
            .holds
            .get_or_try_init(|| self.build_holds())
            .cloned()
    }
    fn build_holds(&self) -> Result<Vec<Value>> {
        if self.stale() {
            return Ok(vec![]);
        }
        let held = self.holdings()?;
        let rows = held.list("rows");
        if rows.is_empty() {
            return Ok(vec![]);
        }
        let ids = rows.iter().map(|r| r.int("item_id")).collect::<Vec<_>>();
        let (mut buckets, known) = screener::recent_hours(self.conn, &ids, self.now, self.cfg)?;
        let t0 = self.now.div_euclid(HOUR) * HOUR;
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let id = row.int("item_id");
            let by_ts = buckets
                .remove(&id)
                .unwrap_or_default()
                .into_iter()
                .map(|b| (b.ts, b))
                .collect();
            let call = overnight_signals::held_call(
                &by_ts,
                &known,
                t0,
                row["avg_cost"].as_i64(),
                self.exempt.contains(&id),
            );
            out.push(hold_view(row, call, self.exempt)?);
        }
        out.sort_by_key(|h| {
            (
                !matches!(h["verdict"].as_str(), Some("hold" | "break_even")),
                h["verdict"].is_null(),
                std::cmp::Reverse(h.int("value")),
            )
        });
        Ok(out)
    }
    fn build_bank(&self) -> Result<Value> {
        let (snapshot, mut alerts) = bank_alerts::find(
            self.conn,
            self.now,
            self.cfg,
            &self.snap.recent_ts,
            self.exempt,
        )?;
        alerts.retain(|a| !self.watched.contains(&a.int("item_id")));
        let floor = round(self.ctx.bankroll.max(0) as f64 * BANK_FLOOR_FRACTION);
        let before = alerts.len();
        alerts.retain(|a| a.int("proceeds") >= floor);
        Ok(json!({"snapshot":snapshot,"rows":alerts,"hidden":before-alerts.len(),"floor":floor}))
    }
    pub(super) fn bank(&self) -> Result<Value> {
        self.actions
            .bank
            .get_or_try_init(|| self.build_bank())
            .cloned()
    }
}

/// Recheck the player's holdings while a fresh sell calculation runs.
/// A full page hides unconfirmed positions. An in-place refresh keeps
/// visible rows, excluding bids we cannot still demonstrate are funded.
pub(super) fn verified_sell(
    conn: &Connection,
    previous: &Value,
    now: i64,
    watched: &BTreeSet<i64>,
    page: bool,
    cfg: &Config,
) -> Result<Value> {
    let latest = ge_bridge::load(conn, now)?;
    let old = &previous["ge"];
    let market = &previous["market"];
    let stale_after = quality::bucket_stale_after_s("5m", cfg)?;
    let expired = !market.yes("stale")
        && market["newest_ts"]
            .as_i64()
            .is_none_or(|ts| now - ts > stale_after);
    let game = latest.as_ref().unwrap_or(&Value::Null);
    let confirmed = !old.is_null()
        && latest.is_some()
        && !expired
        && ["logged_in", "fresh", "ge_loaded", "inventory_known"]
            .iter()
            .all(|&k| old[k] == game[k]);
    let held = if confirmed || !watched.is_empty() {
        bridge_views::holdings(conn, latest.as_ref(), now, watched)?
    } else {
        json!({"rows":[],"not_carried":null})
    };
    let (kept, plans) = if watched.is_empty() {
        (vec![], vec![])
    } else {
        let params = serde_json::from_value(previous["params"].clone())?;
        let snap =
            trade_log::Snapshot::new(conn, now, cfg, &params, reference_data::load_tax_exempt())?;
        trade_log::holding_watch_rows(&snap, latest.as_ref(), &held)?
    };
    let before = &previous["holdings"];
    let carried = held
        .list("rows")
        .iter()
        .map(|r| r.int("item_id"))
        .filter(|id| !watched.contains(id))
        .collect::<BTreeSet<_>>();
    let lives = if confirmed {
        conn.prepare_cached(
            "SELECT slot_index,lifecycle_id FROM offer_lifecycles WHERE state='OPEN'",
        )?
        .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)))?
        .collect::<rusqlite::Result<BTreeMap<_, _>>>()?
    } else {
        BTreeMap::new()
    };
    let reserved: i128 = previous
        .list("actions")
        .iter()
        .filter_map(|r| r["raise_cash"].as_i64())
        .map(i128::from)
        .sum();
    let funded = |row: &Value, slot: Option<&Value>| {
        if row["side"] != "buy" || row["action"] != "reprice" {
            return true;
        }
        confirmed
            && slot == old.list("slots").iter().find(|s| s["slot"] == row["slot"])
            && (row["raise_cash"].as_i64().unwrap_or_default() == 0
                || (game.yes("cash_known") && i128::from(game.int("inventory_cash")) >= reserved))
    };
    let present = |row: &Value| {
        let id = row.int("item_id");
        if !confirmed {
            return !page && funded(row, None) && (row["kind"] != "held" || !watched.contains(&id));
        }
        if row["kind"] == "held" {
            return carried.contains(&id);
        }
        let index = row.int("slot");
        game.list("slots")
            .iter()
            .find(|s| s["slot"] == index)
            .is_some_and(|s| {
                s["state"] != "EMPTY"
                    && s["item_id"] == id
                    && row["lifecycle_id"].as_i64() == lives.get(&index).copied()
                    && funded(row, Some(s))
            })
    };
    let rows = previous
        .list("actions")
        .iter()
        .filter(|r| present(r))
        .map(|r| {
            if r["kind"] == "held" {
                r.clone()
            } else {
                trade_log::apply_holding_watch(r.clone(), watched)
            }
        })
        .collect::<Vec<_>>();
    let still_held = |key: &str| {
        before
            .list(key)
            .iter()
            .filter(|r| {
                if confirmed {
                    carried.contains(&r.int("item_id"))
                } else {
                    !page
                }
            })
            .cloned()
            .collect::<Vec<_>>()
    };
    let leftovers = still_held("leftovers");
    let banked = still_held("banked");
    let source = if confirmed { &held } else { before };
    let (gone, not_carried) = if !confirmed && page {
        (&[][..], &Value::Null)
    } else {
        (source.list("gone_rows"), &source["not_carried"])
    };
    let forgotten = source.list("forgotten");
    let changed = rows != previous.list("actions")
        || leftovers != before.list("leftovers")
        || banked != before.list("banked")
        || kept != before.list("kept")
        || plans != before.list("hold_plans")
        || gone != before.list("gone_rows")
        || forgotten != before.list("forgotten")
        || source["awaiting_bank"] != before["awaiting_bank"];
    let fu_sells = previous
        .list("fu_sells")
        .iter()
        .filter(|r| !watched.contains(&r["slot"].int("item_id")))
        .collect::<Vec<_>>();
    let mut out = json!({"sell_verified":confirmed,"sell_pending":!confirmed&&page,"pending_changed":changed,"sell_ge":latest,
        "actions":rows,"action_count":action_count(&rows),"near_high":near_high(&rows),
        "holdings":{"leftovers":leftovers,"banked":banked,"not_carried":not_carried,
            "gone_rows":gone,"forgotten":forgotten,"kept":kept,"hold_plans":plans},
        "fu_sells":fu_sells});
    if !source["awaiting_bank"].is_null() && (confirmed || !page) {
        out["holdings"]["awaiting_bank"] = source["awaiting_bank"].clone();
    }
    Ok(out)
}
