//! End-of-session and morning checklists, built from the same offers and
//! carried stacks as the live dashboard.
use super::*;
use ge_core::{
    end_of_session::{self, BuyCall},
    features::HOUR,
    filters, max_order,
    overnight::{self, ExecutionSchedule},
    overnight_rule,
    start_of_day::{self, Night},
    verdict,
};
use ge_ledger::offer_ledger::BUY_STATES;
use ge_store::db::row_value;
use indexmap::IndexMap;
use once_cell::unsync::OnceCell;

type OfferKey = (i64, String, i64, i64, i64);
type Offers = BTreeMap<OfferKey, Value>;
#[derive(Default)]
pub(super) struct ChecklistCache {
    collect: OnceCell<Vec<Value>>,
    last_night: OnceCell<Option<Night>>,
    slot_offers: OnceCell<Offers>,
    night_picks_shown: OnceCell<bool>,
    end_of_session: OnceCell<Value>,
    start_of_day: OnceCell<Value>,
}

pub(super) fn checklist_cash(ge: Option<&Value>, ctx: &Context, manual_cash: bool) -> Result<i64> {
    let Some(ge) = ge.filter(|_| !manual_cash) else {
        return Ok(ctx.liquid.max(0));
    };
    let (inventory, bank) = if ge.yes("fresh") {
        (ge.yes("cash_known"), ge.yes("total_cash_known"))
    } else {
        (
            true,
            ge.yes("bank_loaded") && ge["bank_seen"].as_i64().is_some_and(|t| t != 0),
        )
    };
    let carried = if inventory {
        ge.int("inventory_cash")
    } else {
        0
    };
    let stored = if bank { ge.int("bank_cash") } else { 0 };
    total(i128::from(carried) + i128::from(stored))
}

/// A checklist keeps the intraday selling price unless an overnight dip
/// supports a higher one. A holding that has reached its limit always cuts.
pub(super) fn night_hold_row(row: &Value, night: Option<&Value>, until: i64) -> Value {
    let qty = row.int("qty");
    let mut price = row["suggested_ask"]
        .as_i64()
        .or_else(|| row["market_ask"].as_i64());
    let (mut verb, mut why, mut deadline) = (None, None, None);
    if let Some(ask) = price {
        verb = Some("List at");
        if row["verdict"] == "cut" {
            verb = Some("Cut");
            why = Some(
                row["note"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("held past your limit")
                    .to_owned(),
            );
        } else if let Some(n) =
            night.filter(|n| n["verdict"] == "hold" && n["ask"].as_i64().is_some_and(|p| p > ask))
        {
            price = n["ask"].as_i64();
            deadline = Some(until);
            why = Some(format!(
                "{:.1}% under its 24 h price",
                -n["depth"].as_f64().unwrap_or_default() * 100.0
            ));
        } else if row["verdict"] == "hold" {
            why = Some("break-even: market under your cost".to_owned());
            deadline = Some(until);
        } else {
            why = Some("the going price".to_owned());
        }
    }
    json!({"item_id":row["item_id"],"name":row["name"],"qty":qty,
        "verb":verb.filter(|_|qty>0),"price":price,"why":why,"deadline":deadline})
}

/// Carried stock, returned units and a partially filled buy can share a
/// listing. The same item reserves a single GE slot across all three.
pub(super) fn listing_slots(held: &[Value], collect: &[Value], buys: &[Value]) -> i64 {
    let listing = |row: &&Value| row["listing_qty"].as_i64().is_some_and(|q| q > 0);
    held.iter()
        .filter(|r| !r["verb"].is_null())
        .chain(collect.iter().filter(listing))
        .chain(
            buys.iter()
                .filter(|b| b["call"]["action"] == "cancel")
                .filter(listing),
        )
        .map(|r| r.int("item_id"))
        .collect::<BTreeSet<_>>()
        .len() as i64
}

pub(super) fn uncertain_returns(collect: &[Value], buys: &[Value]) -> bool {
    collect
        .iter()
        .any(|e| e.yes("collect_minimum") || e["collect_gp"].is_null())
        || buys.iter().any(|b| {
            b["call"]["action"] == "cancel"
                && b["collected_gp"].is_null()
                && i128::from(b.int("price")) * i128::from(b.int("filled"))
                    > i128::from(b.int("spent"))
        })
}

fn slot_total(p: &Params) -> i64 {
    if p.members { p.slots } else { p.slots.min(3) }
}

fn fit(mut views: Vec<Value>, money: &end_of_session::Budget) -> Vec<Value> {
    let costs = views.iter().map(|r| r.int("cost")).collect::<Vec<_>>();
    end_of_session::fit(&costs, money.amount, money.slots)
        .into_iter()
        .map(|i| views[i].take())
        .collect()
}

fn key(item: i64, families: &BTreeMap<i64, i64>) -> (&'static str, i64) {
    families
        .get(&item)
        .map_or(("item", item), |&group| ("group", group))
}

fn offer_key(slot: &Value) -> OfferKey {
    let side = slot["side"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            if BUY_STATES.contains(&slot.text("state")) {
                "buy"
            } else {
                "sell"
            }
        });
    (
        slot.int("slot"),
        side.to_owned(),
        slot.int("item_id"),
        slot.int("price"),
        slot.int("qty"),
    )
}

struct Steps {
    collect: Vec<Value>,
    sells: Vec<Value>,
    held: Vec<Value>,
    buys: Vec<Value>,
    today: Vec<Value>,
}

impl Cockpit<'_> {
    fn manual_cash(&self) -> bool {
        self.query.budget.as_ref().is_some_and(|s| !s.is_empty())
    }

    pub(super) fn checklist_collect(&self) -> Result<Vec<Value>> {
        self.checklists
            .collect
            .get_or_try_init(|| self.build_collect())
            .cloned()
    }
    fn build_collect(&self) -> Result<Vec<Value>> {
        let mut collect = self
            .board
            .iter()
            .filter(|e| actions::finished(e))
            .cloned()
            .collect::<Vec<_>>();
        let returned = collect
            .iter()
            .filter(|e| {
                e["state"] == "CANCELLED_SELL"
                    && e["collect_qty"].as_i64().is_some_and(|x| x != 0)
                    && e["listing_qty"].as_i64().is_some_and(|x| x != 0)
            })
            .map(|e| json!({"item_id":e["item_id"],"qty":e["collect_qty"]}))
            .collect::<Vec<_>>();
        if returned.is_empty()
            || !self.ge.yes("inventory_loaded")
            || !self.ge["inventory"].is_array()
        {
            return Ok(collect);
        }
        // Confirm listability at the combined stack size, leaving the
        // observed snapshot and the confirmed collection proceeds intact.
        let mut projected = self.ge.clone();
        if let Some(inv) = projected["inventory"].as_array_mut() {
            inv.extend(returned)
        }
        let holdings =
            trade_log::holdings_view(&self.snap, Some(&projected), Some(self.ctx.bankroll))?;
        let listable = holdings
            .list("rows")
            .iter()
            .filter(|r| !r["suggested_ask"].is_null() || !r["market_ask"].is_null())
            .map(|r| r.int("item_id"))
            .collect::<BTreeSet<_>>();
        for row in &mut collect {
            if row["state"] == "CANCELLED_SELL"
                && !row["collect_qty"].is_null()
                && !listable.contains(&row.int("item_id"))
            {
                row["listing_qty"] = 0.into();
            }
        }
        Ok(collect)
    }

    pub(super) fn cached_checklist_fits(&self, plan: &Value, buys_key: &str) -> Result<bool> {
        let cancelled = self
            .board
            .iter()
            .filter(|e| e["side"] == "sell" && e["action"] == "cancel")
            .map(|e| e.int("slot"))
            .collect::<BTreeSet<_>>();
        if plan
            .list("sells")
            .iter()
            .any(|e| e["action"] == "cancel" && !cancelled.contains(&e.int("slot")))
        {
            return Ok(false);
        }
        let unpriced = plan["leftovers"].as_i64().is_some_and(|n| n != 0)
            || plan.list("held").iter().any(|h| h["verb"].is_null())
            || plan.list("collect").iter().any(|e| {
                e["state"] == "CANCELLED_SELL"
                    && e["collect_qty"].as_i64().is_some_and(|x| x != 0)
                    && e["listing_qty"].as_i64().unwrap_or_default() == 0
            });
        if unpriced && !plan.list("rows").is_empty() {
            let held = self
                .holdings()?
                .list("rows")
                .iter()
                .map(|r| night_hold_row(r, None, 0))
                .collect::<Vec<_>>();
            let listing = listing_slots(&held, &self.checklist_collect()?, plan.list(buys_key));
            let money = &plan["money"];
            return Ok(plan.list("rows").len() as i64
                <= plan.int("total_slots")
                    - money.int("staying")
                    - money.int("leaving")
                    - listing);
        }
        Ok(true)
    }

    fn checklist_money(
        &self,
        ctx: &Context,
        total_slots: i64,
        steps: &Steps,
    ) -> Result<end_of_session::Budget> {
        let manual = self.manual_cash();
        let cash = checklist_cash(self.observed(), ctx, manual)?;
        let freed = steps
            .buys
            .iter()
            .filter(|b| !manual && b["call"]["action"] == "cancel")
            .map(|b| b["call"].int("frees"))
            .collect::<Vec<_>>();
        let collect = steps
            .collect
            .iter()
            .filter(|_| !manual)
            .filter_map(|e| e["collect_gp"].as_i64())
            .collect::<Vec<_>>();
        let staying = steps
            .sells
            .iter()
            .filter(|s| s["action"] != "cancel")
            .count() as i64;
        let listing = listing_slots(&steps.held, &steps.collect, &steps.buys);
        let leaving = (steps.today.len()
            + steps
                .buys
                .iter()
                .filter(|b| b["call"]["action"] == "leave")
                .count()) as i64;
        let mut money = end_of_session::budget(
            cash,
            &freed,
            &collect,
            total_slots,
            staying,
            listing,
            leaving,
        )?;
        if let Some(slots) = self.query.slots.as_deref().filter(|s| !s.is_empty()) {
            let n = slots
                .trim()
                .parse::<i64>()
                .map_err(|_| Error::http(400, "invalid slot count"))?;
            money.slots = money.slots.min(n);
        }
        Ok(money)
    }

    fn slot_offers(&self) -> Result<&Offers> {
        self.checklists.slot_offers.get_or_try_init(|| {
            let mut query = self.conn.prepare_cached(
                "SELECT o.offer_id,o.slot,o.side,o.item_id,o.price,o.total,
                 coalesce(o.placed_ts,o.first_ts) AS placed,l.status,l.mode,l.rec_ask,
                 l.rec_bid,l.rec_qty,e.window_end_ts FROM event_offers o
                 LEFT JOIN event_offer_links l USING(offer_id)
                 LEFT JOIN recommendation_exposures e ON e.rec_id=l.rec_id AND e.shown_ts=l.shown_ts
                 WHERE o.cleared_ts IS NULL ORDER BY o.offer_id",
            )?;
            Ok(query
                .query_map([], |r| {
                    let row = row_value(r)?;
                    let k = (
                        row.int("slot"),
                        row.text("side").to_owned(),
                        row.int("item_id"),
                        row.int("price"),
                        row.int("total"),
                    );
                    Ok((k, row))
                })?
                .collect::<rusqlite::Result<_>>()?)
        })
    }

    fn placed_at(&self, slot: &Value) -> Result<Option<i64>> {
        Ok(
            if let Some(offer) = self.slot_offers()?.get(&offer_key(slot)) {
                offer["placed"].as_i64()
            } else {
                slot["opened_max_ts"].as_i64()
            },
        )
    }

    fn steps(&self, nights: &[Value], until: i64) -> Result<(Steps, Vec<Value>)> {
        let (buys, sells) = self
            .board
            .iter()
            .filter(|e| !actions::finished(e))
            .cloned()
            .partition(|e| e["side"] == "buy");
        let held = self
            .holdings()?
            .list("rows")
            .iter()
            .map(|r| {
                let night = nights.iter().find(|h| h["item_id"] == r["item_id"]);
                night_hold_row(r, night, until)
            })
            .collect();
        Ok((
            Steps {
                collect: self.checklist_collect()?,
                sells,
                held,
                buys: vec![],
                today: vec![],
            },
            buys,
        ))
    }
}

/// A linked regular overnight order keeps its original deadline. When
/// siblings share capacity, only a uniquely identified original can take
/// precedence, and each other order is scored at its remaining quantity.
struct StandingBuy<'a> {
    row: &'a Value,
    pinned: bool,
    exact: bool,
}
impl Cockpit<'_> {
    fn overnight_open_buys(
        &self,
        buys: &[Value],
        p: &Params,
        ctx: &Context,
        schedule: &ExecutionSchedule,
        families: &BTreeMap<i64, i64>,
    ) -> Result<Vec<Value>> {
        let orders = buys
            .iter()
            .filter(|e| !e.yes("bond_purchase"))
            .map(|e| {
                (
                    e.int("slot"),
                    (e.int("item_id"), e.int("qty") - e.int("filled")),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let quote = |orders: &BTreeMap<_, _>| {
            screener::rule_quotes(self.conn, self.now, self.cfg, p, ctx, &[], Some(orders))
        };
        let mut quotes = quote(&orders)?;
        let dip_bids = screener::hour_dip_bids(self.conn, self.now, self.cfg, ctx.bankroll)?;
        let mut groups = IndexMap::<_, Vec<StandingBuy>>::new();
        let mut decisions = BTreeMap::new();
        for e in buys {
            let (item, slot) = (e.int("item_id"), e.int("slot"));
            if e.yes("bond_purchase") {
                let mut row = e.clone();
                let call = BuyCall {
                    action: "leave".to_owned(),
                    why: "bond purchase".to_owned(),
                    frees: e.int("cancel_cash"),
                };
                extend(&mut row, json!({"call":call,"shared_units":null}));
                decisions.insert(slot, row);
                continue;
            }
            let original = self.slot_offers()?.get(&offer_key(e)).filter(|link| {
                matches!(link["mode"].as_str(), Some("overnight" | "night_dip"))
                    && link["status"] == "app"
                    // its own window, not this plan's: the plan opened later ends later
                    && link["window_end_ts"].as_i64().is_some_and(|t| t > self.now)
                    && link["rec_bid"] == e["price"]
            });
            groups
                .entry(key(item, families))
                .or_default()
                .push(StandingBuy {
                    row: e,
                    pinned: original.is_some_and(|r| r["mode"] == "overnight"),
                    exact: original.is_some_and(|r| r["rec_qty"] == e["qty"]),
                });
        }
        let competing = groups
            .values()
            .filter(|g| g.len() > 1)
            .flatten()
            .map(|b| b.row.int("item_id"))
            .collect::<Vec<_>>();
        let mut capacities = BTreeMap::new();
        if !competing.is_empty() {
            for row in screener::buy_limit_report(self.conn, self.now, &competing)? {
                if let Some(limit) = row.limit {
                    let cap = overnight_rule::horizon_limit_qty(
                        limit,
                        row.observed_qty,
                        self.now,
                        schedule.buy_end_at,
                        row.observed_clear_by,
                    );
                    capacities.extend(row.item_ids.into_iter().map(|id| (id, cap)));
                }
            }
        }
        for group in groups.values_mut() {
            let mut available = if group.len() > 1 {
                capacities.get(&group[0].row.int("item_id")).copied()
            } else {
                None
            };
            let unique = group.iter().filter(|b| b.exact).count() == 1;
            if unique {
                group.sort_by_key(|b| !b.exact)
            }
            for b in group {
                let e = b.row;
                let pinned = b.pinned && (available.is_none() || (unique && b.exact));
                let slot = e.int("slot");
                let (item, quantity) = orders[&slot];
                let units = available.map_or(quantity, |cap| quantity.min(cap));
                let mut candidate = quotes.remove(&slot);
                if 0 < units && units < quantity && !pinned && candidate.is_some() {
                    candidate = quote(&BTreeMap::from([(slot, (item, units))]))?.remove(&slot);
                }
                let price = e.int("price");
                let rule_bid = if pinned {
                    Some(price)
                } else {
                    candidate.filter(|q| q.passed).and_then(|q| q.bid)
                };
                let call = if units == 0 {
                    BuyCall {
                        action: "cancel".to_owned(),
                        why: "no buy allowance left this window".to_owned(),
                        frees: e.int("cancel_cash"),
                    }
                } else {
                    end_of_session::open_buy_call(
                        price,
                        e.int("qty"),
                        e.int("spent"),
                        rule_bid,
                        dip_bids.get(&item).copied(),
                        e.int("filled"),
                        e["collected_gp"].as_i64(),
                    )?
                };
                if call.action == "leave"
                    && let Some(cap) = &mut available
                {
                    *cap -= units
                }
                let mut row = e.clone();
                extend(
                    &mut row,
                    json!({"call":call,"shared_units":(units<quantity).then_some(units)}),
                );
                decisions.insert(slot, row);
            }
        }
        Ok(buys
            .iter()
            .filter_map(|e| decisions.remove(&e.int("slot")))
            .collect())
    }

    pub(super) fn end_of_session(&self) -> Result<&Value> {
        self.checklists
            .end_of_session
            .get_or_try_init(|| self.build_end_of_session())
    }

    fn build_end_of_session(&self) -> Result<Value> {
        let schedule = self.night_schedule()?;
        if self.now >= schedule.buy_end_at {
            return Ok(json!({"schedule":schedule,"candidates":[]}));
        }
        let mut p = self.checklist_params();
        p.horizon_h = (schedule.buy_end_at - self.now) as f64 / HOUR as f64;
        let (ctx, plan_budget) = self.plan_context(&p, "overnight")?;
        let total_slots = slot_total(&p);
        let families = reference_data::load_buy_limit_groups()
            .iter()
            .flat_map(|g| g.item_ids.iter().map(|&id| (id, g.group_id)))
            .collect::<BTreeMap<_, _>>();
        let until = self.until()?;
        let (mut steps, buys) = self.steps(&self.holds()?, until)?;
        steps.buys = self.overnight_open_buys(&buys, &p, &ctx, &schedule, &families)?;
        let money = self.checklist_money(&ctx, total_slots, &steps)?;
        let plan_ctx = Context {
            liquid: money.amount,
            slots: Some(money.slots),
            ..ctx
        };
        let mut taken = steps
            .buys
            .iter()
            .filter(|b| b["call"]["action"] == "leave")
            .map(|b| key(b.int("item_id"), &families))
            .collect::<BTreeSet<_>>();
        let mut views = vec![];
        let mut order = BTreeMap::new();
        let stale = self.stale();
        if money.slots > 0 && money.amount > 0 && !stale {
            let (cands, _) = screener::run_screen(
                self.conn,
                self.now,
                self.cfg,
                &p,
                &plan_ctx,
                "overnight",
                &self.ignored,
            )?;
            // A stale snapshot may still have buys we plan to keep. Exclude
            // their shared allowance before replanning the remaining slots.
            let free = cands
                .into_iter()
                .filter(|c| c.passed && !taken.contains(&max_order::selection_key(c)))
                .collect::<Vec<_>>();
            let (ranked, _) = overnight_rule::plan_owned(free, &p, &plan_ctx, money.slots);
            let chosen = ranked
                .iter()
                .filter(|c| c.selected)
                .cloned()
                .collect::<Vec<_>>();
            order = buys::positions(&ranked, &chosen);
            for c in chosen {
                let mut view = buys::offer_view(&c, self.exempt)?;
                taken.insert(max_order::selection_key(&c));
                extend(&mut view, json!({"candidate":c,"kind":"bid"}));
                views.push(view);
            }
            let mut i = 0;
            for mut dip in self.dips(&p, &plan_ctx, &taken, Some(schedule.buy_end_at))? {
                let item = dip.int("item_id");
                let kind = if dip["key"][0] == "group" {
                    "group"
                } else {
                    "item"
                };
                let k = (kind, dip["key"][1].as_i64().unwrap_or(item));
                if taken.insert(k) {
                    i += 1;
                    order.insert(item, i);
                    dip["kind"] = "dip".into();
                    views.push(dip);
                }
            }
        }
        let rows = fit(views, &money);
        let placed = rows.iter().map(|r| r.int("cost")).sum::<i64>();
        let costs = |kind: &str| {
            rows.iter()
                .filter(|r| r["kind"] == kind)
                .map(|r| r.int("cost"))
                .collect::<Vec<_>>()
        };
        let range = end_of_session::night_range(&costs("bid"), &costs("dip"));
        let candidates = rows
            .iter()
            .filter(|r| r["kind"] == "bid")
            .map(|r| &r["candidate"])
            .collect::<Vec<_>>();
        let bank_counted = if self.ge.yes("fresh") {
            self.ge.yes("total_cash_known")
        } else {
            self.ge["bank_seen"].as_i64().is_some_and(|t| t != 0)
        };
        Ok(json!({
            "candidates":candidates,"order":order,"source":plan_budget["source"],"as_of":plan_budget["as_of"],
            "bank_counted":bank_counted,"collect":steps.collect,
            "budget_minimum":!self.manual_cash()&&uncertain_returns(&steps.collect,&steps.buys),
            "open_buys":steps.buys,"sells":steps.sells,"held":steps.held,
            "leftovers":self.holdings()?.list("leftovers").len(),"money":money,"total_slots":total_slots,
            "rows":rows,"placed":placed,"idle":money.amount-placed,"short_of_rows":(rows.len() as i64)<money.slots,
            "limit_bound":rows.iter().any(|r|r["bound"]=="buy limit"),
            "stale":stale,"range":range,"schedule":schedule,"until":until
        }))
    }
}

/// Morning attribution uses actual fills since logout. A snapshot can
/// confirm login while the event stream is still catching up.
impl Cockpit<'_> {
    fn last_night(&self) -> Result<Option<Night>> {
        self.checklists
            .last_night
            .get_or_try_init(|| {
                let since = product(self.now - 7 * 86400, 1000)?;
                let mut events = self
                    .conn
                    .prepare_cached(
                        "SELECT t_ms,type FROM ge_bridge_events WHERE type IN ('login','logout')
                 AND t_ms>=? ORDER BY t_ms,event_id",
                    )?
                    .query_map([since], |r| {
                        Ok((r.get::<_, i64>(0)?.div_euclid(1000), r.get::<_, String>(1)?))
                    })?
                    .collect::<rusqlite::Result<Vec<_>>>()?;
                if self.ge.yes("fresh") {
                    events.push((self.ge.int("saved_at"), "login".to_owned()));
                }
                Ok(start_of_day::last_night(&events, self.now))
            })
            .copied()
    }

    fn night_bids(&self) -> Result<Vec<Value>> {
        let Some(night) = self.last_night()? else {
            return Ok(vec![]);
        };
        let p = settings::load_params("overnight");
        let mut query = self.conn.prepare_cached(
            "SELECT o.offer_id,o.slot,o.item_id,o.price,o.total,o.done,o.spent,
                    l.status,l.mode,l.rec_ask,l.shown_ts,
                    (SELECT e.window_end_ts FROM recommendation_exposures e
                     WHERE e.rec_id=l.rec_id AND e.shown_ts=l.shown_ts) AS window_end_ts,
                    (SELECT coalesce(sum(f.qty),0) FROM event_fills f
                     WHERE f.offer_id=o.offer_id AND f.ts>=?1) AS night_done,
                    (SELECT coalesce(sum(f.gp),0) FROM event_fills f
                     WHERE f.offer_id=o.offer_id AND f.ts>=?1) AS night_spent
             FROM event_offers o LEFT JOIN event_offer_links l USING(offer_id)
             WHERE o.side='buy' AND coalesce(o.placed_ts,o.first_ts)<?1
               AND (o.ended_ts IS NULL OR o.ended_ts>=?1)
               AND (o.cleared_ts IS NULL OR o.cleared_ts>=?1)
             ORDER BY o.offer_id",
        )?;
        let mut out = vec![];
        for r in query.query_map([night.start], row_value)? {
            let mut row = r?;
            let pick = row["status"] == "app" && row["mode"] == "overnight";
            let end = if !pick {
                None
            } else if let Some(t) = row["window_end_ts"].as_i64() {
                Some(t)
            } else {
                Some(
                    overnight::execution_schedule(
                        row.int("shown_ts"),
                        p.horizon_h,
                        p.play_start_h,
                        p.play_end_h,
                        &self.cfg.display_tz,
                    )?
                    .buy_end_at,
                )
            };
            let ask = if row["status"] == "app" {
                row["rec_ask"].as_i64()
            } else {
                None
            };
            extend(
                &mut row,
                json!({"pick":pick,"window_end":end,"quoted_ask":ask}),
            );
            out.push(row);
        }
        Ok(out)
    }

    fn list_price(
        &self,
        item: i64,
        done: i64,
        spent: i64,
        quoted_ask: Option<i64>,
    ) -> Result<Option<i64>> {
        if done <= 0 || spent <= 0 || filters::resale_supported(item).is_some() {
            return Ok(None);
        }
        let cost = spent / done + i64::from(spent % done != 0);
        let call = verdict::held_call(
            done,
            Some(cost),
            self.now,
            &self.snap.recent_buckets(item)?,
            self.snap.recent_ts.is_empty(),
            self.exempt.contains(&item),
            None,
            self.params,
            quoted_ask,
        )?;
        Ok(call
            .price
            .filter(|_| call.action.as_deref() == Some("list")))
    }

    fn night_picks_shown(&self) -> Result<bool> {
        self.checklists
            .night_picks_shown
            .get_or_try_init(|| {
                let Some(night) = self.last_night()? else {
                    return Ok(false);
                };
                Ok(self
                    .conn
                    .prepare_cached(
                        "SELECT 1 FROM recommendation_exposures e JOIN screener_recommendations r
                 USING(rec_id) WHERE r.mode='overnight' AND r.record_only IS NULL
                 AND e.shown_ts<?1 AND e.window_end_ts>?1 LIMIT 1",
                    )?
                    .exists([night.start])?)
            })
            .copied()
    }

    pub(super) fn morning_due(&self) -> Result<bool> {
        let Some(night) = self.last_night()? else {
            return Ok(false);
        };
        let mut left = 0;
        for e in &self.board {
            if (e["side"] == "buy" || e["verdict"] == "sell_complete")
                && e["verdict"] != "personal_buy"
                && self
                    .placed_at(e)?
                    .is_some_and(|placed| placed < night.start)
            {
                left += 1
            }
        }
        let since = if let Some(end) = night.end {
            self.conn
                .prepare_cached("SELECT 1 FROM event_offers WHERE placed_ts>=? LIMIT 1")?
                .exists([end])?
        } else {
            false
        };
        Ok(start_of_day::due(
            Some(night),
            left,
            self.night_picks_shown()?,
            since,
        ))
    }

    fn plan_with(&self, amount: i64, slots: i64) -> Result<Self> {
        let ctx = Context {
            liquid: amount,
            slots: Some(slots),
            ..self.ctx.clone()
        };
        let mut budget = self.budget.clone();
        extend(
            &mut budget,
            json!({"amount":amount,"slots":slots,"reserved_slots":0,"freed":0,"cancels":0}),
        );
        Self::new(
            self.conn,
            self.cfg,
            self.now,
            self.query,
            self.params,
            Some((ctx, budget)),
        )
    }

    fn morning_bids(
        &self,
        steps: &mut Steps,
        active: Vec<Value>,
        night: Option<Night>,
        night_bids: &[Value],
    ) -> Result<()> {
        let by_offer = night_bids
            .iter()
            .map(|b| (b.int("offer_id"), b))
            .collect::<BTreeMap<_, _>>();
        for mut e in active {
            let placed = self.placed_at(&e)?;
            if e.yes("bond_purchase") || placed.zip(night).is_none_or(|(t, n)| t >= n.start) {
                steps.today.push(e);
                continue;
            }
            let bid = self
                .slot_offers()?
                .get(&offer_key(&e))
                .and_then(|o| by_offer.get(&o.int("offer_id")))
                .copied();
            let end = bid.and_then(|b| b["window_end"].as_i64());
            let (spent, filled) = (e.int("spent"), e.int("filled"));
            let call = start_of_day::open_bid_call(
                e.int("price"),
                e.int("qty"),
                spent,
                end,
                self.now,
                filled,
                e["collected_gp"].as_i64(),
            )?;
            let ask = bid.and_then(|b| b["quoted_ask"].as_i64());
            let list_price = self.list_price(e.int("item_id"), filled, spent, ask)?;
            extend(
                &mut e,
                json!({"call":call,"pick":bid.is_some_and(|b|b.yes("pick")),"list_price":list_price}),
            );
            steps.buys.push(e);
        }
        Ok(())
    }

    fn night_result(&self, bids: &[Value]) -> Result<start_of_day::NightResult> {
        let mut views = Vec::with_capacity(bids.len());
        for b in bids {
            let (item, price, qty) = (b.int("item_id"), b.int("price"), b.int("total"));
            let (done, spent) = (b.int("night_done"), b.int("night_spent"));
            let unspent = end_of_session::freed_gp(price, qty, b.int("spent"), 0)?;
            let list_price = self.list_price(item, done, spent, b["quoted_ask"].as_i64())?;
            views.push(
                json!({"price":price,"qty":qty,"done":done,"spent":spent,"unspent":unspent,
                "pick":b["pick"],"exempt":self.exempt.contains(&item),"list_price":list_price}),
            );
        }
        Ok(start_of_day::night_result(
            &views,
            self.night_picks_shown()?,
        )?)
    }

    pub(super) fn start_of_day(&self) -> Result<&Value> {
        self.checklists
            .start_of_day
            .get_or_try_init(|| self.build_start_of_day())
    }

    fn build_start_of_day(&self) -> Result<Value> {
        let total_slots = slot_total(self.params);
        let night = self.last_night()?;
        let until = self.until()?;
        let (mut steps, active) = self.steps(&[], until)?;
        let night_bids = self.night_bids()?;
        self.morning_bids(&mut steps, active, night, &night_bids)?;
        let money = self.checklist_money(&self.ctx, total_slots, &steps)?;
        let mut rows = vec![];
        let mut order = BTreeMap::new();
        let mut scores = Value::Null;
        let stale = self.stale();
        if money.slots > 0 && money.amount > 0 && !stale {
            let plan = self.plan_with(money.amount, money.slots)?;
            let picks = plan.armed(&plan.plan_rows()?)?;
            order = buys::positions(plan.candidates()?, &picks);
            scores = plan.screen_meta()?["ml_scores"].clone();
            let mut views = plan.views(&picks, false)?;
            if views.len() != picks.len() {
                return Err("missing morning offer view".into());
            }
            for (view, candidate) in views.iter_mut().zip(picks) {
                view["candidate"] = json!(candidate);
            }
            rows = fit(views, &money);
            let priority = |r: &Value| {
                r.get("order")
                    .unwrap_or(&r["lead"])
                    .as_f64()
                    .unwrap_or_default()
            };
            rows.sort_by(|a, b| priority(b).total_cmp(&priority(a)));
        }
        let result = self.night_result(&night_bids)?;
        let candidates = rows.iter().map(|r| &r["candidate"]).collect::<Vec<_>>();
        let placed = rows.iter().map(|r| r.int("cost")).sum::<i64>();
        Ok(json!({
            "night":night,"result":result,"candidates":candidates,"order":order,"ml_scores":scores,
            "source":self.budget["source"],"as_of":self.budget["as_of"],"collect":steps.collect,
            "budget_minimum":!self.manual_cash()&&uncertain_returns(&steps.collect,&steps.buys),
            "bids":steps.buys,"today":steps.today,"sells":steps.sells,"held":steps.held,
            "leftovers":self.holdings()?.list("leftovers").len(),"money":money,"total_slots":total_slots,
            "rows":rows,"placed":placed,"stale":stale,"until":until
        }))
    }
}

#[cfg(test)]
mod tests;
