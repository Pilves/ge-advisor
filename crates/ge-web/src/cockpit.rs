//! Build the dashboard from one SQLite read snapshot. The recommendation log
//! is updated separately after a response has been sent to the browser.
mod actions;
mod buys;
mod checklists;
mod guard;
mod records;
mod routes;
use crate::{Error, Result, render_cache::Event, trade_log};
use ge_core::{
    model::{Candidate, Context, Params},
    shadow::Scores,
};
use ge_ledger::{Fields, ge_bridge, holding_watch};
use ge_ledger::{bridge_views, fu_snapshot};
use ge_screen::screener;
use ge_store::{config::Config, ignore_list, quality, reference_data, settings};
use ge_store::{db, pulse::Pulse};
pub(crate) use records::{Recordings, record_after_compression};
pub(crate) use routes::routes;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const ORDER: [&str; 9] = [
    "strip",
    "sell",
    "page",
    "daylow",
    "bank",
    "buy",
    "overnight",
    "night",
    "morning",
];
pub(crate) const DEFAULT_PAGE: [&str; 6] = ["strip", "sell", "page", "daylow", "bank", "buy"];

#[derive(Clone, Debug, Hash, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PlanQuery {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slots: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sell_hour: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub started: Option<i64>,
}
impl PlanQuery {
    fn amounts(&self, p: &Params) -> Result<(Option<i64>, Option<i64>)> {
        trade_log::what_if(self.budget.as_deref(), self.slots.as_deref(), p)
    }
    fn qs(&self) -> String {
        let data = crate::navigation::encode(self);
        if data.is_empty() {
            data
        } else {
            format!("?{data}")
        }
    }
    fn back_qs(&self) -> String {
        Self {
            budget: self.budget.clone(),
            slots: self.slots.clone(),
            ..Self::default()
        }
        .qs()
    }
}
#[derive(Clone, Default)]
pub(crate) struct Part {
    pub context: Value,
    pub rows: Vec<Candidate>,
    pub mode: &'static str,
    pub window_end: Option<i64>,
    pub scores: BTreeMap<i64, Scores>,
    pub sells: Vec<Value>,
    pub computed_at: i64,
}

pub(crate) fn context(conn: &Connection, now: i64, cfg: &Config) -> Result<Context> {
    let p = settings::load_params("session");
    let exempt = reference_data::load_tax_exempt();
    let ge = ge_bridge::load(conn, now)?;
    let board = if ge.as_ref().is_some_and(|g| g.yes("fresh")) {
        Some(trade_log::slot_board(
            &trade_log::Snapshot::new(conn, now, cfg, &p, exempt)?,
            ge.as_ref(),
        )?)
    } else {
        None
    };
    Ok(trade_log::plan_context(
        conn,
        now,
        cfg,
        exempt,
        &p,
        "session",
        None,
        None,
        board.as_deref(),
    )?
    .0)
}

fn extend(base: &mut Value, other: Value) {
    let Value::Object(data) = other else { return };
    if let Value::Object(map) = base {
        map.extend(data);
    } else {
        *base = Value::Object(data);
    }
}
fn total(a: i128) -> Result<i64> {
    a.try_into().map_err(|_| Error::Overflow)
}
fn product(a: i64, b: i64) -> Result<i64> {
    total(a as i128 * b as i128)
}

struct Cockpit<'a> {
    conn: &'a Connection,
    cfg: &'a Config,
    now: i64,
    query: &'a PlanQuery,
    params: &'a Params,
    exempt: &'static BTreeSet<i64>,
    ge: Value,
    snap: trade_log::Snapshot<'a>,
    market: Value,
    watched: BTreeSet<i64>,
    ignored: BTreeSet<i64>,
    board: Vec<Value>,
    ctx: Context,
    budget: Value,
    actions: actions::ActionCache,
    buys: buys::BuyCache,
    checklists: checklists::ChecklistCache,
}
impl<'a> Cockpit<'a> {
    fn new(
        conn: &'a Connection,
        cfg: &'a Config,
        now: i64,
        query: &'a PlanQuery,
        params: &'a Params,
        plan: Option<(Context, Value)>,
    ) -> Result<Self> {
        let exempt = reference_data::load_tax_exempt();
        let ge = ge_bridge::load(conn, now)?.unwrap_or(Value::Null);
        let snap = trade_log::Snapshot::new(conn, now, cfg, params, exempt)?;
        let board = trade_log::slot_board(&snap, (!ge.is_null()).then_some(&ge))?;
        let (ctx, budget) = if let Some(plan) = plan {
            plan
        } else {
            let (gp, n) = query.amounts(params)?;
            trade_log::plan_context(
                conn,
                now,
                cfg,
                exempt,
                params,
                "session",
                gp,
                n,
                ge.yes("fresh").then_some(board.as_slice()),
            )?
        };
        let newest = screener::recent_bucket_ts(conn, now, cfg, params.k_recent)?
            .0
            .pop();
        let age = newest.map(|t| now - t);
        let stale_after = quality::bucket_stale_after_s("5m", cfg)?;
        let market =
            json!({"newest_ts":newest,"age_s":age,"stale":age.is_none_or(|s|s>stale_after)});
        Ok(Self {
            conn,
            cfg,
            now,
            query,
            params,
            exempt,
            ge,
            snap,
            market,
            watched: holding_watch::watched_ids(conn)?,
            ignored: ignore_list::ids(conn)?,
            board,
            ctx,
            budget,
            actions: Default::default(),
            buys: Default::default(),
            checklists: Default::default(),
        })
    }
    fn observed(&self) -> Option<&Value> {
        (!self.ge.is_null()).then_some(&self.ge)
    }
    fn stale(&self) -> bool {
        self.market.yes("stale")
    }
    fn plan_context(&self, p: &Params, mode: &str) -> Result<(Context, Value)> {
        let (gp, n) = self.query.amounts(p)?;
        trade_log::plan_context(
            self.conn,
            self.now,
            self.cfg,
            self.exempt,
            p,
            mode,
            gp,
            n,
            None,
        )
    }
    fn checklist_params(&self) -> Params {
        let mut p = settings::load_params("overnight");
        if let Some(h) = self.query.sell_hour {
            p.play_start_h = h;
            p.play_end_h = (h + 4) % 24 + 1;
        }
        p
    }
}

impl Cockpit<'_> {
    fn plan_schedule(&self, p: &Params) -> Result<ge_core::overnight::ExecutionSchedule> {
        Ok(ge_core::overnight::execution_schedule(
            self.query.started.unwrap_or(self.now),
            p.overnight_horizon_h as f64,
            p.play_start_h,
            p.play_end_h,
            &self.cfg.display_tz,
        )?)
    }
    fn night_schedule(&self) -> Result<ge_core::overnight::ExecutionSchedule> {
        self.plan_schedule(&self.checklist_params())
    }
    fn until(&self) -> Result<i64> {
        let p = settings::load_params("overnight");
        Ok(ge_core::overnight::execution_schedule(
            self.plan_schedule(&p)?.sell_end_at,
            1.0,
            p.play_start_h,
            p.play_end_h,
            &self.cfg.display_tz,
        )?
        .sell_end_at)
    }
    fn expires_at(&self) -> Result<i64> {
        let now = self.now;
        let mut next = if now % 300 == 0 {
            now + 1
        } else {
            (now.div_euclid(300) + 1) * 300
        };
        let mut consider = |t: i64| {
            if t > now {
                next = next.min(t)
            }
        };
        if self.query.mode.as_deref() == Some("night") {
            consider(self.night_schedule()?.buy_end_at);
        }
        if let Some(t) = self.market["newest_ts"].as_i64().filter(|_| !self.stale()) {
            consider(t + quality::bucket_stale_after_s("5m", self.cfg)? + 1);
        }
        if let Some(g) = self.observed() {
            consider(g.int("saved_at") - ge_bridge::CLOCK_AHEAD_S);
            consider(g.int("checked_at"));
            if let Some(t) = g["bank_seen"].as_i64() {
                consider(t);
                if g.yes("bank_cash_known") {
                    consider(t + ge_bridge::BANK_CASH_MAX_AGE + 1);
                }
            }
            if g.yes("fresh") {
                consider(g.int("saved_at").min(g.int("checked_at")) + ge_bridge::MAX_AGE + 1);
            }
        }
        for r in screener::buy_limit_report(self.conn, now, &[])? {
            if let Some(t) = r.next_release_at {
                consider(t)
            }
        }
        Ok(next.max(now + 1))
    }
}

impl Cockpit<'_> {
    fn section_context(&self, name: &'static str, pulse: &Pulse) -> Result<Value> {
        let mut common = json!({"now":self.now,"query":self.query,"qs":self.query.qs(),"budget":self.budget,"market":self.market,"ge":self.ge,"params":self.params});
        let extra = match name {
            "strip" => json!({
                "sync":crate::freshness::strip(self.conn,self.now,self.cfg,pulse,self.observed(),self.market["newest_ts"].as_i64())?,
                "ctx":self.ctx, "flips":bridge_views::flip_profit(self.conn,self.now,&self.cfg.display_tz)?,
                "slots_total":if self.params.members{self.params.slots}else{self.params.slots.min(3)},
                "morning_due":self.query.mode.is_none()&&self.morning_due()?,
                "idle":if self.query.mode.is_some(){Value::Null}else{self.idle()?}
            }),
            "sell" => {
                let mut fu = trade_log::snapshot_sell_advice(
                    &self.snap,
                    fu_snapshot::load(self.conn)?.as_ref(),
                )?;
                fu.retain(|row| !self.watched.contains(&row["slot"].int("item_id")));
                json!({"log_gaps":bridge_views::log_gaps(self.conn,self.now)?,"actions":self.actions()?,
                    "action_count":self.action_count()?,"near_high":self.near_high()?,"holdings":self.holdings()?,"fu_sells":fu})
            }
            "buy" => self.buy_context()?,
            "overnight" => {
                let night = self.night()?;
                let rows: Vec<Candidate> = serde_json::from_value(night["rows"].clone())?;
                json!({"night":night,"night_rows":self.views(&rows,true)?,"night_params":settings::load_params("overnight")})
            }
            "daylow" => {
                let daylow = self.daylow()?;
                let required = daylow
                    .list("rows")
                    .iter()
                    .map(|r| r.int("cost"))
                    .max()
                    .unwrap_or(0);
                json!({"daylow":daylow,"dip_required_gp":required})
            }
            "night" => {
                json!({"eos":self.end_of_session()?,"sell_hour":self.checklist_params().play_start_h,"back_qs":self.query.back_qs()})
            }
            "morning" => json!({"sod":self.start_of_day()?,"back_qs":self.query.back_qs()}),
            "bank" => json!({"bank":self.bank()?,"ctx":self.ctx}),
            _ => return Err(Error::http(404, "unknown section")),
        };
        extend(&mut common, extra);
        Ok(common)
    }
}
pub(crate) fn compute(
    cfg: &Config,
    pulse: &Pulse,
    query: &PlanQuery,
    names: &[&'static str],
    now: i64,
    publish: &mut dyn FnMut(Event),
) -> Result<()> {
    let conn = db::account_connection(cfg)?;
    let tx = conn.unchecked_transaction()?;
    let p = settings::load_params("session");
    let c = Cockpit::new(&tx, cfg, now, query, &p, None)?;
    publish(Event::Expires(c.expires_at()?));
    for &name in names {
        let context = if name == "page" {
            json!({"action_count":c.action_count()?,"buy_limits":screener::buy_limit_report(&tx,now,&[])?, "bankroll":c.ctx.bankroll})
        } else {
            c.section_context(name, pulse)?
        };
        publish(Event::Part(name, c.part(name, context)?));
    }
    tx.commit()?;
    Ok(())
}
