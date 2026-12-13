//! Record only visible recommendations. Keep quotes, shadow features and
//! experiment assignments frozen at calculation time. Timestamp the handoff
//! before waiting for a worker or a database writer.
use super::*;
use crate::{AppState, blocking, render_cache::Served};
use axum::{
    body::Body,
    http::{Method, header},
    response::Response,
};
use futures_util::StreamExt;
use ge_ledger::{bid_test, ge_events, offer_ledger, shadow_scores, shown_sells};
use ge_screen::ml_live;
use rusqlite::{Transaction, TransactionBehavior};
use std::sync::Arc;
use tokio::sync::RwLock;

fn dip(d: &Value, panel: &str, rank: Option<i64>) -> Candidate {
    let mut numbers = ge_core::model::Numbers::new();
    for key in [
        "depth",
        "record",
        "recovered",
        "at_ask_units",
        "day_low",
        "day_high",
        "far_under_week",
        "buy_limit",
        "limit_remaining",
    ] {
        numbers.insert(key.to_string(), d[key].clone());
    }
    numbers.insert(
        "capture".into(),
        json!(ge_core::overnight_signals::SELL_CAPTURE),
    );
    numbers.insert("quantity_bound".into(), d["bound"].clone());
    numbers.insert("record_only".into(), json!(true));
    numbers.insert("shown".into(), json!({"panel":panel,"rank":rank}));
    Candidate {
        item_id: d.int("item_id"),
        name: d.text("name").to_owned(),
        passed: true,
        bid: d["bid"].as_i64(),
        ask: d["ask"].as_i64(),
        unit_profit: d["unit_profit"].as_i64(),
        qty: d.int("qty"),
        capital_tied: d.int("cost"),
        numbers,
        ..Candidate::default()
    }
}

fn has_arm(row: &Candidate) -> bool {
    row.numbers
        .get("bid_arm")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty())
}
fn for_record(row: &Candidate) -> bool {
    row.numbers.get("record_only") == Some(&Value::Bool(true))
}
type Quote = (i64, Option<i64>, Option<i64>, i64);
fn quote(r: &Candidate) -> Quote {
    (r.item_id, r.bid, r.ask, r.qty)
}
fn identity(r: &Candidate) -> (Quote, Option<&str>) {
    (quote(r), r.numbers.get("bid_arm").and_then(Value::as_str))
}

struct Shown<'a> {
    order: &'a Value,
    scores: &'a Value,
    model: Option<&'a str>,
    slots: Option<i64>,
}
impl Shown<'_> {
    fn rows(&self, mut rows: Vec<Candidate>, panel: &str) -> Vec<Candidate> {
        for r in &mut rows {
            let key = r.item_id.to_string();
            let mut shown = json!({"panel":panel,"rank":self.order[&key]});
            if let Some(slots) = self.slots {
                shown["slots"] = json!(slots);
            }
            if let Some(model) = self.model {
                shown["ml_model"] = json!(model);
                if let Some(score) = self.scores.get(&key) {
                    shown["ml_score"] = score.clone();
                }
            }
            r.numbers.insert("shown".into(), shown);
        }
        rows
    }
}
impl Cockpit<'_> {
    fn shown<'a>(&'a self, order: &'a Value, scores: &'a Value, slots: Option<i64>) -> Shown<'a> {
        let model = if scores.as_object().is_some_and(|s| !s.is_empty()) {
            self.model().map(|m| m.model_id.as_str())
        } else {
            None
        };
        Shown {
            order,
            scores,
            model,
            slots,
        }
    }

    fn buy_record(&self) -> Result<Vec<Candidate>> {
        let next = self.next_up()?.is_some();
        let scores = if next {
            json!(self.next_up_scored()?.1)
        } else {
            self.screen_meta()?["ml_scores"].clone()
        };
        let order = json!(buys::positions(self.candidates()?, self.candidates()?));
        let shown = self.shown(&order, &scores, Some(self.budget.int("slots")));
        let reason = self.empty_reason()?;
        let live = reason
            .as_ref()
            .is_none_or(|r| !matches!(r.text("code"), "stale" | "no_market"));
        let plan = self.plan_rows()?;
        let panel = if reason.is_some() || !plan.is_empty() {
            "plan"
        } else {
            "next_up"
        };
        let picks = if !live {
            vec![]
        } else if panel == "plan" {
            self.armed(&plan)?
        } else {
            self.armed(&self.next_up_rows()?)?
        };
        let listed: BTreeSet<_> = picks.iter().map(quote).collect();
        let flips = if live {
            self.flip_candidates()?
                .into_iter()
                .filter(|c| !listed.contains(&quote(c)))
                .collect()
        } else {
            vec![]
        };
        let ideas = if live { self.ideas()? } else { vec![] };
        // The pre-existing sample is intentionally first. The additional
        // panels never start an experiment or receive shadow scores.
        let mut before = if next {
            let tested = self
                .armed(&self.next_up_rows()?)?
                .into_iter()
                .filter(has_arm)
                .collect();
            shown.rows(tested, "next_up")
        } else if !plan.is_empty() {
            shown.rows(self.armed(&plan)?, "plan")
        } else {
            shown.rows(self.ideas()?, "idea")
        };
        before.extend(shown.rows(self.test_flips()?, "volume_flip"));
        let recorded: BTreeSet<_> = before.iter().map(identity).collect();
        let mut rest = Vec::new();
        for (rows, kind) in [(picks, panel), (ideas, "idea"), (flips, "volume_flip")] {
            for mut r in shown.rows(rows, kind) {
                if !recorded.contains(&identity(&r)) {
                    r.numbers.insert("record_only".into(), json!(true));
                    rest.push(r);
                }
            }
        }
        before.extend(rest);
        Ok(before)
    }
    fn recordable(
        &self,
        name: &str,
        context: &Value,
    ) -> Result<(Vec<Candidate>, &'static str, Option<i64>)> {
        if self.budget["source"] == "manual" || self.stale() {
            return Ok((vec![], "", None));
        }
        let dips = |rows: &[Value], panel: &str| {
            rows.iter()
                .enumerate()
                .map(|(i, d)| dip(d, panel, Some(i as i64 + 1)))
                .collect::<Vec<_>>()
        };
        let shown = |plan: &Value, key: &str, panel: &str| -> Result<Vec<Candidate>> {
            let rows = serde_json::from_value(plan[key].clone())?;
            let scores = if panel == "morning" {
                &plan["ml_scores"]
            } else {
                &Value::Null
            };
            Ok(self.shown(&plan["order"], scores, None).rows(rows, panel))
        };
        Ok(match name {
            "buy" => (self.buy_record()?, "session", None),
            "daylow" => (
                dips(context["daylow"].list("rows"), "day_low"),
                "session",
                None,
            ),
            "overnight" => {
                let plan = &context["night"];
                let mut rows = shown(plan, "rows", "overnight")?;
                rows.extend(dips(plan.list("dips"), "overnight_dip"));
                (rows, "overnight", plan["schedule"]["buy_end_at"].as_i64())
            }
            "night" => {
                let plan = &context["eos"];
                let mut rows = shown(plan, "candidates", "night")?;
                for r in plan.list("rows").iter().filter(|r| r["kind"] == "dip") {
                    rows.push(dip(
                        r,
                        "night_dip",
                        plan["order"][r.int("item_id").to_string()].as_i64(),
                    ));
                }
                if let Some(hour) = self.query.sell_hour {
                    for row in &mut rows {
                        row.numbers["shown"]["plan_sell_hour"] = json!(hour);
                    }
                }
                (rows, "overnight", plan["schedule"]["buy_end_at"].as_i64())
            }
            "morning" => (
                shown(&context["sod"], "candidates", "morning")?,
                "session",
                None,
            ),
            _ => (vec![], "", None),
        })
    }

    pub(super) fn part(&self, name: &str, context: Value) -> Result<Part> {
        let (rows, mode, window_end) = self.recordable(name, &context)?;
        let before: Vec<_> = rows.iter().filter(|r| !for_record(r)).cloned().collect();
        let scores = if before.is_empty() {
            BTreeMap::new()
        } else {
            shadow_scores::score_rows(self.conn, &before, self.now, mode, self.cfg)
        };
        let sells = sell_record(&context, name);
        Ok(Part {
            context,
            rows,
            mode,
            window_end,
            scores,
            sells,
            computed_at: self.now,
        })
    }
}

fn sell_record(context: &Value, name: &str) -> Vec<Value> {
    let ge = if name == "sell" && context.yes("sell_verified") {
        &context["sell_ge"]
    } else {
        &context["ge"]
    };
    let stale = ge.yes("logged_in") && !ge.yes("fresh");
    let market_stale = context["market"].yes("stale");
    match name {
        "sell" => actions::sell_calls(context.list("actions"), market_stale, stale),
        "night" => actions::checklist_sell_calls(&context["eos"], name, stale),
        "morning" => actions::checklist_sell_calls(&context["sod"], name, stale),
        "bank" => actions::bank_sell_calls(&context["bank"], market_stale),
        _ => vec![],
    }
}

fn save(state: &AppState, parts: &[Part], now: i64, recorded_ms: i64) -> Result<()> {
    let conn = db::account_connection(&state.cfg)?;
    let tx = Transaction::new_unchecked(&conn, TransactionBehavior::Immediate)?;
    let mut inserted = BTreeSet::new();
    let mut sells = Vec::new();
    for p in parts {
        sells.extend_from_slice(&p.sells);
        if p.rows.is_empty() || p.window_end.is_some_and(|t| t <= now) {
            continue;
        }
        inserted.extend(offer_ledger::persist_recommendations(
            &tx,
            &p.rows,
            now,
            p.mode,
            p.window_end,
            Some(&p.scores),
            Some(p.computed_at),
            Some(recorded_ms),
        )?);
        if p.rows.iter().any(|r| !for_record(r) && has_arm(r)) {
            bid_test::mark_started(&tx, now)?;
        }
        if p.rows.iter().any(|r| {
            !for_record(r)
                && r.numbers
                    .get("ml_ranked")
                    .is_some_and(|v| v == true || v.as_str().is_some_and(|s| !s.is_empty()))
        }) {
            ml_live::mark_all_started(&tx, now)?;
        }
        if p.rows.iter().any(for_record) {
            offer_ledger::mark_shown_started(&tx, now)?;
        }
    }
    if !sells.is_empty() {
        shown_sells::record_quietly(&tx, &sells, now);
    }
    if !inserted.is_empty() {
        ge_events::reconcile_sampled_buys(
            &tx,
            &inserted,
            now,
            recorded_ms,
            (state.time() * 1000.).ceil() as i64,
        )?;
    }
    tx.commit()?;
    Ok(())
}

/// Each dispatched write holds a read guard through the SQLite commit. Taking
/// the write guard closes admission and drains all previously dispatched work.
#[derive(Default)]
pub(crate) struct Recordings {
    closed: Arc<RwLock<bool>>,
}

impl Recordings {
    pub(crate) async fn stop(&self) {
        *self.closed.write().await = true;
    }

    #[cfg(test)]
    pub(crate) async fn drain(&self) {
        drop(self.closed.write().await);
    }
}

#[derive(Clone)]
struct Exposure {
    state: AppState,
    parts: Vec<Part>,
    now: i64,
}

impl Exposure {
    fn delivered(self, pending: Option<crate::public::Recording>) {
        let Self { state, parts, now } = self;
        let recorded_ms = (state.time() * 1000.).ceil() as i64;
        let Ok(writer) = state.recordings.closed.clone().try_read_owned() else {
            return;
        };
        if *writer {
            return;
        }
        let lease = match pending {
            None => None,
            Some(guard) => {
                let Some(lease) = guard.begin() else {
                    return;
                };
                Some(lease)
            }
        };
        // Return EOF immediately. Neither a queued worker nor the SQLite
        // writer lock should delay browser delivery or move its timestamp.
        tokio::spawn(async move {
            if let Err(e) = blocking(move || {
                let (_writer, _lease) = (writer, lease);
                save(&state, &parts, now, recorded_ms)
            })
            .await
            {
                tracing::warn!(event="record_sent_failed",error=%e);
            }
        });
    }
}

pub(super) fn after_send(
    mut response: Response,
    state: AppState,
    served: &Served,
    offered: &[&str],
    context: &Value,
    now: i64,
) -> Response {
    if context.yes("night_expired") {
        return response;
    }
    let mut parts = vec![];
    for &name in offered {
        if context.yes(&format!("{name}_funding_pending")) {
            continue;
        }
        let p = &served.parts[name];
        if p.rows.is_empty() && p.sells.is_empty() {
            continue;
        }
        let mut rows = p.rows.clone();
        if name == "buy" {
            let missing = context.list("withdrawn_buy_quotes");
            rows.retain(|r| {
                !missing
                    .iter()
                    .any(|q| q[0] == r.item_id && q[1].as_i64() == r.bid && q[2].as_i64() == r.ask)
            });
        }
        // A watch or a changed inventory can remove calls from a cached panel.
        // Use the same guarded rows as the template, without re-reading the board.
        let sells = if !served.fresh && !p.sells.is_empty() {
            sell_record(context, name)
        } else {
            p.sells.clone()
        };
        if !sells.is_empty() || (!rows.is_empty() && p.window_end.is_none_or(|t| now < t)) {
            parts.push(Part {
                context: Value::Null,
                rows,
                mode: p.mode,
                window_end: p.window_end,
                scores: p.scores.clone(),
                sells,
                computed_at: p.computed_at,
            });
        }
    }
    if !parts.is_empty() {
        response
            .extensions_mut()
            .insert(Exposure { state, parts, now });
    }
    response
}

/// Run outside compression. The encoder can read all the HTML before handing
/// the first gzip frame to the server. Nothing is recorded at that point.
pub(crate) async fn record_after_compression(method: Method, mut response: Response) -> Response {
    let Some(exposure) = response.extensions_mut().remove::<Exposure>() else {
        return response;
    };
    if method != Method::GET || !response.status().is_success() {
        return response;
    }
    let (mut headers, body) = response.into_parts();
    // With a known length the HTTP server can stop polling after the last
    // data frame. This stream must reach EOF for the handoff to count.
    headers.headers.remove(header::CONTENT_LENGTH);
    let pending = exposure
        .state
        .public
        .then(crate::public::Recording::default);
    if let Some(guard) = &pending {
        headers.extensions.insert(guard.clone());
    }
    // A disconnected or dropped response never reaches the end of this
    // stream. Neither speculative preloading nor a failed render is a view.
    let stream = async_stream::stream! {
        let mut source = body.into_data_stream();
        while let Some(chunk) = source.next().await {
            let failed = chunk.is_err();
            yield chunk;
            if failed {
                return;
            }
        }
        exposure.delivered(pending);
    };
    Response::from_parts(headers, Body::from_stream(stream))
}
