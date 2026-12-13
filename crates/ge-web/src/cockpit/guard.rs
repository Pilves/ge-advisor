//! A previous generation can bridge a short recomputation. Before serving it
//! revalidate funding, the game snapshot, watched items and exit deadlines.
//! We may withdraw a quote immediately, but never invent a newer quote here.
use super::*;
use crate::{AppState, render_cache::Served};
use ge_ledger::{ge_events, membership};

fn strip_cost(conn: &Connection, ctx: &mut Value, now: i64) -> Result<()> {
    let Some(plan) = membership::load(conn)? else {
        return Ok(());
    };
    let today = &ctx["flips"]["today"];
    let first: Option<i64> =
        conn.query_row("SELECT min(t_ms) FROM ge_bridge_events", [], |r| r.get(0))?;
    let mut start = today.int("start_ts");
    if let Some(ts) = first.filter(|t| *t != 0) {
        start = start.max(ts.div_euclid(1000));
    }
    let cost = membership::expense(&plan, start, now)?;
    ctx["net_today"] = match cost {
        Some(gp) => json!(total(i128::from(today.int("profit_gp")) - i128::from(gp))?),
        None => Value::Null,
    };
    if now >= plan.int("due") {
        ctx["renewal_due"] = membership::view(conn, &plan, now)?;
    }
    Ok(())
}

fn pending(
    conn: &Connection,
    ctx: &mut Value,
    served: &Served,
    now: i64,
    q: &PlanQuery,
    p: &Params,
) -> Result<bool> {
    let latest = ge_bridge::load(conn, now)?;
    let explicit = matches!(q.amounts(p)?, (Some(_), Some(_)));
    let unconfirmed = ge_events::unconfirmed_buys(conn, latest.as_ref(), now)?;
    let mut waiting = !explicit
        && (unconfirmed.waiting
            || (!unconfirmed.changed.is_empty() && ctx["budget"]["slots"] == 0));
    if !waiting && !served.fresh {
        let stale = served
            .parts
            .iter()
            .filter(|(k, _)| matches!(**k, "buy" | "daylow" | "sell" | "strip"))
            .filter_map(|(_, part)| part.context["ge"]["saved_at"].as_i64())
            .collect::<BTreeSet<_>>();
        for t in stale {
            if ge_events::buy_changed_since(conn, t, now)? {
                waiting = true;
                break;
            }
        }
    }
    if waiting {
        ctx["buy_snapshot_pending"] = json!(true);
        ctx["buy_funding_pending"] = json!(true);
        ctx["daylow_funding_pending"] = json!(true);
        if ctx.get("daylow").is_some() {
            extend(&mut ctx["daylow"], json!({"rows":[],"total":0}));
        }
    }
    Ok(waiting)
}

fn quote(r: &Value) -> (i64, i64, i64) {
    (r.int("item_id"), r.int("bid"), r.int("ask"))
}
fn refresh_quotes(
    conn: &Connection,
    state: &AppState,
    now: i64,
    before: &Value,
    ctx: &mut Value,
    p: &Params,
) -> Result<bool> {
    const KEYS: [&str; 3] = ["rows", "volume_flips", "ideas"];
    let snap =
        trade_log::Snapshot::new(conn, now, &state.cfg, p, reference_data::load_tax_exempt())?;
    let offers = KEYS.into_iter().flat_map(|key| before.list(key));
    let deadlines = buys::buy_quote_deadlines(&snap, offers.clone())?;
    let missing = deadlines
        .iter()
        .filter(|(_, end)| **end <= now)
        .map(|(k, _)| *k)
        .collect::<BTreeSet<_>>();
    if missing.is_empty()
        && offers
            .clone()
            .all(|r| r["exit_until"] == deadlines[&quote(r)])
    {
        return Ok(false);
    }
    for key in KEYS {
        let rows = before
            .list(key)
            .iter()
            .filter_map(|r| {
                let k = quote(r);
                if missing.contains(&k) {
                    return None;
                }
                let mut row = r.clone();
                row["exit_until"] = json!(deadlines[&k]);
                Some(row)
            })
            .collect();
        ctx[key] = Value::Array(rows);
    }
    let capital = total(
        ctx.list("rows")
            .iter()
            .map(|r| i128::from(r.int("cost")))
            .sum(),
    )?;
    let alternatives = ctx.list("ideas").iter().chain(ctx.list("volume_flips"));
    let required = alternatives
        .map(|r| r.int("cost"))
        .max()
        .unwrap_or(0)
        .max(capital);
    ctx["meta"]["plan_capital"] = json!(capital);
    ctx["buy_required_gp"] = json!(required);
    ctx["withdrawn_buy_quotes"] = json!(missing);
    Ok(true)
}

fn different_game(old: &Value, new: &Value) -> bool {
    [old, new]
        .into_iter()
        .filter_map(Value::as_object)
        .flat_map(|v| v.keys())
        .filter(|key| !matches!(key.as_str(), "saved_at" | "checked_at" | "bank_seen"))
        .any(|k| old[k] != new[k])
}

fn filter_watches(plan: &mut Value, key: &str, watched: &BTreeSet<i64>) -> bool {
    let Some(rows) = plan[key].as_array_mut() else {
        return false;
    };
    let n = rows.len();
    rows.retain(|row| !watched.contains(&row.int("item_id")));
    rows.len() != n
}

fn adjust_listing(
    ctx: &mut Value,
    key: &str,
    buys: &str,
    watched: &BTreeSet<i64>,
    query: &PlanQuery,
) -> bool {
    let plan = &mut ctx[key];
    if watched.is_empty() || plan.get("held").is_none() {
        return false;
    }
    let mut changed = filter_watches(plan, "held", watched);
    for k in ["collect", buys] {
        let rows: Vec<_> = plan
            .list(k)
            .iter()
            .map(|r| trade_log::apply_holding_watch(r.clone(), watched))
            .collect();
        changed |= rows != plan.list(k);
        plan[k] = Value::Array(rows);
    }
    let listing =
        checklists::listing_slots(plan.list("held"), plan.list("collect"), plan.list(buys));
    let slots = plan.int("total_slots");
    let money = &mut plan["money"];
    let physical = slots - money.int("staying") - money.int("leaving") - listing;
    let cap = query
        .slots
        .as_deref()
        .and_then(|v| v.trim().parse::<i64>().ok())
        .unwrap_or(slots);
    money["listing"] = json!(listing);
    money["slots"] = json!(physical.min(cap).max(0));
    changed
}

struct Review<'a> {
    conn: &'a Connection,
    state: &'a AppState,
    now: i64,
    served: &'a Served,
    query: &'a PlanQuery,
    params: &'a Params,
}
impl Review<'_> {
    fn refresh(&self, ctx: &mut Value, page: bool, expired: bool) -> Result<bool> {
        let parts = &self.served.parts;
        let conn = self.conn;
        let cfg = &self.state.cfg;
        let watched = holding_watch::watched_ids(conn)?;
        let mut changed = false;
        if let Some(sell) = parts.get("sell") {
            extend(
                ctx,
                actions::verified_sell(conn, &sell.context, self.now, &watched, page, cfg)?,
            );
        }
        let mut budget = None;
        for section in ["buy", "daylow"] {
            let Some(part) = parts.get(section) else {
                continue;
            };
            let before = &part.context;
            if before["budget"]["source"] != "live" || before["next_up"].is_object() {
                continue;
            }
            if budget.is_none() {
                budget =
                    Some(Cockpit::new(conn, cfg, self.now, self.query, self.params, None)?.budget);
            }
            let current = budget.as_ref().unwrap();
            let amount = current.int("amount");
            let slots = current.int("slots");
            let fits = if section == "buy" {
                before.int("buy_required_gp") <= amount
                    && (before.list("rows").len() as i64) <= slots
            } else {
                before.int("dip_required_gp") <= amount.checked_div(slots).unwrap_or(0)
            };
            if !fits || current["source"] != "live" {
                ctx[format!("{section}_funding_pending")] = json!(true);
                if section == "daylow" {
                    extend(&mut ctx["daylow"], json!({"rows":[],"total":0}));
                }
                changed = true;
            }
        }
        if let Some(buy) = parts.get("buy")
            && !ctx.yes("buy_funding_pending")
        {
            changed |= refresh_quotes(conn, self.state, self.now, &buy.context, ctx, self.params)?;
        }
        if !watched.is_empty() {
            for (section, key, rows) in [("bank", "bank", "rows"), ("overnight", "night", "holds")]
            {
                if parts.contains_key(section) {
                    changed |= filter_watches(&mut ctx[key], rows, &watched);
                }
            }
        }
        for (section, key, buys) in [("night", "eos", "open_buys"), ("morning", "sod", "bids")] {
            let Some(part) = parts.get(section) else {
                continue;
            };
            if !expired {
                let latest = ge_bridge::load(conn, self.now)?.unwrap_or(Value::Null);
                if different_game(&part.context["ge"], &latest)
                    || !Cockpit::new(conn, cfg, self.now, self.query, self.params, None)?
                        .cached_checklist_fits(&ctx[key], buys)?
                {
                    ctx[format!("{section}_funding_pending")] = json!(true);
                    changed = true;
                    continue;
                }
            }
            changed |= adjust_listing(ctx, key, buys, &watched, self.query);
        }
        Ok(changed)
    }
}

pub(super) fn served_context(
    state: &AppState,
    served: &Served,
    names: &[&str],
    now: i64,
    query: &PlanQuery,
    page: bool,
) -> Result<Value> {
    let mut ctx = if page {
        served.parts["page"].context.clone()
    } else {
        json!({})
    };
    for &name in names {
        extend(&mut ctx, served.parts[name].context.clone());
    }
    ctx["now"] = json!(now);
    ctx["market"]["age_s"] = json!(ctx["market"]["newest_ts"].as_i64().map(|t| now - t));
    let expired = ctx["eos"]["schedule"]["buy_end_at"]
        .as_i64()
        .is_some_and(|t| now >= t);
    ctx["night_expired"] = json!(expired);
    let mut changed =
        expired && !served.fresh && names.contains(&"night") && ctx["eos"].get("money").is_some();
    let params = settings::load_params("session");
    let strip = names.contains(&"strip");
    if names
        .iter()
        .any(|name| matches!(*name, "buy" | "daylow" | "sell" | "strip"))
    {
        let conn = db::account_connection(&state.cfg)?;
        let tx = conn.unchecked_transaction()?;
        if strip {
            strip_cost(&tx, &mut ctx, now)?;
        }
        changed |= pending(&tx, &mut ctx, served, now, query, &params)?;
        tx.commit()?;
    }
    let guarded = !served.fresh && names.iter().any(|name| *name != "strip");
    if state.cache.started() && (strip || guarded) {
        let conn = db::account_connection(&state.cfg)?;
        let tx = conn.unchecked_transaction()?;
        if strip {
            ctx["sync"] = crate::freshness::strip(&tx, now, &state.cfg, &state.pulse, None, None)?;
        }
        if guarded {
            let review = Review {
                conn: &tx,
                state,
                now,
                served,
                query,
                params: &params,
            };
            changed |= review.refresh(&mut ctx, page, expired)?;
        }
        tx.commit()?;
    }
    ctx["updating"] = json!({});
    if !served.fresh {
        for name in served.parts.keys() {
            ctx["updating"][*name] =
                json!({"computed_at":served.computed_at,"generation":served.generation});
        }
    }
    ctx["pending_changed"] = json!(changed || ctx.yes("pending_changed"));
    Ok(ctx)
}

#[cfg(test)]
mod tests;
