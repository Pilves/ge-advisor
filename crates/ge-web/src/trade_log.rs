//! One market snapshot per request. Positions and the cockpit use the same
//! slot calls, held-stock advice and budget reservations.
use std::collections::{BTreeMap, BTreeSet};

use axum::{
    Router,
    body::Bytes,
    http::{HeaderMap, header},
};
use ge_core::{
    end_of_session::session_budget,
    features::BUCKET_5M,
    model::{Bucket, Context, Latest, Params},
    positions::advise_position,
    tax::checked_break_even_ask,
};
use ge_ledger::{Fields, ge_bridge, holding_watch, offer_ledger::BUY_STATES};
use ge_screen::screener;
use ge_store::{config::Config, quality, settings};
use rusqlite::{Connection, OptionalExtension, Row};
use serde_json::{Value, json};

use crate::{AppState, Error, Result};

mod board;
mod holdings;
mod routes;
pub use board::{apply_holding_watch, slot_board};
pub use holdings::{holding_watch_rows, holdings_view, waiting_banked};

pub(crate) fn routes() -> Router<AppState> {
    routes::router()
}

pub(crate) fn require_htmx(headers: &HeaderMap) -> Result<()> {
    if headers.get("hx-request").is_some_and(|v| v == "true") {
        return Ok(());
    }
    Err(Error::http(
        403,
        "trade-log writes are accepted from the app's htmx forms only",
    ))
}

pub(crate) fn payload(headers: &HeaderMap, body: &Bytes) -> Result<Value> {
    // FastAPI permits a missing content type and explicit application/*+json.
    // Send only a short validation message, never raw collector contents.
    let bad = || Error::http(422, "invalid JSON object");
    if let Some(value) = headers.get(header::CONTENT_TYPE) {
        let mime = value
            .to_str()
            .map_err(|_| bad())?
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if mime != "application/json"
            && !(mime.starts_with("application/") && mime.ends_with("+json"))
        {
            return Err(bad());
        }
    }
    let data: Value = serde_json::from_slice(body).map_err(|_| bad())?;
    if !data.is_object() {
        return Err(bad());
    }
    Ok(data)
}

fn checked(x: i128) -> Result<i64> {
    i64::try_from(x).map_err(|_| Error::Overflow)
}
fn ceil_div(total: i64, qty: i64) -> i64 {
    total.div_euclid(qty) + i64::from(total.rem_euclid(qty) != 0)
}

pub fn item_name(conn: &Connection, item_id: i64) -> Result<Option<String>> {
    Ok(conn
        .prepare_cached("SELECT name FROM items WHERE item_id=?")?
        .query_row([item_id], |r| r.get(0))
        .optional()?)
}

fn bucket(row: &Row<'_>) -> rusqlite::Result<Bucket> {
    Ok(Bucket {
        ts: row.get(0)?,
        avg_high: row.get(1)?,
        high_vol: row.get(2)?,
        avg_low: row.get(3)?,
        low_vol: row.get(4)?,
    })
}

pub struct Snapshot<'a> {
    pub conn: &'a Connection,
    pub now: i64,
    pub cfg: &'a Config,
    pub params: &'a Params,
    pub exempt: &'a BTreeSet<i64>,
    pub recent_ts: Vec<i64>,
    pub holding_watches: BTreeMap<i64, Value>,
}

impl<'a> Snapshot<'a> {
    pub fn new(
        conn: &'a Connection,
        now: i64,
        cfg: &'a Config,
        params: &'a Params,
        exempt: &'a BTreeSet<i64>,
    ) -> Result<Self> {
        let mut recent_ts = screener::recent_bucket_ts(conn, now, cfg, params.k_recent)?.0;
        let stale = quality::bucket_stale_after_s("5m", cfg)?;
        if recent_ts.last().is_some_and(|ts| now - ts > stale) {
            recent_ts.clear();
        }
        let holding_watches = holding_watch::plans(conn, now, cfg)?;
        Ok(Self {
            conn,
            now,
            cfg,
            params,
            exempt,
            recent_ts,
            holding_watches,
        })
    }
    pub fn recent_buckets(&self, item: i64) -> Result<Vec<Bucket>> {
        if self.recent_ts.is_empty() {
            return Ok(vec![]);
        }
        Ok(self
            .conn
            .prepare_cached(
                "SELECT ts,avg_high,high_vol,avg_low,low_vol FROM bucket_5m
            WHERE item_id=? AND ts IN (SELECT value FROM json_each(?)) ORDER BY ts",
            )?
            .query_map((item, serde_json::to_string(&self.recent_ts)?), bucket)?
            .collect::<rusqlite::Result<_>>()?)
    }
    fn buckets_since(&self, item: i64, since: i64) -> Result<Vec<Bucket>> {
        if self.recent_ts.is_empty() {
            return Ok(vec![]);
        }
        let suspects =
            quality::suspect_buckets(self.conn, "5m", since, self.now, self.cfg.suspect_share)?;
        let mut history = self
            .conn
            .prepare_cached(
                "SELECT ts,avg_high,high_vol,avg_low,low_vol FROM bucket_5m
            WHERE item_id=? AND ts>=? AND ts<=? ORDER BY ts",
            )?
            .query_map([item, since, self.now - BUCKET_5M], bucket)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        history.retain(|b| !suspects.contains(&b.ts));
        Ok(history)
    }
    fn latest(&self, item: i64) -> Result<Option<Latest>> {
        if self.recent_ts.is_empty() {
            return Ok(None);
        }
        Ok(self
            .conn
            .prepare_cached("SELECT high,high_time,low,low_time FROM latest WHERE item_id=?")?
            .query_row([item], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
            .optional()?)
    }
}

fn cash_context(ge: Option<&Value>, now: i64, cfg: &Config, mode: &str) -> Result<Context> {
    let cash = match ge {
        None => settings::DEFAULT_OPENING_LIQUID,
        Some(ge) if !ge.yes("cash_known") => 0,
        Some(ge) if mode == "overnight" && ge.yes("total_cash_known") => ge
            .int("inventory_cash")
            .checked_add(ge.int("bank_cash"))
            .ok_or(Error::Overflow)?,
        // With the bank unseen, carried coins are a safe minimum for any plan.
        Some(ge) => ge.int("inventory_cash"),
    };
    Ok(Context {
        now,
        bankroll: cash,
        liquid: cash,
        display_tz: cfg.display_tz.clone(),
        ..Context::default()
    })
}

pub fn screen_context(conn: &Connection, now: i64, cfg: &Config, mode: &str) -> Result<Context> {
    cash_context(ge_bridge::load(conn, now)?.as_ref(), now, cfg, mode)
}

/// A connected session sizes from carried coins. Overnight can also size
/// from the observed bank. A last-seen board cannot fund live cancellations.
#[allow(clippy::too_many_arguments)]
pub fn plan_context(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    exempt: &BTreeSet<i64>,
    params: &Params,
    mode: &str,
    budget: Option<i64>,
    slots: Option<i64>,
    board: Option<&[Value]>,
) -> Result<(Context, Value)> {
    let ge = ge_bridge::load(conn, now)?;
    let mut ctx = cash_context(ge.as_ref(), now, cfg, mode)?;
    let mut free = screener::free_slots(conn, params, Some(now))?;
    let (mut kept, mut freed, mut cancels, mut raise_cash) = (0, 0, 0, 0);
    let mut source = "example";
    let mut as_of = None;
    if let Some(ge) = ge.as_ref() {
        as_of = ge["saved_at"].as_i64();
        if ge.yes("fresh") {
            source = "live";
            let mut listing = BTreeSet::new();
            let mut collect = vec![];
            if let Some(board) = board.filter(|_| mode == "session" && ge.yes("cash_known")) {
                if budget.is_none() && slots.is_none() {
                    raise_cash = checked(
                        board
                            .iter()
                            .filter_map(|s| s["raise_cash"].as_i64())
                            .map(i128::from)
                            .sum(),
                    )?;
                    for s in board.iter().filter(|s| {
                        s["side"] == "buy" && s["action"] == "reprice" && s.int("listing_qty") > 0
                    }) {
                        collect.push(json!({"item_id":s["item_id"],"qty":s["listing_qty"]}));
                    }
                }
                let cancel: Vec<_> = board
                    .iter()
                    .filter(|e| e["side"] == "buy" && e["action"] == "cancel")
                    .map(|s| (s.int("item_id"), s.int("cancel_cash"), s.int("listing_qty")))
                    .collect();
                let plan = session_budget(ctx.liquid - raise_cash, free, &cancel)?;
                listing = plan.listing_items;
                ctx.liquid = plan.amount;
                free = plan.slots;
                freed = plan.freed;
                cancels = plan.bids;
            }
            if ge.yes("inventory_known") || !collect.is_empty() {
                let snap = Snapshot::new(conn, now, cfg, params, exempt)?;
                let cash = if ge.yes("cash_known") {
                    ge.int("inventory_cash")
                } else {
                    0
                };
                let mut inventory = ge.clone();
                if !collect.is_empty() {
                    let mut carried = if ge.yes("inventory_known") {
                        ge.list("inventory").to_vec()
                    } else {
                        vec![]
                    };
                    carried.extend(collect);
                    inventory["inventory_loaded"] = json!(true);
                    inventory["inventory"] = Value::Array(carried);
                }
                kept = free.min(holdings::reserved_sell_slots(
                    &snap, &inventory, cash, &listing,
                )?);
                free -= kept;
            }
        } else {
            source = "last_seen";
            let bank = if mode == "overnight"
                && ge.yes("bank_loaded")
                && ge["bank_seen"].as_i64().is_some_and(|t| t != 0)
            {
                ge.int("bank_cash")
            } else {
                0
            };
            ctx.liquid = ge
                .int("inventory_cash")
                .checked_add(bank)
                .ok_or(Error::Overflow)?;
            ctx.bankroll = ctx.liquid;
            if ge.yes("inventory_loaded") && ge.get("inventory").is_some() {
                let snap = Snapshot::new(conn, now, cfg, params, exempt)?;
                kept = free.min(holdings::reserved_sell_slots(
                    &snap,
                    ge,
                    ge.int("inventory_cash"),
                    &BTreeSet::new(),
                )?);
                free -= kept;
            }
        }
    }
    if let Some(manual) = budget {
        ctx.bankroll = manual;
        ctx.liquid = manual;
    }
    if let Some(n) = slots {
        free = n;
        kept = 0;
    }
    if budget.is_some() || slots.is_some() {
        source = "manual";
        as_of = Some(now);
        freed = 0;
        cancels = 0;
        raise_cash = 0;
    }
    ctx.slots = Some(free);
    let mut plan = json!({"source":source,"amount":ctx.liquid,"as_of":as_of,"slots":free,
        "reserved_slots":kept,"freed":freed,"cancels":cancels});
    if raise_cash != 0 {
        plan["raise_cash"] = json!(raise_cash);
    }
    Ok((ctx, plan))
}

pub fn what_if(
    budget: Option<&str>,
    slots: Option<&str>,
    params: &Params,
) -> Result<(Option<i64>, Option<i64>)> {
    let gp = budget
        .filter(|v| !v.is_empty())
        .map(|v| settings::parse_gp(v).map_err(|e| Error::http(400, format!("budget {e}"))))
        .transpose()?;
    let n = if let Some(value) = slots.filter(|v| !v.is_empty()) {
        let most = if params.members {
            params.slots
        } else {
            params.slots.min(3)
        };
        let n = value.trim().parse::<i64>().unwrap_or_default();
        if !(1..=most).contains(&n) {
            return Err(Error::http(
                400,
                format!("slots must be a whole number from 1 to {most}"),
            ));
        }
        Some(n)
    } else {
        None
    };
    Ok((gp.map(i64::from), n))
}

pub fn snapshot_sell_advice(snap: &Snapshot<'_>, fu: Option<&Value>) -> Result<Vec<Value>> {
    let Some(fu) =
        fu.filter(|s| snap.now - s.int("saved_at") <= 300 && snap.now - s.int("checked_at") <= 300)
    else {
        return Ok(vec![]);
    };
    let mut result = vec![];
    for slot in fu.list("slots") {
        if !BUY_STATES.contains(&slot.text("state"))
            || slot.int("filled") <= 0
            || slot.int("price") <= 0
        {
            continue;
        }
        let id = slot.int("item_id");
        let exempt = snap.exempt.contains(&id);
        let price = slot.int("price");
        // Historical FU snapshots allow the entire SQLite integer range.
        // Preserve the observation but only offer a representable exit.
        if checked_break_even_ask(price, exempt).is_none() {
            continue;
        }
        let advice = advise_position(
            slot.int("filled"),
            price,
            snap.now,
            snap.now,
            &snap.recent_buckets(id)?,
            snap.params,
            exempt,
        );
        result.push(json!({"slot":slot,"advice":advice}));
    }
    Ok(result)
}
