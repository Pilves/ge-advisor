//! GE collector snapshots, Positions and the holding controls.
use std::collections::BTreeMap;

use axum::{
    Json, Router,
    body::Bytes,
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Redirect, Response},
    routing::{get, post},
};
use ge_core::{
    filters::UNTRADEABLE_BOND,
    pynum::{median, round},
    tax::net_proceeds,
};
use ge_ledger::{
    Fields, bank_snapshot, bridge_views, fu_snapshot, ge_bridge, ge_events, holding_watch,
};
use ge_store::{db, reference_data, settings};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{Snapshot, holdings_view, item_name, payload, require_htmx, slot_board};
use crate::{
    AppState, Error, Result, blocking,
    forms::{Form, StrictForm},
};

pub(super) fn router() -> Router<AppState> {
    Router::new()
        .route("/integration/flipping-utilities", post(fu_update))
        .route("/integration/bank-memory", post(bank_update))
        .route("/integration/ge-bridge", post(ge_update))
        .route("/positions", get(positions))
        .route("/holdings/{item_id}/hold", post(hold))
        .route("/holdings/{item_id}/release", post(release))
        .route("/holdings/{item_id}/dismiss", post(dismiss))
        .route("/holdings/{item_id}/restore", post(restore))
        .route("/holdings/forget-gone", post(forget_gone))
        .route("/holdings/forgotten/restore", post(restore_forgotten))
}

fn stored(conn: &Connection, sql: &str) -> Result<Option<String>> {
    Ok(conn
        .prepare_cached(sql)?
        .query_row([], |r| r.get(0))
        .optional()?)
}
const BANK: &str = "SELECT items_json FROM bank_snapshot WHERE id=1";
const SLOTS: &str = "SELECT slots_json FROM fu_snapshot WHERE id=1";

fn bridge_view(conn: &Connection, now: i64) -> Result<Option<Value>> {
    let mut ge = ge_bridge::load(conn, now)?;
    if let Some(fields) = ge.as_mut().and_then(Value::as_object_mut) {
        fields.shift_remove("saved_at");
        fields.shift_remove("checked_at");
    }
    Ok(ge)
}

enum Feed {
    Fu,
    Bank,
    Bridge,
}

/// A heartbeat updates liveness. Only a change to the actual observations
/// needs to wake subscribers to the full board.
async fn upload(
    state: AppState,
    headers: HeaderMap,
    body: Bytes,
    feed: Feed,
) -> Result<Json<Value>> {
    require_htmx(&headers)?;
    let now = state.now();
    blocking(move || {
        let request = payload(&headers, &body)?;
        let conn = db::account_connection(&state.cfg)?;
        match feed {
            Feed::Fu => {
                let before = stored(&conn, SLOTS)?;
                fu_snapshot::save(&conn, &request, now)?;
                state
                    .pulse
                    .record("fu", now as f64, stored(&conn, SLOTS)? != before);
            }
            Feed::Bank => {
                let before = stored(&conn, BANK)?;
                bank_snapshot::save(&conn, &request, now)?;
                state
                    .pulse
                    .record("bank", now as f64, stored(&conn, BANK)? != before);
            }
            Feed::Bridge => {
                let before = bridge_view(&conn, now)?;
                let bank = stored(&conn, BANK)?;
                ge_bridge::save(&conn, &request, now, Some(&state.cfg))?;
                state
                    .pulse
                    .record("snapshot", now as f64, bridge_view(&conn, now)? != before);
                if stored(&conn, BANK)? != bank {
                    state.pulse.record("bank", now as f64, true);
                }
            }
        }
        Ok(Json(json!({"ok":true})))
    })
    .await
}

async fn fu_update(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    upload(state, headers, body, Feed::Fu).await
}
async fn bank_update(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    upload(state, headers, body, Feed::Bank).await
}
async fn ge_update(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    upload(state, headers, body, Feed::Bridge).await
}

fn price_bank(snap: &Snapshot<'_>, bank: &mut Value) -> Result<()> {
    let Some(items) = bank["items"].as_array_mut() else {
        return Ok(());
    };
    for item in &mut *items {
        let id = item.int("item_id");
        let name = item_name(snap.conn, id)?;
        let known = name.is_some();
        item["name"] = json!(name.unwrap_or_else(|| format!("Item {id}")));
        item["catalogued"] = json!(known);
        item["ask"] = Value::Null;
        item["proceeds"] = Value::Null;
        if !known
            || matches!(id, 995 | 13204 | UNTRADEABLE_BOND)
            || snap.holding_watches.contains_key(&id)
        {
            continue;
        }
        let prices = snap
            .recent_buckets(id)?
            .iter()
            .filter(|b| b.ts >= snap.now - 1800 && b.high_vol > 0.)
            .filter_map(|b| b.avg_high)
            .filter(|p| (1.0..=(1u64 << 53) as f64).contains(p))
            .collect::<Vec<_>>();
        if !prices.is_empty() {
            let ask = (round(median(&prices)) - 1).max(1);
            let unit = net_proceeds(ask, snap.exempt.contains(&id));
            item["ask"] = json!(ask);
            // The observed stack and per-unit ask can both be valid even
            // when the total proceeds cannot be represented.
            item["proceeds"] = json!(item.int("qty").checked_mul(unit));
        }
    }
    items.sort_by_key(|r| {
        (
            std::cmp::Reverse(r["proceeds"].as_i64().unwrap_or(0)),
            r.text("name").to_lowercase(),
        )
    });
    Ok(())
}

async fn positions(State(state): State<AppState>, headers: HeaderMap) -> Result<Response> {
    let now = state.now();
    blocking(move || {
        let conn = db::account_connection(&state.cfg)?;
        let params = settings::load_params("session");
        let snap = Snapshot::new(
            &conn,
            now,
            &state.cfg,
            &params,
            reference_data::load_tax_exempt(),
        )?;
        let ge = ge_bridge::load(&conn, now)?;
        let board = slot_board(&snap, ge.as_ref())?;
        let held = holdings_view(&snap, ge.as_ref(), None)?;
        let mut bank = bank_snapshot::load(&conn)?;
        if let Some(bank) = &mut bank {
            price_bank(&snap, bank)?;
        }
        state.render(
            &headers,
            "positions.html",
            json!({"ge":ge,"slot_board":board,"holdings":held,
            "now":now,"market_stale":snap.recent_ts.is_empty(),"bank":bank}),
        )
    })
    .await
}

fn row_id(text: &str) -> Option<i64> {
    let s = text.trim();
    if s.len() > 18 || !s.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    s.parse().ok().filter(|i| *i > 0)
}
fn path_id(path: &str) -> Result<i64> {
    path.parse()
        .map_err(|_| Error::http(422, "item must be an item id"))
}
fn changed() -> Response {
    (StatusCode::NO_CONTENT, [("hx-trigger", "holdings-changed")]).into_response()
}

async fn watch(state: AppState, headers: HeaderMap, id: String, release: bool) -> Result<Response> {
    if !state.same_site(&headers) {
        return Err(Error::http(
            403,
            "Holding changes must be submitted from this site",
        ));
    }
    let id = path_id(&id)?;
    if !(1..=i32::MAX as i64).contains(&id) {
        return Err(Error::http(404, "unknown item"));
    }
    blocking(move || {
        let conn = db::account_connection(&state.cfg)?;
        let saved = if release {
            holding_watch::release(&conn, id)?
        } else {
            if item_name(&conn, id)?.is_none() {
                return Err(Error::http(404, "unknown item"));
            }
            holding_watch::save(&conn, id, state.now(), &state.cfg)?;
            true
        };
        if saved {
            state.pulse.holding_preference_changed();
        }
        if headers.get("hx-request").is_some_and(|v| v == "true") {
            Ok(changed())
        } else {
            Ok(Redirect::to("/flip#sell").into_response())
        }
    })
    .await
}
async fn hold(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response> {
    watch(state, headers, id, false).await
}
async fn release(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response> {
    watch(state, headers, id, true).await
}

async fn dismiss(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    form: Result<Form<BTreeMap<String, String>>>,
) -> Result<Response> {
    require_htmx(&headers)?;
    let item = path_id(&id)?;
    let Form(fields) = form?;
    let qty = fields.get("qty").and_then(|v| row_id(v));
    blocking(move || {
        let conn = db::account_connection(&state.cfg)?;
        let name = item_name(&conn, item)?.ok_or_else(|| Error::http(404, "unknown item"))?;
        let qty = qty.ok_or_else(|| Error::http(422, "quantity must be a whole number > 0"))?;
        bridge_views::dismiss(&conn, item, qty, state.now())?;
        state.pulse.holding_preference_changed();
        let hidden = json!({"holding-dismissed":{"item_id":item,"name":name}});
        Ok((
            StatusCode::NO_CONTENT,
            [("hx-trigger", ge_ledger::json_ascii(&hidden)?)],
        )
            .into_response())
    })
    .await
}

async fn restore(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    require_htmx(&headers)?;
    let item = path_id(&id)?;
    blocking(move || {
        let conn = db::account_connection(&state.cfg)?;
        if item_name(&conn, item)?.is_none() {
            return Err(Error::http(404, "unknown item"));
        }
        if bridge_views::restore(&conn, item)? {
            state.pulse.holding_preference_changed();
        }
        Ok(StatusCode::NO_CONTENT)
    })
    .await
}

// The "Forget all" button sends an empty form. An unrecognized or
// duplicated control must never turn a single-item action into that button.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Forget {
    item: Option<String>,
}

async fn forget_gone(
    State(state): State<AppState>,
    headers: HeaderMap,
    form: Result<StrictForm<Forget>>,
) -> Result<Response> {
    require_htmx(&headers)?;
    let Form(fields) = form?;
    let target = fields
        .item
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|s| row_id(s).ok_or_else(|| Error::http(422, "item must be an item id")))
        .transpose()?;
    let now = state.now();
    blocking(move || {
        let conn = db::account_connection(&state.cfg)?;
        // Read and write under a single reservation. A repeat click observes
        // the updated units instead of consuming a second lot.
        let tx = Transaction::new_unchecked(&conn, TransactionBehavior::Immediate)?;
        let ge = ge_bridge::load(&tx, now)?;
        if !ge_events::active(&tx)? || !ge.as_ref().is_some_and(|s| s.yes("inventory_known")) {
            return Err(Error::http(
                409,
                "Log in so your inventory is current, then try again",
            ));
        }
        let mut held = bridge_views::holdings(&tx, ge.as_ref(), now, &Default::default())?;
        let mut gone: BTreeMap<i64, i64> = serde_json::from_value(held["gone"].take())?;
        if let Some(target) = target {
            gone.retain(|&id, _| id == target);
        }
        if !gone.is_empty() {
            ge_events::forget(&tx, &gone)?;
        }
        tx.commit()?;
        if !gone.is_empty() {
            state.pulse.holding_preference_changed();
        }
        Ok(changed())
    })
    .await
}

async fn restore_forgotten(
    State(state): State<AppState>,
    headers: HeaderMap,
    form: Result<Form<BTreeMap<String, String>>>,
) -> Result<Response> {
    require_htmx(&headers)?;
    let Form(fields) = form?;
    let parse = |k: &str| {
        fields
            .get(k)
            .and_then(|v| row_id(v))
            .ok_or_else(|| Error::http(422, "item and t must be whole numbers > 0"))
    };
    let (item, t) = (parse("item")?, parse("t")?);
    blocking(move || {
        let conn = db::account_connection(&state.cfg)?;
        if ge_events::unforget(&conn, item, t)? {
            state.pulse.holding_preference_changed();
        }
        Ok(changed())
    })
    .await
}
