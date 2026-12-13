//! GE Bridge profit report and versioned membership edits.

use crate::forms::Form;
use crate::query::{Parameters, Query};
use crate::{AppState, Error, Result, blocking};
use axum::{
    Router,
    extract::State,
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Redirect, Response},
    routing::{get, post},
};
use ge_ledger::{bid_test, bridge_views, ge_bridge, membership};
use ge_store::{db, settings};
use jiff::{Timestamp, civil::Date};
use rusqlite::{Connection, TransactionBehavior};
use serde::Deserialize;
use serde_json::{Value, json};

const TRIPS_PER_PAGE: usize = 20;
const INVALID: &str = "Choose a 1-bond or 3-bond plan, expiry date and bond count.";
const CONFLICT: &str = "The plan has already changed. Review the saved values below.";

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/pnl", get(profit_page))
        .route("/pnl/membership", post(update_membership))
}

#[derive(Deserialize)]
struct ReportQuery {
    page: Option<usize>,
}

impl Parameters for ReportQuery {
    fn check(query: &mut crate::query::Fields) {
        query.integer("page", Some(1), None);
    }
}

async fn profit_page(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<ReportQuery>,
) -> Result<Response> {
    let page = q.page.unwrap_or(1);
    blocking(move || render_profit(&state, &headers, page, None, StatusCode::OK)).await
}

fn expiry(plan: &Value, tz: &str) -> Result<Date> {
    let due = plan["due"].as_i64().ok_or("membership expiry missing")?;
    let date = Timestamp::from_second(due)?.in_tz(tz)?.date();
    if date.year() < 1 {
        return Err(Error::http(422, "year is out of range"));
    }
    Ok(date)
}

fn render_profit(
    state: &AppState,
    headers: &HeaderMap,
    page: usize,
    error: Option<&str>,
    status: StatusCode,
) -> Result<Response> {
    let now = state.now();
    let tz = &state.cfg.display_tz;
    let conn = db::account_connection(&state.cfg)?;
    let tx = conn.unchecked_transaction()?;
    let ge = ge_bridge::load(&tx, now)?;
    let mut report = bridge_views::profit_report(&tx, now, tz, ge.as_ref())?;
    let plan = membership::load(&tx)?;
    let mut renewal = None;
    let mut expires = None;
    if let Some(plan) = &plan {
        renewal = Some(membership::view(&tx, plan, now)?);
        membership::apply_to_report(&mut report, plan, now)?;
        expires = Some(expiry(plan, tz)?.to_string());
    }
    let test = bid_test::status(&tx, now, settings::load_params("session").bid_experiment)?;
    tx.commit()?;
    let trips = report["trips"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let pages = trips.len().div_ceil(TRIPS_PER_PAGE).max(1);
    let page = page.min(pages);
    let slice = &trips[(page - 1) * TRIPS_PER_PAGE..trips.len().min(page * TRIPS_PER_PAGE)];
    let mut response = state.render(
        headers,
        "pnl.html",
        json!({
            "r":report,"renewal":renewal,"membership_error":error,"expiry":expires,
            "trips":slice,"page":page,"pages":pages,"tz":tz,"now":now,"test":test,
        }),
    )?;
    *response.status_mut() = status;
    Ok(response)
}

#[derive(Deserialize)]
struct MembershipForm {
    action: String,
    version: i64,
    bonds: Option<i64>,
    expires: Option<Date>,
    held: Option<i64>,
    displayed_held: Option<i64>,
    #[serde(default)]
    paid_gp: String,
}

fn edit(conn: &Connection, now: i64, tz: &str, f: MembershipForm) -> Result<Value> {
    let existing = membership::load(conn)?;
    let version = existing
        .as_ref()
        .and_then(|p| p["version"].as_i64())
        .unwrap_or(0);
    if f.version != version {
        return Err(Error::http(409, CONFLICT));
    }
    let updated = match (f.action.as_str(), f.bonds, f.expires, f.held) {
        ("save", Some(bonds), Some(date), Some(held)) => membership::configure(
            conn,
            existing.as_ref(),
            now,
            tz,
            date,
            bonds,
            held,
            f.displayed_held,
        )?,
        ("redeem", _, _, _) => {
            let mut plan = existing.ok_or_else(|| Error::http(422, INVALID))?;
            let paid = if f.paid_gp.is_empty() {
                None
            } else {
                Some(settings::parse_gp(&f.paid_gp)?.get())
            };
            membership::redeem(conn, &mut plan, now, paid)?;
            plan
        }
        _ => return Err(Error::http(422, INVALID)),
    };
    // A redemption can advance the date beyond the displayable year range.
    expiry(&updated, tz)?;
    Ok(updated)
}

fn form_error(
    state: &AppState,
    headers: &HeaderMap,
    status: StatusCode,
    message: &str,
) -> Result<Response> {
    if headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("text/html"))
    {
        render_profit(state, headers, 1, Some(message), status)
    } else {
        Err(Error::http(status.as_u16(), message))
    }
}

async fn update_membership(
    State(state): State<AppState>,
    headers: HeaderMap,
    form: Result<Form<MembershipForm>>,
) -> Result<Response> {
    if !state.same_site(&headers) {
        return Err(Error::http(
            403,
            "Membership changes must be submitted from this site.",
        ));
    }
    let Form(form) = form.map_err(|_| Error::http(422, INVALID))?;
    if form.version < 0
        || form.expires.is_some_and(|date| date.year() < 1)
        || form
            .held
            .is_some_and(|n| !(0..=i32::MAX as i64).contains(&n))
        || form.displayed_held.is_some_and(|n| n < 0)
    {
        return Err(Error::http(422, INVALID));
    }
    blocking(move || {
        let mut conn = db::account_connection(&state.cfg)?;
        // Read, validate the version, and save under one write lock. In
        // particular a duplicate redemption cannot advance the plan twice.
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let result = edit(&tx, state.now(), &state.cfg.display_tz, form);
        match result {
            Ok(plan) => {
                membership::save(&tx, &plan)?;
                tx.commit()?;
                Ok(Redirect::to("/pnl#membership").into_response())
            }
            Err(error) => {
                tx.rollback()?;
                let (status, message) = match error {
                    Error::Http { status, message } => (status, message),
                    Error::Store(ge_store::Error::Invalid(message))
                    | Error::Ledger(ge_ledger::Error::Invalid(message)) => {
                        (StatusCode::UNPROCESSABLE_ENTITY, message)
                    }
                    Error::Time(_)
                    | Error::Ledger(ge_ledger::Error::Time(_))
                    | Error::Ledger(ge_ledger::Error::Overflow) => (
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "Membership date or amount is outside the supported range.".into(),
                    ),
                    other => return Err(other),
                };
                form_error(&state, &headers, status, &message)
            }
        }
    })
    .await
}
