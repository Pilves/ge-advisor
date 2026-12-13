//! GE Bridge log cursors, append-only event uploads and collector liveness.
//! The client can retry an upload after a failed derivation. Stored event
//! identities and the per-reader position make that retry idempotent.
use axum::{
    Json, Router,
    body::Bytes,
    extract::{Extension, State},
    http::HeaderMap,
    routing::{get, post},
};
use ge_ledger::ge_events;
use ge_store::{db, pulse::CollectorReport};
use serde_json::{Value, json};

use crate::{
    AppState, Error, Result, blocking,
    public::FoldAdmission,
    trade_log::{payload, require_htmx},
};

const MAX_ERROR: usize = 100;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/integration/ge-bridge-events/cursor", get(cursor))
        .route("/integration/ge-bridge-events", post(update))
        .route("/integration/collector", post(collector))
}

fn reader(headers: &HeaderMap) -> Result<Option<String>> {
    let id = headers
        .get("x-ge-reader")
        .map(|v| v.to_str())
        .transpose()
        .map_err(|_| Error::http(422, "invalid GE Bridge reader"))?;
    ge_events::check_reader(id)?;
    Ok(id.map(str::to_owned))
}

async fn cursor(State(state): State<AppState>, headers: HeaderMap) -> Result<Json<Value>> {
    require_htmx(&headers)?;
    let reader = reader(&headers)?;
    blocking(move || {
        let conn = db::account_connection(&state.cfg)?;
        let mut result = ge_events::cursor(&conn, reader.as_deref())?;
        result["stream"] = json!(state.pulse.link_up("stream", state.time()));
        Ok(Json(result))
    })
    .await
}

async fn update(
    State(state): State<AppState>,
    admission: Option<Extension<FoldAdmission>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    require_htmx(&headers)?;
    let reader = reader(&headers)?;
    let now = state.now();
    let pulse = state.pulse.clone();
    let open = move || -> Result<_> {
        let request = payload(&headers, &body)?;
        let conn = db::account_connection(&state.cfg)?;
        Ok((conn, request, reader))
    };
    let acknowledge = move |result: Value| {
        pulse.record(
            "events",
            now as f64,
            result["inserted"].as_u64().is_some_and(|n| n > 0),
        );
        let mut response = json!({"ok":true});
        response
            .as_object_mut()
            .unwrap()
            .extend(result.as_object().unwrap().clone());
        Ok(Json(response))
    };
    if let Some(Extension(admission)) = admission {
        let batch = blocking(move || {
            let (conn, request, reader) = open()?;
            Ok(ge_events::commit_batch(
                conn,
                &request,
                now,
                reader.as_deref(),
            )?)
        })
        .await?;
        // The raw batch can push the store over the worker threshold.
        // No SQLite transaction or blocking thread is held during admission.
        let permit = admission.permit().await?;
        blocking(move || {
            let _permit = permit;
            acknowledge(batch.finish()?)
        })
        .await
    } else {
        blocking(move || {
            let (conn, request, reader) = open()?;
            acknowledge(ge_events::save(&conn, &request, now, reader.as_deref())?)
        })
        .await
    }
}

async fn collector(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    require_htmx(&headers)?;
    let invalid = || Error::http(422, "invalid collector report");
    let request = payload(&headers, &body)?;
    let obj = request.as_object().ok_or_else(invalid)?;
    let keys = ["mode", "ok", "read", "error", "every"];
    if !keys.iter().all(|k| obj.contains_key(*k))
        || obj
            .keys()
            .any(|k| k != "since" && !keys.contains(&k.as_str()))
    {
        return Err(invalid());
    }
    let mode = match request["mode"].as_str() {
        Some(m @ ("stream" | "timer")) => m.to_owned(),
        _ => return Err(invalid()),
    };
    let report: CollectorReport = serde_json::from_value(request).map_err(|_| invalid())?;
    let now = state.now();
    if !(1..=3600).contains(&report.every)
        || report.since.is_some_and(|t| !(0..=now + 60).contains(&t))
        || report
            .error
            .as_ref()
            .is_some_and(|s| s.chars().count() > MAX_ERROR)
    {
        return Err(invalid());
    }
    state.pulse.report(&mode, now as f64, report);
    Ok(Json(json!({"ok":true})))
}
