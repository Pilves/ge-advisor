use crate::Result;
use ge_store::{config::Config, quality};
use rusqlite::Connection;
use serde_json::{Value, json};

pub fn health(conn: &Connection, now: f64, cfg: &Config) -> Result<(bool, Value)> {
    let mut endpoints = json!({});
    let mut stmt =
        conn.prepare("SELECT endpoint,last_ok_at,last_error FROM poll_state ORDER BY endpoint")?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let key: String = row.get(0)?;
        let age = row
            .get::<_, Option<f64>>(1)?
            .map(|t| (now - t).round_ties_even() as i64);
        endpoints[key] = json!({"last_ok_age_s":age,"last_error":row.get::<_,Option<String>>(2)?});
    }
    let latest: Option<f64> =
        conn.query_row("SELECT max(fetched_at) FROM latest", [], |r| r.get(0))?;
    let data_age = latest.map(|t| now - t);
    let ok = [endpoints["latest"]["last_ok_age_s"].as_f64(), data_age]
        .into_iter()
        .all(|v| v.is_some_and(|age| (0.0..=3.0 * cfg.latest_poll_s as f64).contains(&age)));
    endpoints["latest"]["data_age_s"] = json!(data_age);
    let mut checks = json!({"latest":ok});
    for p in ["5m", "1h"] {
        let age = quality::newest_usable_bucket(conn, p, now.trunc(), cfg)?.map(|t| now - t as f64);
        let limit = quality::bucket_stale_after_s(p, cfg)?;
        checks[p] = json!(age.is_some_and(|n| n <= limit as f64));
        endpoints[p]["newest_bucket_age_s"] = json!(age.map(|v| v.round_ties_even() as i64));
    }
    let ok = checks.as_object().unwrap().values().all(|v| v == true);
    Ok((ok, json!({"ok":ok,"checks":checks,"endpoints":endpoints})))
}

pub(crate) async fn quality_page(
    axum::extract::State(state): axum::extract::State<crate::AppState>,
    headers: axum::http::HeaderMap,
) -> Result<axum::response::Response> {
    crate::blocking(move || {
        let now = state.now();
        let conn = ge_store::db::account_connection(&state.cfg)?;
        let report = quality::quality_report(&conn, now as f64, &state.cfg)?;
        let pipeline = crate::freshness::pipeline(&conn, now, &state.cfg, &state.pulse)?;
        state.render(
            &headers,
            "quality.html",
            json!({
                "r":report,
                "p":pipeline,
                "tz":state.cfg.display_tz,
            }),
        )
    })
    .await
}
