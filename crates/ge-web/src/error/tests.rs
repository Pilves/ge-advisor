use crate::{AppState, Result, render_cache::Cache};
use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
    response::IntoResponse,
};
use ge_ledger::ge_bridge;
use ge_store::{config::Config, db};
use rusqlite::Connection;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use tower::ServiceExt;

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/support/market.rs"
));
const _: i64 = WHIP;

/// The log as written, for the tests that assert on it.
#[derive(Clone, Default)]
pub(crate) struct Log(Arc<Mutex<Vec<u8>>>);
impl std::io::Write for Log {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(data);
        Ok(data.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Log {
    /// Capture this thread's events until the guard drops.
    pub(crate) fn capture(&self) -> tracing::subscriber::DefaultGuard {
        let writer = self.clone();
        tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .json()
                .with_writer(move || writer.clone())
                .finish(),
        )
    }
    pub(crate) fn text(&self) -> String {
        String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
    }
}

/// A 500 nobody is told about can hide for a week: the log names the route and
/// the failure, never the request's own values, and /healthz counts it.
#[tokio::test]
async fn a_server_error_is_logged_with_its_route_and_counted() -> Result<()> {
    let (_dir, cfg, conn) = market()?;
    save_board(&conn, &cfg, 0, 0)?;
    conn.execute("DROP TABLE holding_dismissals", [])?;
    let app = AppState::private(cfg, Arc::new(|| NOW as f64), Default::default(), None)?.router();
    let log = Log::default();
    let _capture = log.capture();
    let get = async |uri: &str| {
        let request = Request::builder()
            .uri(uri)
            .header("accept", "text/html")
            .body(Body::empty())
            .unwrap();
        let (parts, body) = app.clone().oneshot(request).await.unwrap().into_parts();
        let body = to_bytes(body, 8 * 1024 * 1024).await.unwrap();
        (parts.status, String::from_utf8(body.to_vec()).unwrap())
    };
    let counted = |health: &str| {
        serde_json::from_str::<Value>(health).unwrap()["server_errors"]
            .as_u64()
            .unwrap_or(0)
    };
    let before = counted(&get("/healthz").await.1);
    let (status, _) = get("/positions?private=value").await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    let line = log.text();
    assert_eq!(line.matches("\"level\":\"ERROR\"").count(), 1, "{line}");
    assert!(line.contains("\"route\":\"/positions\""), "{line}");
    assert!(
        line.contains("shadowed account/market SQLite schema"),
        "{line}"
    );
    assert!(!line.contains("private"), "{line}");
    // Other tests share the process-wide count, so only its rise is certain.
    assert!(counted(&get("/healthz").await.1) > before);
    Ok(())
}

#[test]
fn a_template_failure_keeps_the_template_name() {
    let mut env = minijinja::Environment::new();
    env.add_template("row.html", "{{ -(missing.gp) }}").unwrap();
    let error = env
        .get_template("row.html")
        .unwrap()
        .render(())
        .unwrap_err();
    let response = crate::Error::from(error).into_response();
    let fault = response.extensions().get::<super::Fault>().unwrap();
    assert_eq!(fault.template.as_deref(), Some("row.html"));
}

/// A section computed in the background fails in another task: the response's
/// line must still carry what went wrong.
#[tokio::test]
async fn a_failed_computation_is_logged_with_its_cause() -> Result<()> {
    let (_dir, cfg, conn) = market()?;
    save_board(&conn, &cfg, 0, 0)?;
    let mut state = AppState::private(cfg, Arc::new(|| NOW as f64), Default::default(), None)?;
    let site = Arc::get_mut(&mut state.0).unwrap();
    site.cache = Cache::new(
        site.cfg.clone(),
        site.pulse.clone(),
        site.clock.clone(),
        false,
        |_, _, _, _, _, _| Err(crate::Error::Invalid("synthetic compute failure".into())),
    );
    state.prime();
    let log = Log::default();
    let _capture = log.capture();
    let request = Request::builder()
        .uri("/flip/section/buy?wait=1")
        .body(Body::empty())
        .unwrap();
    let response = state.router().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    state.stop().await;
    let text = log.text();
    let failed: Vec<_> = text
        .lines()
        .filter(|l| l.contains("\"level\":\"ERROR\""))
        .collect();
    assert_eq!(failed.len(), 1, "{text}");
    assert!(failed[0].contains("/flip/section/{name}"), "{text}");
    assert!(failed[0].contains("synthetic compute failure"), "{text}");
    Ok(())
}
