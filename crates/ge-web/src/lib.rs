//! One account per router. SQLite and the synchronous renderer run off the async executor.
mod account_access;
#[cfg(feature = "benchmark")]
pub mod benchmark;
mod bridge_events;
mod checkins;
mod cockpit;
mod error;
mod format;
mod forms;
pub mod freshness;
mod health;
mod items;
mod last_trades;
mod market;
mod navigation;
mod profit;
pub mod public;
mod query;
mod render_cache;
mod selloff_outlook;
mod stream;
mod templates;
pub mod trade_log;
pub use error::{Error, Result};
pub use health::health;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, MatchedPath, Path, Request, State},
    http::{HeaderMap, Method, StatusCode, header},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::get,
};
use ge_store::{config::Config, db, pulse::Pulse};
use query::{Parameters, Query};
use serde::Deserialize;
use serde_json::{Value, json};
use std::ops::Deref;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tower_http::compression::{
    CompressionLayer,
    predicate::{DefaultPredicate, Predicate, SizeAbove},
};

pub type Clock = Arc<dyn Fn() -> f64 + Send + Sync>;
pub fn wall_time() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

#[derive(Clone)]
pub struct AppState(Arc<Site>);
impl Deref for AppState {
    type Target = Site;
    fn deref(&self) -> &Site {
        &self.0
    }
}

pub struct Site {
    pub cfg: Config,
    pub pulse: Pulse,
    pub charts: Option<ge_wiki::ChartClient>,
    pub public: bool,
    pub checkins: bool,
    pub secret: [u8; 32],
    origin: Option<String>,
    templates: templates::Templates,
    clock: Clock,
    cache: render_cache::Cache,
    recordings: cockpit::Recordings,
}

impl AppState {
    pub fn private(
        cfg: Config,
        clock: Clock,
        pulse: Pulse,
        charts: Option<ge_wiki::ChartClient>,
    ) -> Result<Self> {
        Self::new(cfg, clock, pulse, charts, None, true)
    }
    fn new(
        cfg: Config,
        clock: Clock,
        pulse: Pulse,
        charts: Option<ge_wiki::ChartClient>,
        origin: Option<String>,
        allow_checkins: bool,
    ) -> Result<Self> {
        let checkins = allow_checkins && cfg.checkin_dir.is_some();
        let templates = templates::Templates::new(&cfg, checkins)?;
        let cache = render_cache::Cache::new(
            cfg.clone(),
            pulse.clone(),
            clock.clone(),
            origin.is_some(),
            cockpit::compute,
        );
        Ok(Self(Arc::new(Site {
            cfg,
            pulse,
            charts,
            public: origin.is_some(),
            checkins,
            secret: rand::random(),
            origin,
            templates,
            cache,
            recordings: cockpit::Recordings::default(),
            clock,
        })))
    }
    pub fn now(&self) -> i64 {
        self.time() as i64
    }
    pub fn time(&self) -> f64 {
        (self.clock)()
    }
    pub fn base(&self, headers: &HeaderMap) -> String {
        self.origin.clone().unwrap_or_else(|| {
            let host = headers
                .get(header::HOST)
                .and_then(|v| v.to_str().ok())
                .filter(|s| s.parse::<axum::http::uri::Authority>().is_ok())
                .unwrap_or("localhost");
            format!("http://{host}")
        })
    }
    pub fn same_site(&self, headers: &HeaderMap) -> bool {
        let mut origins = headers.get_all(header::ORIGIN).iter();
        headers
            .get("sec-fetch-site")
            .is_none_or(|s| s != "cross-site")
            && origins
                .next()
                .is_none_or(|v| v == self.base(headers).as_str())
            && origins.next().is_none()
    }
    pub fn render(&self, headers: &HeaderMap, name: &str, context: Value) -> Result<Response> {
        Ok(Html(
            self.templates
                .render(&self.base(headers), self.public, name, context)?,
        )
        .into_response())
    }
    pub fn forget_previous(&self) {
        self.cache.forget_previous();
    }
    pub fn prime(&self) {
        self.cache.start();
    }
    pub async fn stop(&self) {
        tokio::join!(self.cache.stop(), self.recordings.stop());
    }
    pub fn router(&self) -> Router {
        let routes = Router::new()
            .merge(if self.checkins {
                checkins::routes()
            } else {
                Router::new()
            })
            .merge(market::routes())
            .merge(cockpit::routes())
            .merge(items::routes())
            .merge(profit::routes())
            .route("/quality", get(health::quality_page))
            .merge(bridge_events::routes())
            .merge(trade_log::routes())
            .route("/healthz", get(healthz))
            .route("/static/{*path}", get(asset))
            .route("/connect", get(connect))
            .route("/flip/stream", get(stream::private))
            .route("/flip/prices", get(prices))
            .method_not_allowed_fallback(|| async { Error::http(405, "Method Not Allowed") })
            .fallback(|| async { Error::http(404, "Not Found") })
            .layer(DefaultBodyLimit::max(4 * 1024 * 1024))
            .layer(middleware::from_fn(error::report_faults))
            .layer(middleware::from_fn_with_state(self.clone(), error_page))
            .layer(
                CompressionLayer::new()
                    .compress_when(DefaultPredicate::new().and(SizeAbove::new(2048))),
            )
            .layer(middleware::map_response(cockpit::record_after_compression))
            .with_state(self.clone());
        // Route the clean path before deciding whether a slash should redirect.
        // Unknown paths must retain the ordinary 404 response.
        Router::new()
            .fallback_service(routes)
            .layer(middleware::from_fn(trim_slash))
    }
}

pub async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(f).await?
}

#[derive(Clone)]
struct TrailingSlash;

async fn trim_slash(mut req: Request, next: Next) -> Response {
    let path = req.uri().path();
    let clean = path.trim_end_matches('/');
    if !clean.is_empty() && path != clean && !path.starts_with("/static/") {
        let mut target = clean.to_owned();
        if let Some(q) = req.uri().query() {
            target.push('?');
            target.push_str(q);
        }
        if let Ok(uri) = target.parse() {
            *req.uri_mut() = uri;
            req.extensions_mut().insert(TrailingSlash);
        }
    }
    next.run(req).await
}

async fn error_page(State(state): State<AppState>, req: Request, next: Next) -> Response {
    if req.extensions().get::<TrailingSlash>().is_some()
        && req.extensions().get::<MatchedPath>().is_some()
    {
        let url = format!("{}{}", state.base(req.headers()), req.uri());
        return axum::response::Redirect::temporary(&url).into_response();
    }
    let wants = req.method() == Method::GET
        && !req.headers().contains_key("hx-request")
        && req
            .headers()
            .get(header::ACCEPT)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|s| s.contains("text/html"));
    let headers = wants.then(|| req.headers().clone());
    let res = next.run(req).await;
    let Some(headers) = headers else { return res };
    let status = res.status();
    if !status.is_client_error() && !status.is_server_error() {
        return res;
    }
    let Some(detail) = res.extensions().get::<error::Detail>().cloned() else {
        return res;
    };
    let mut page = match blocking(move || {
        state.render(
            &headers,
            "error.html",
            json!({"status":status.as_u16(),"detail":detail.0}),
        )
    })
    .await
    {
        Ok(r) => r,
        Err(_) => return res,
    };
    *page.status_mut() = status;
    if let Some(reported) = res.extensions().get::<error::Reported>() {
        page.extensions_mut().insert(*reported);
    }
    if let Some(allow) = res.headers().get(header::ALLOW) {
        page.headers_mut().insert(header::ALLOW, allow.clone());
    }
    page
}
async fn asset(Path(path): Path<String>) -> Result<Response> {
    let (mime, bytes) = templates::asset(&path).ok_or_else(|| Error::http(404, "Not Found"))?;
    Ok(([(header::CONTENT_TYPE, mime)], bytes).into_response())
}
async fn connect(State(state): State<AppState>, headers: HeaderMap) -> Result<Response> {
    blocking(move || state.render(&headers, "connect.html", json!({"active_page":"connect"}))).await
}
async fn healthz(State(state): State<AppState>) -> Result<Response> {
    blocking(move || {
        let (ok, mut body) = health(
            &db::market_connection(&state.cfg, true)?,
            state.time(),
            &state.cfg,
        )?;
        body["server_errors"] = json!(error::server_errors());
        Ok((
            if ok {
                StatusCode::OK
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            },
            Json(body),
        )
            .into_response())
    })
    .await
}
#[derive(Deserialize)]
struct Ids {
    #[serde(default)]
    ids: String,
}
impl Parameters for Ids {}
async fn prices(State(state): State<AppState>, Query(q): Query<Ids>) -> Result<Response> {
    let ids = last_trades::parse_ids(&q.ids)?;
    blocking(move || {
        Ok((
            [(header::CACHE_CONTROL, "no-store")],
            Json(last_trades::read(&state.cfg, &ids)?),
        )
            .into_response())
    })
    .await
}

/// Populate the same hourly history used by the private dashboard, after an
/// hourly bulk ingest. No account data is written or shared with other users.
pub fn warm_hour_caches(cfg: &Config, now: i64) -> Result<()> {
    use ge_screen::{conversion_alerts, screener};
    use ge_store::{reference_data, settings};
    screener::warm_hour_dips(cfg, now)?;
    conversion_alerts::warm(cfg, now)?;
    let conn = db::account_connection(cfg)?;
    let tx = conn.unchecked_transaction()?;
    let params = settings::load_params("overnight");
    let (ctx, _) = trade_log::plan_context(
        &tx,
        now,
        cfg,
        reference_data::load_tax_exempt(),
        &params,
        "overnight",
        None,
        None,
        None,
    )?;
    let universe = screener::overnight_universe(&tx, now, cfg, ctx.bankroll)?;
    screener::hour_baselines(&tx, &universe, now, cfg, &params)?;
    tx.commit()?;
    Ok(())
}
