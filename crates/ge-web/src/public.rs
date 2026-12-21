//! Public service boundary. Only explicitly listed onboarding resources and
//! aggregate health are public. Every other path needs an account credential.
//! Account routers share a read-only market and never own an ingester.

mod lifecycle;

use crate::{
    Clock, Error, Result, account_access, blocking,
    error::{report_faults, server_errors},
    health, stream,
    templates::Templates,
};
use axum::{
    Json, Router,
    body::Body,
    extract::{Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Redirect, Response},
    routing::get,
};
use futures_util::StreamExt;
use ge_store::{
    accounts::{self, Registry},
    config::Config,
    db,
};
pub(crate) use lifecycle::{FoldAdmission, Recording};
use lifecycle::{Lease, Pool, Refusal};
use serde_json::json;
use std::{
    collections::BTreeMap,
    ops::Deref,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::{
    sync::{Semaphore, mpsc},
    task::JoinHandle,
    time::{sleep, timeout},
};
use tower::ServiceExt;

const DEFAULT_ORIGIN: &str = "https://flipping.example";
const MAX_UPLOAD: usize = 4 * 1024 * 1024;
const USAGE_TTL: Duration = Duration::from_secs(1);
const COLLECTOR_PATHS: [&str; 6] = [
    "/integration/ge-bridge",
    "/integration/ge-bridge-events",
    "/integration/ge-bridge-events/cursor",
    "/integration/collector",
    "/integration/flipping-utilities",
    "/integration/bank-memory",
];

#[derive(Clone, Copy)]
struct Limits {
    requests: usize,
    streams: usize,
    body_timeout: Duration,
    idle: Duration,
}

impl Limits {
    fn new(cfg: &Config) -> Result<Self> {
        let active = cfg.public_active_accounts;
        if active == 0 || active > Semaphore::MAX_PERMITS / 2 {
            return Err(Error::Invalid("Invalid public account capacity".into()));
        }
        Ok(Self {
            requests: 12,
            streams: 2 * active,
            body_timeout: Duration::from_secs(60),
            idle: Duration::from_secs(300),
        })
    }
}

pub struct Public {
    ctx: Context,
    expiry: JoinHandle<()>,
}

#[derive(Clone)]
pub(super) struct Context(Arc<Service>);

impl Deref for Context {
    type Target = Service;
    fn deref(&self) -> &Service {
        &self.0
    }
}

pub(super) struct Service {
    pub(super) cfg: Config,
    pub(super) registry: Registry,
    pub(super) templates: Templates,
    pub(super) origin: String,
    host: String,
    clock: Clock,
    limits: Limits,
    bodies: Arc<Semaphore>,
    requests: Arc<Semaphore>,
    streams: Arc<Semaphore>,
    ledger_workers: Arc<Semaphore>,
    pool: Mutex<Pool>,
    usage: Mutex<Option<(Instant, u64)>>,
    section_log: LogLimit,
}

/// Validate a public origin for incoming requests and one-time owner links.
pub fn validated_origin(origin: &str) -> Result<(String, String)> {
    let invalid = || Error::Invalid("GE_PUBLIC_ORIGIN must be an HTTPS origin".into());
    let origin = origin.trim_end_matches('/');
    let host = origin.strip_prefix("https://").ok_or_else(invalid)?;
    let url = url::Url::parse(origin).map_err(|_| invalid())?;
    if url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || url.path() != "/"
        || host.contains(['@', '/', '\\'])
        || host.parse::<axum::http::uri::Authority>().is_err()
    {
        return Err(invalid());
    }
    Ok((origin.to_owned(), host.to_owned()))
}

pub async fn start(cfg: Config, clock: Clock) -> Result<Public> {
    let origin = match std::env::var("GE_PUBLIC_ORIGIN") {
        Ok(value) => value,
        Err(std::env::VarError::NotPresent) => DEFAULT_ORIGIN.into(),
        Err(_) => return Err(Error::Invalid("Invalid GE_PUBLIC_ORIGIN".into())),
    };
    let limits = Limits::new(&cfg)?;
    start_with(cfg, clock, &origin, limits).await
}

async fn start_with(cfg: Config, clock: Clock, origin: &str, limits: Limits) -> Result<Public> {
    let (origin, host) = validated_origin(origin)?;
    let ctx = blocking(move || {
        let registry = Registry::for_public(&cfg, clock() as i64)?;
        let templates = Templates::new(&cfg, false)?;
        Ok(Context(Arc::new(Service {
            cfg,
            registry,
            templates,
            origin,
            host,
            clock,
            limits,
            bodies: Arc::new(Semaphore::new(limits.requests)),
            requests: Arc::new(Semaphore::new(limits.requests)),
            streams: Arc::new(Semaphore::new(limits.streams)),
            ledger_workers: Arc::new(Semaphore::new(2)),
            pool: Mutex::default(),
            usage: Mutex::default(),
            section_log: LogLimit::default(),
        })))
    })
    .await?;
    let weak = Arc::downgrade(&ctx.0);
    let expiry = tokio::spawn(async move {
        loop {
            sleep(limits.idle.min(Duration::from_secs(30))).await;
            let Some(service) = weak.upgrade() else {
                break;
            };
            service
                .pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .expire(limits.idle);
        }
    });
    Ok(Public { ctx, expiry })
}

impl Public {
    pub fn router(&self) -> Router {
        account_access::routes()
            .route("/healthz", get(public_health))
            .fallback(dispatch)
            .layer(middleware::from_fn_with_state(self.ctx.clone(), boundary))
            .layer(middleware::from_fn(report_faults))
            .with_state(self.ctx.clone())
    }

    pub async fn shutdown(self) {
        self.expiry.abort();
        let _ = self.expiry.await;
        let tasks = self
            .ctx
            .pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .close();
        for task in tasks {
            if task.await.is_err() {
                tracing::warn!(event = "account_stop_failed");
            }
        }
    }
}

impl Context {
    pub(super) fn now(&self) -> i64 {
        (self.clock)() as i64
    }
    pub(super) fn same_origin(&self, headers: &HeaderMap) -> bool {
        single(headers, "host") == Some(self.host.as_str())
            && single(headers, "origin") == Some(self.origin.as_str())
            && !cross_site(headers)
    }

    fn upload_refusal(&self, cfg: &Config) -> Result<Option<&'static str>> {
        let path = db::account_path(cfg);
        if accounts::store_bytes(path.parent().ok_or("Missing account directory")?)?
            >= self.cfg.visitor_store_bytes as u64
        {
            return Ok(Some(accounts::STORE_FULL));
        }
        // Cache at most a second of aggregate use for uploads. Enrollment
        // independently measures fresh usage under the registry writer lock.
        let used = {
            let mut usage = self.usage.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((at, total)) = *usage
                && at.elapsed() <= USAGE_TTL
            {
                total
            } else {
                let total = accounts::visitor_bytes(&self.cfg)?;
                *usage = Some((Instant::now(), total));
                total
            }
        };
        Ok(accounts::short_of_space(&self.cfg, used)?.then_some(accounts::SERVER_FULL))
    }
}

fn detail(code: u16, message: &str) -> Response {
    (
        StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        Json(json!({"detail":message})),
    )
        .into_response()
}

fn busy() -> Response {
    let mut response = detail(429, "Busy; retry shortly");
    response
        .headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static("2"));
    response
}

fn unavailable() -> Response {
    detail(503, "Account store unavailable")
}

fn single<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    let mut values = headers.get_all(name).iter();
    let value = values.next()?.to_str().ok()?;
    values.next().is_none().then_some(value)
}

fn cross_site(headers: &HeaderMap) -> bool {
    headers
        .get_all("sec-fetch-site")
        .iter()
        .any(|v| v == "cross-site")
}

fn private(mut response: Response) -> Response {
    let headers = response.headers_mut();
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, no-store"),
    );
    headers
        .entry(header::REFERRER_POLICY)
        .or_insert(HeaderValue::from_static("same-origin"));
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    response
}

async fn read_upload(body: Body, limit: usize) -> std::result::Result<Body, u16> {
    let mut data = Vec::new();
    let mut frames = body.into_data_stream();
    while let Some(part) = frames.next().await {
        let part = part.map_err(|_| 400u16)?;
        if part.len() > limit - data.len() {
            return Err(413);
        }
        data.extend_from_slice(&part);
    }
    Ok(Body::from(data))
}

async fn boundary(State(ctx): State<Context>, req: Request, next: Next) -> Response {
    let method = req.method();
    let write = !matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS);
    let permit = if write {
        let Ok(permit) = Arc::clone(&ctx.bodies).try_acquire_owned() else {
            return private(busy());
        };
        Some(permit)
    } else {
        None
    };
    let path = req.uri().path();
    let headers = req.headers();
    if path != "/healthz" && single(headers, "host") != Some(ctx.host.as_str()) {
        return private(detail(400, "Unknown host"));
    }
    let Some(permit) = permit else {
        return private(next.run(req).await);
    };
    let bearer = COLLECTOR_PATHS.contains(&path)
        && single(headers, "authorization").is_some_and(|s| s.starts_with("Bearer "));
    let direct = single(headers, "origin") == Some(ctx.origin.as_str());
    if !(direct || bearer && !headers.contains_key(header::ORIGIN)) || cross_site(headers) {
        return private(detail(403, "Same-origin request required"));
    }
    let limit = if path.starts_with("/access/") {
        account_access::MAX_BODY
    } else {
        MAX_UPLOAD
    };
    let (parts, body) = req.into_parts();
    let body = match timeout(ctx.limits.body_timeout, read_upload(body, limit)).await {
        Ok(Ok(body)) => body,
        Ok(Err(413)) => return private(detail(413, "Upload too large")),
        Ok(Err(_)) => return private(detail(400, "Incomplete upload")),
        Err(_) => return private(detail(408, "Upload timed out; retry")),
    };
    // Body receipt is cancellable. Once accepted, keep the upload slot until
    // all downstream work returns, even if the browser goes away.
    let response = tokio::spawn(async move {
        let _permit = permit;
        next.run(Request::from_parts(parts, body)).await
    })
    .await
    .unwrap_or_else(|e| Error::from(e).into_response());
    private(response)
}

async fn public_health(State(ctx): State<Context>) -> Result<Response> {
    blocking(move || {
        let conn = db::market_connection(&ctx.cfg, true)?;
        let (ok, mut summary) = health(&conn, (ctx.clock)(), &ctx.cfg)?;
        if let Some(endpoints) = summary["endpoints"].as_object_mut() {
            for value in endpoints.values_mut() {
                if let Some(endpoint) = value.as_object_mut() {
                    endpoint.shift_remove("last_error");
                }
            }
        }
        summary["server_errors"] = json!(server_errors());
        Ok((
            if ok {
                StatusCode::OK
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            },
            Json(summary),
        )
            .into_response())
    })
    .await
}

/// One event per key per minute. The next event reports how many were suppressed.
#[derive(Default)]
pub struct LogLimit(Mutex<BTreeMap<(String, String), (i64, u64)>>);
impl LogLimit {
    pub fn admit(&self, source: &str, event: &str, now: i64) -> Option<u64> {
        let mut seen = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() > 4096 {
            seen.retain(|_, (when, _)| now - *when < 60);
        }
        let key = (source.to_owned(), event.to_owned());
        if let Some((when, held)) = seen.get_mut(&key)
            && now - *when < 60
        {
            *held = held.saturating_add(1);
            return None;
        }
        Some(seen.insert(key, (now, 0)).map_or(0, |(_, n)| n))
    }
}

struct Access {
    store: String,
    device: String,
    renewed: bool,
    folder_ok: bool,
}

fn authenticate(ctx: &Context, path: &str, headers: &HeaderMap) -> Result<Option<Access>> {
    let Some(device) = account_access::device(headers) else {
        return Ok(None);
    };
    let bearer = headers.contains_key(header::AUTHORIZATION);
    let now = ctx.now();
    let (store, renewed) = if bearer {
        if !device.is_empty() || !COLLECTOR_PATHS.contains(&path) {
            return Ok(None);
        }
        let Some(token) = single(headers, "authorization").and_then(|v| v.strip_prefix("Bearer "))
        else {
            return Ok(None);
        };
        (ctx.registry.collector(token, now)?, false)
    } else {
        ctx.registry.use_device(device, now)?
    };
    let Some(store) = store else {
        return Ok(None);
    };
    let folder_ok =
        if path.starts_with("/integration/") && (!bearer || headers.contains_key("x-ge-folder")) {
            match single(headers, "x-ge-folder") {
                Some(folder) => ctx.registry.matches(&store, folder)?,
                None => false,
            }
        } else {
            true
        };
    Ok(Some(Access {
        store,
        device: device.to_owned(),
        renewed,
        folder_ok,
    }))
}

fn unauthorized(req: &Request) -> Response {
    let headers = req.headers();
    let page = req.method() == Method::GET
        && !headers.contains_key("hx-request")
        && !headers.contains_key(header::AUTHORIZATION)
        && (matches!(req.uri().path(), "/" | "/flip" | "/connect")
            || headers
                .get(header::ACCEPT)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.contains("text/html")));
    if page {
        Redirect::to("/access").into_response()
    } else {
        detail(401, "Connect a device")
    }
}

async fn dispatch(State(ctx): State<Context>, req: Request) -> Result<Response> {
    let service = ctx.clone();
    let headers = req.headers().clone();
    let path = req.uri().path().to_owned();
    let Some(access) = blocking(move || authenticate(&service, &path, &headers)).await? else {
        return Ok(unauthorized(&req));
    };
    let section = req
        .uri()
        .path()
        .strip_prefix("/flip/section/")
        .filter(|name| {
            req.method() == Method::GET
                && matches!(
                    *name,
                    "strip"
                        | "sell"
                        | "daylow"
                        | "buy"
                        | "overnight"
                        | "bank"
                        | "night"
                        | "morning"
                )
        })
        .map(str::to_owned);
    let mut response = if access.folder_ok {
        let service = ctx.clone();
        let store = access.store.clone();
        let device = access.device.clone();
        // Keep a request lease through activation and any blocking handlers.
        tokio::spawn(async move { serve(service, req, store, device).await }).await??
    } else {
        detail(403, "Folder does not match this account")
    };
    let status = response.status();
    if (status.is_client_error() || status.is_server_error())
        && let Some(section) = section
        && let Some(held) = ctx.section_log.admit(&access.store, &section, ctx.now())
    {
        if held == 0 {
            tracing::info!(
                event = "cockpit_refresh_failed",
                section,
                status = status.as_u16()
            );
        } else {
            tracing::info!(
                event = "cockpit_refresh_failed",
                section,
                status = status.as_u16(),
                suppressed = held
            );
        }
    }
    if access.renewed {
        account_access::set_device_cookie(&mut response, &access.device)?;
    }
    Ok(response)
}

async fn serve(ctx: Context, mut req: Request, store: String, device: String) -> Result<Response> {
    let path = req.uri().path();
    let is_stream = path == "/flip/stream";
    let lease = match ctx.lease(&store, is_stream) {
        Ok(lease) => lease,
        Err(Refusal::Busy) => return Ok(busy()),
        Err(Refusal::Unavailable) => return Ok(unavailable()),
        Err(Refusal::Deleting) => return Ok(detail(409, "Account deletion is in progress")),
    };
    let Some(account) = lease.account(&ctx).await else {
        return Ok(unavailable());
    };
    let upload =
        store != "default" && req.method() == Method::POST && COLLECTOR_PATHS.contains(&path);
    let service = ctx.clone();
    let cfg = lease.entry.cfg.clone();
    if let Some(refusal) = blocking(move || {
        if !db::account_path(&cfg).is_file() {
            return Ok(Some(unavailable()));
        }
        if upload && let Some(message) = service.upload_refusal(&cfg)? {
            return Ok(Some(detail(507, message)));
        }
        Ok(None)
    })
    .await?
    {
        return Ok(refusal);
    }
    if is_stream {
        let state = account.state.clone();
        return stream_response(ctx, state, store, device, lease).await;
    }
    if req.method() == Method::POST && path == "/integration/ge-bridge-events" {
        req.extensions_mut()
            .insert(lease.entry.fold_admission(&ctx));
    }
    let mut response = account
        .router
        .clone()
        .oneshot(req)
        .await
        .unwrap_or_else(|never| match never {});
    if let Some(pending) = response.extensions_mut().remove::<Recording>() {
        pending.retain(&ctx, lease);
    }
    Ok(response)
}

/// A one-frame relay ensures retirement drains a stream even when the
/// browser is no longer reading. The account lease outlives its watcher.
async fn stream_response(
    ctx: Context,
    state: crate::AppState,
    store: String,
    device: String,
    lease: Lease,
) -> Result<Response> {
    let authorized = Arc::new(move || {
        ctx.registry
            .device(&device, ctx.now())
            .is_ok_and(|s| s.as_deref() == Some(&store))
    });
    let (send, mut receive) = mpsc::channel(1);
    let mut retired = lease.entry.retired.subscribe();
    let live = {
        let retired = retired.clone();
        let tx = send.clone();
        Arc::new(move || !*retired.borrow() && !tx.is_closed())
    };
    let response = stream::account_messages(state, authorized, live).await?;
    let (parts, body) = response.into_parts();
    tokio::spawn(async move {
        let _lease = lease;
        let mut data = body.into_data_stream();
        while let Some(frame) = data.next().await {
            if *retired.borrow() {
                break;
            }
            tokio::select! {
                biased;
                _=retired.changed()=>break,
                sent=send.send(frame)=>if sent.is_err(){break;},
            }
        }
    });
    let body = Body::from_stream(async_stream::stream! {
        while let Some(chunk)=receive.recv().await{yield chunk;}
    });
    Ok(Response::from_parts(parts, body))
}

#[cfg(test)]
mod tests;
