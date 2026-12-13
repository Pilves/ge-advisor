//! Exercise the full public boundary with real, isolated SQLite stores and
//! synthetic credentials. No network, player data, or default production path.
use super::*;
use axum::body::{Bytes, to_bytes};
use ge_store::accounts::{DEVICE_COOKIE, DEVICE_SECONDS};
use serde_json::Value;
use std::sync::atomic::{AtomicI64, Ordering};
use tempfile::TempDir;

mod access;
mod recording;
mod runtime;
mod sessions;

const HOST: &str = "game.test";
const ORIGIN: &str = "https://game.test";
const NOW: i64 = 2_000_000_000;
const EVENTS: &str = "/integration/ge-bridge-events";
const CURSOR: &str = "/integration/ge-bridge-events/cursor";
const BOARD: &str = "/integration/ge-bridge";

struct TestSite {
    _temp: TempDir,
    app: Public,
    router: Router,
    time: Arc<AtomicI64>,
}

struct Visitor {
    token: String,
    cookie: String,
    digest: String,
    store: String,
    cfg: Config,
}

struct Reply {
    code: u16,
    headers: HeaderMap,
    body: Bytes,
}

impl Reply {
    fn text(&self) -> &str {
        std::str::from_utf8(&self.body).unwrap()
    }
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap()
    }
    fn token(&self) -> &str {
        self.headers[header::SET_COOKIE]
            .to_str()
            .unwrap()
            .split(';')
            .next()
            .unwrap()
            .split_once('=')
            .unwrap()
            .1
    }
}

fn request(path: &str, headers: &[(&str, &str)], body: Option<Body>) -> Request {
    let mut builder = Request::builder().uri(path);
    if !headers.iter().any(|(k, _)| *k == "host") {
        builder = builder.header("host", HOST);
    }
    if body.is_some() {
        builder = builder.method("POST");
    }
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    builder.body(body.unwrap_or_default()).unwrap()
}

async fn reply(router: &Router, req: Request) -> Reply {
    let response = router.clone().oneshot(req).await.unwrap();
    let (parts, body) = response.into_parts();
    let body = to_bytes(body, 8 * 1024 * 1024).await.unwrap();
    assert_ne!(parts.status, StatusCode::INTERNAL_SERVER_ERROR, "{body:?}");
    Reply {
        code: parts.status.as_u16(),
        headers: parts.headers,
        body,
    }
}

impl TestSite {
    async fn new() -> Self {
        Self::options(|_, _| {}).await
    }
    async fn options(configure: impl FnOnce(&mut Config, &mut Limits)) -> Self {
        let temp = tempfile::tempdir().unwrap();
        let mut cfg = Config {
            db_path: temp.path().join("market.db"),
            min_free_disk_bytes: 0,
            public_active_accounts: 1,
            ..Config::default()
        };
        let mut limits = Limits::new(&cfg).unwrap();
        configure(&mut cfg, &mut limits);
        db::initialize_storage(&cfg).unwrap();
        let time = Arc::new(AtomicI64::new(NOW));
        let current = Arc::clone(&time);
        let app = start_with(
            cfg,
            Arc::new(move || current.load(Ordering::Relaxed) as f64),
            ORIGIN,
            limits,
        )
        .await
        .unwrap();
        let router = app.router();
        Self {
            _temp: temp,
            app,
            router,
            time,
        }
    }
    fn ctx(&self) -> &Context {
        &self.app.ctx
    }
    fn player(&self, key: &str, owner: bool) -> Visitor {
        let ctx = self.ctx();
        let digest = key.repeat(64);
        let claim = if owner {
            ctx.registry.owner_claim(ctx.now()).unwrap()
        } else {
            String::new()
        };
        let token = ctx
            .registry
            .connect(&ctx.cfg, &digest, "", &claim, None, ctx.now())
            .unwrap()
            .session
            .unwrap();
        let store = ctx.registry.device(&token, ctx.now()).unwrap().unwrap();
        let cfg = accounts::account_config(&ctx.cfg, &store).unwrap();
        Visitor {
            cookie: format!("{DEVICE_COOKIE}={token}"),
            token,
            digest,
            store,
            cfg,
        }
    }
    async fn get(&self, path: &str, headers: &[(&str, &str)]) -> Reply {
        reply(&self.router, request(path, headers, None)).await
    }
    async fn post(&self, path: &str, headers: &[(&str, &str)], data: Value) -> Reply {
        let mut req = request(path, headers, Some(Body::from(data.to_string())));
        req.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        reply(&self.router, req).await
    }
    async fn access(&self, action: &str, token: &str, data: Value) -> Reply {
        let cookie = format!("{DEVICE_COOKIE}={token}");
        self.post(
            &format!("/access/{action}"),
            &[("origin", ORIGIN), ("cookie", &cookie)],
            data,
        )
        .await
    }
    async fn shutdown(self) {
        timeout(Duration::from_secs(8), self.app.shutdown())
            .await
            .unwrap();
    }
}

impl Visitor {
    fn headers(&self) -> [(&str, &str); 4] {
        [
            ("cookie", &self.cookie),
            ("origin", ORIGIN),
            ("x-ge-folder", &self.digest),
            ("hx-request", "true"),
        ]
    }
}

fn snapshot(cash: i64) -> Value {
    let slots:Vec<_>=(0..8).map(|i|json!({"slot":i,"state":"EMPTY","item_id":0,"price":0,"qty":0,"filled":0,"spent":0,"seen":true})).collect();
    json!({"saved_at":NOW,"logged_in":true,"bank_seen":0,"bank_loaded":false,"inventory_loaded":true,
        "ge_loaded":true,"bank_cash":0,"inventory_cash":cash,"slots":slots,"inventory":[]})
}
