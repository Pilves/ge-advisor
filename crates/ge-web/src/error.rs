use axum::{
    Json,
    extract::{MatchedPath, Request},
    http::StatusCode,
    middleware::Next,
    response::{IntoResponse, Response},
};
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};

pub type Result<T> = std::result::Result<T, Error>;
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{message}")]
    Http { status: StatusCode, message: String },
    #[error("{0}")]
    StoreChanged(&'static str),
    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),
    #[error(transparent)]
    Store(#[from] ge_store::Error),
    #[error(transparent)]
    Ledger(#[from] ge_ledger::Error),
    #[error(transparent)]
    Screen(#[from] ge_screen::Error),
    #[error(transparent)]
    Wiki(#[from] ge_wiki::Error),
    #[error(transparent)]
    Template(#[from] minijinja::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Time(#[from] jiff::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Worker(#[from] tokio::task::JoinError),
    #[error("{0}")]
    Invalid(String),
    /// A background computation's failure, handed to each request that waited for it.
    #[error("background computation failed")]
    Computed(Fault),
    #[error("total outside the supported integer range")]
    Overflow,
}
impl Error {
    // A public log limiter groups failures by kind, never by request data.
    fn kind(&self) -> &'static str {
        match self {
            Self::Http { .. } => "http",
            Self::Sqlite(_) => "sqlite",
            Self::StoreChanged(_) => "store_changed",
            Self::Store(_) => "store",
            Self::Ledger(_) => "ledger",
            Self::Screen(_) => "screen",
            Self::Wiki(_) => "wiki",
            Self::Template(_) => "template",
            Self::Json(_) => "json",
            Self::Time(_) => "time",
            Self::Io(_) => "io",
            Self::Worker(_) => "worker",
            Self::Invalid(_) => "invalid",
            Self::Computed(fault) => fault.kind,
            Self::Overflow => "overflow",
        }
    }
    pub fn http(status: u16, message: impl Into<String>) -> Self {
        Self::Http {
            status: StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            message: message.into(),
        }
    }
}
#[derive(Clone)]
pub(crate) struct Detail(pub String);

/// What went wrong behind a 5xx, carried to `report_faults`, which knows the route.
#[derive(Clone, Debug)]
pub struct Fault {
    kind: &'static str,
    error: String,
    template: Option<String>,
}
impl Fault {
    pub(crate) fn of(error: &Error) -> Self {
        Self {
            kind: error.kind(),
            error: error.to_string(),
            template: match error {
                Error::Template(e) => e.name().map(str::to_owned),
                _ => None,
            },
        }
    }
}

/// 5xx responses since this process started, shown on `/healthz`.
static SERVER_ERRORS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn server_errors() -> u64 {
    SERVER_ERRORS.load(Ordering::Relaxed)
}

/// Marks a response already counted: the public router wraps the account routers.
#[derive(Clone, Copy)]
pub(crate) struct Reported;

/// Log and count every 5xx. Only the route pattern is logged, never the request's
/// path, query, headers or body. A 503 from `/healthz` reports the price feed.
pub(crate) async fn report_faults(req: Request, next: Next) -> Response {
    let route = req
        .extensions()
        .get::<MatchedPath>()
        .map_or_else(|| "unmatched".to_owned(), |m| m.as_str().to_owned());
    let mut response = next.run(req).await;
    let status = response.status();
    if !status.is_server_error()
        || (route == "/healthz" && status == StatusCode::SERVICE_UNAVAILABLE)
        || response.extensions().get::<Reported>().is_some()
    {
        return response;
    }
    SERVER_ERRORS.fetch_add(1, Ordering::Relaxed);
    let fault = response.extensions().get::<Fault>();
    let detail = response.extensions().get::<Detail>();
    tracing::error!(
        event = "request_failed",
        route,
        status = status.as_u16(),
        kind = fault.map_or("http", |f| f.kind),
        template = fault.and_then(|f| f.template.as_deref()),
        error = fault
            .map(|f| f.error.as_str())
            .or_else(|| detail.map(|d| d.0.as_str())),
    );
    response.extensions_mut().insert(Reported);
    response
}

impl IntoResponse for Error {
    fn into_response(self) -> Response {
        let mut fault = None;
        let (status, message) = match self {
            Self::Http { status, message } => (status, message),
            // A missing or replaced database must invalidate a dashboard even
            // for a browser request. Return the store error directly, without
            // attaching the marker used by the HTML error-page middleware.
            Self::StoreChanged(message) => {
                let mut r = (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({"detail":message})),
                )
                    .into_response();
                r.extensions_mut().insert(Fault::of(&self));
                return r;
            }
            Self::Store(ge_store::Error::Access { status, message }) => (
                StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
                message,
            ),
            Self::Ledger(ge_ledger::Error::Invalid(message)) => {
                (StatusCode::UNPROCESSABLE_ENTITY, message)
            }
            Self::Computed(cause) => {
                fault = Some(cause);
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Internal Server Error".into(),
                )
            }
            err => {
                // Account data and request bodies must never appear in a public error.
                fault = Some(Fault::of(&err));
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Internal Server Error".into(),
                )
            }
        };
        let mut r = (status, Json(json!({"detail":message}))).into_response();
        r.extensions_mut().insert(Detail(message));
        if let Some(fault) = fault {
            r.extensions_mut().insert(fault);
        }
        r
    }
}
impl From<&'static str> for Error {
    fn from(message: &'static str) -> Self {
        Self::Invalid(message.into())
    }
}

#[cfg(test)]
pub(crate) mod tests;
