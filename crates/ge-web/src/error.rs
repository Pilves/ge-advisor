use axum::{
    Json,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::json;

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

impl IntoResponse for Error {
    fn into_response(self) -> Response {
        let (status, message) = match self {
            Self::Http { status, message } => (status, message),
            // A missing or replaced database must invalidate a dashboard even
            // for a browser request. Return the store error directly, without
            // attaching the marker used by the HTML error-page middleware.
            Self::StoreChanged(message) => {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({"detail":message})),
                )
                    .into_response();
            }
            Self::Store(ge_store::Error::Access { status, message }) => (
                StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
                message,
            ),
            Self::Ledger(ge_ledger::Error::Invalid(message)) => {
                (StatusCode::UNPROCESSABLE_ENTITY, message)
            }
            err => {
                // Account data and request bodies must never appear in a public error.
                tracing::error!(event="request_failed", kind = err.kind(), error=%err);
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Internal Server Error".into(),
                )
            }
        };
        let mut r = (status, Json(json!({"detail":message}))).into_response();
        r.extensions_mut().insert(Detail(message));
        r
    }
}
impl From<&'static str> for Error {
    fn from(message: &'static str) -> Self {
        Self::Invalid(message.into())
    }
}
