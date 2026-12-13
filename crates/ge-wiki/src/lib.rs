//! OSRS Wiki market-data boundary. Only bulk endpoints are available to the ingester.

mod client;
pub mod ingest;
mod parse;
pub mod schedule;

pub use client::{ChartClient, WikiClient, clients};
pub use ge_store::market::{BucketRow, ItemRow, LatestRow, Period};
pub use parse::{TimeSeries, parse_bucket, parse_latest, parse_mapping, parse_timeseries};

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Payload(String),
    #[error("{message}")]
    Http {
        message: String,
        status: u16,
        url: String,
        body_snippet: String,
    },
    #[error("GET {url} failed: {source}")]
    Transport {
        url: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("invalid JSON from {url}")]
    InvalidJson {
        status: u16,
        url: String,
        body_snippet: String,
        #[source]
        source: serde_json::Error,
    },
    #[error(transparent)]
    Store(#[from] ge_store::Error),
    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("market ingester stopped: {0}")]
    Worker(String),
}

impl Error {
    pub fn status(&self) -> Option<u16> {
        match self {
            Self::Http { status, .. } | Self::InvalidJson { status, .. } => Some(*status),
            _ => None,
        }
    }

    pub fn url(&self) -> Option<&str> {
        match self {
            Self::Http { url, .. }
            | Self::Transport { url, .. }
            | Self::InvalidJson { url, .. } => Some(url),
            _ => None,
        }
    }

    pub fn body_snippet(&self) -> Option<&str> {
        match self {
            Self::Http { body_snippet, .. } | Self::InvalidJson { body_snippet, .. } => {
                Some(body_snippet)
            }
            _ => None,
        }
    }
}
