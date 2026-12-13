//! Market and account readers, ranking orchestration and published inference.
pub mod checkin_account;
pub mod checkin_market;
pub mod checkin_trial;
pub mod conversion_alerts;
pub mod ml_live;
pub mod screener;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(String),
    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),
    #[error(transparent)]
    Store(#[from] ge_store::Error),
    #[error(transparent)]
    Ledger(#[from] ge_ledger::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Time(#[from] jiff::Error),
    #[error("screen total outside the supported integer range")]
    Overflow,
    #[error("{0}")]
    Corrupt(&'static str),
}
