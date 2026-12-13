//! GE Bridge snapshots, exact event folds, observed offers and account-local reporting.
pub mod allowance_events;
pub mod bank_alerts;
pub mod bank_snapshot;
pub mod bid_test;
pub mod bridge_views;
pub mod calibration;
pub mod event_ledger;
pub mod fill_record;
pub mod fu_snapshot;
pub mod ge_bridge;
pub mod ge_events;
pub mod holding_watch;
pub mod lead;
mod links;
pub mod membership;
pub mod observed_buys;
pub mod offer_ledger;
mod panels;
pub mod profit;
mod recommendations;
pub mod shadow_scores;
pub mod shown_sells;
mod wire;
pub use wire::{Fields, spaced as json_ascii};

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
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Time(#[from] jiff::Error),
    #[error("ledger total outside the supported integer range")]
    Overflow,
    #[error("{0}")]
    Corrupt(&'static str),
}
