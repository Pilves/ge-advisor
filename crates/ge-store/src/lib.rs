//! SQLite persistence shared by the private ingester and public, read-only market clients.
pub mod config;
pub mod db;
pub mod reference_data;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Time(#[from] jiff::Error),
    #[error("{0}")]
    Invalid(String),
    #[error("{message}")]
    Access { status: u16, message: String },
}

impl Error {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }
}
pub mod accounts;
pub mod ignore_list;
pub mod item_icons;
pub mod market;
pub mod prices;
pub mod pulse;
pub mod quality;
pub mod settings;
pub mod storage_backup;
pub mod storage_split;
