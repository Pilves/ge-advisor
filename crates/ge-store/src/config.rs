//! Server settings shared by the CLI and the worker threads.
use crate::{Error, Result};
use std::path::PathBuf;

/// First complete hour under the current market data source.
pub const MODEL_EPOCH: i64 = 1_790_755_200;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub user_agent: String,
    pub api_base: String,
    pub db_path: PathBuf,
    pub host: String,
    pub port: u16,
    pub display_tz: String,
    pub model_epoch: i64,
    pub retention_5m_days: i64,
    pub backfill_5m_days: i64,
    pub min_request_interval_s: f64,
    pub latest_poll_s: i64,
    pub log_level: String,
    pub first_delay_5m_s: i64,
    pub first_delay_1h_s: i64,
    pub empty_retry_s: i64,
    pub repoll_offsets_s: Vec<i64>,
    pub settle_s: i64,
    pub mapping_refresh_s: i64,
    pub backfill_rescan_s: i64,
    pub backfill_1h_start: Option<i64>,
    pub suspect_share: f64,
    pub accounts_dir: Option<PathBuf>,
    pub visitor_budget_bytes: i64,
    pub visitor_store_bytes: i64,
    pub min_free_disk_bytes: i64,
    pub client_address_header: Option<String>,
    pub public_active_accounts: usize,
    pub ml_live_dir: Option<PathBuf>,
    pub checkin_dir: Option<PathBuf>,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            user_agent: "ge-advisor - no contact set (GE_USER_AGENT)".into(),
            api_base: "https://prices.runescape.wiki/api/v2/osrs".into(),
            db_path: "data/ge-advisor.db".into(),
            host: "127.0.0.1".into(),
            port: 8710,
            display_tz: "Europe/Tallinn".into(),
            model_epoch: MODEL_EPOCH,
            retention_5m_days: 30,
            backfill_5m_days: 7,
            min_request_interval_s: 2.0,
            latest_poll_s: 60,
            log_level: "INFO".into(),
            first_delay_5m_s: 15,
            first_delay_1h_s: 30,
            empty_retry_s: 15,
            repoll_offsets_s: vec![4200],
            settle_s: 1800,
            mapping_refresh_s: 86400,
            backfill_rescan_s: 3600,
            backfill_1h_start: None,
            suspect_share: 0.5,
            accounts_dir: None,
            visitor_budget_bytes: 2147483648,
            visitor_store_bytes: 67108864,
            min_free_disk_bytes: 10737418240,
            client_address_header: None,
            public_active_accounts: 64,
            ml_live_dir: None,
            checkin_dir: None,
        }
    }
}

impl Config {
    pub fn from_env() -> Result<Self> {
        // An unrelated non-UTF-8 environment entry must not panic startup.
        let mut settings = Vec::new();
        for (key, value) in std::env::vars_os() {
            if let Some(name) = key.to_str().filter(|k| k.starts_with("GE_")) {
                let value = value
                    .into_string()
                    .map_err(|_| Error::invalid(format!("Invalid value for {name}")))?;
                settings.push((name.to_owned(), value));
            }
        }
        Self::load(settings)
    }

    pub fn load<K: AsRef<str>, V: AsRef<str>>(
        vars: impl IntoIterator<Item = (K, V)>,
    ) -> Result<Self> {
        let mut cfg = Self::default();
        for (name, value) in vars {
            let k = name.as_ref();
            let v = value.as_ref();

            match k {
                "GE_USER_AGENT" => cfg.user_agent = v.into(),
                "GE_API_BASE" => cfg.api_base = v.into(),
                "GE_DB_PATH" => cfg.db_path = v.into(),
                "GE_HOST" => cfg.host = v.into(),
                "GE_PORT" => {
                    cfg.port = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_DISPLAY_TZ" => cfg.display_tz = v.into(),
                "GE_MODEL_EPOCH" => {
                    cfg.model_epoch = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_RETENTION_5M_DAYS" => {
                    cfg.retention_5m_days = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_BACKFILL_5M_DAYS" => {
                    cfg.backfill_5m_days = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_MIN_REQUEST_INTERVAL_S" => {
                    cfg.min_request_interval_s = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_LATEST_POLL_S" => {
                    cfg.latest_poll_s = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_LOG_LEVEL" => cfg.log_level = v.into(),
                "GE_FIRST_DELAY_5M_S" => {
                    cfg.first_delay_5m_s = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_FIRST_DELAY_1H_S" => {
                    cfg.first_delay_1h_s = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_EMPTY_RETRY_S" => {
                    cfg.empty_retry_s = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_REPOLL_OFFSETS_S" => {
                    cfg.repoll_offsets_s = v
                        .split(',')
                        .map(str::trim)
                        .filter(|x| !x.is_empty())
                        .map(|x| {
                            x.parse()
                                .map_err(|_| Error::invalid("Invalid repoll offset"))
                        })
                        .collect::<Result<_>>()?
                }
                "GE_SETTLE_S" => {
                    cfg.settle_s = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_MAPPING_REFRESH_S" => {
                    cfg.mapping_refresh_s = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_BACKFILL_RESCAN_S" => {
                    cfg.backfill_rescan_s = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_BACKFILL_1H_START" => {
                    cfg.backfill_1h_start = Some(
                        v.trim()
                            .parse()
                            .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?,
                    )
                }
                "GE_SUSPECT_SHARE" => {
                    cfg.suspect_share = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_ACCOUNTS_DIR" => cfg.accounts_dir = Some(v.into()),
                "GE_VISITOR_BUDGET_BYTES" => {
                    cfg.visitor_budget_bytes = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_VISITOR_STORE_BYTES" => {
                    cfg.visitor_store_bytes = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_MIN_FREE_DISK_BYTES" => {
                    cfg.min_free_disk_bytes = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_CLIENT_ADDRESS_HEADER" => cfg.client_address_header = Some(v.into()),
                "GE_PUBLIC_ACTIVE_ACCOUNTS" => {
                    cfg.public_active_accounts = v
                        .trim()
                        .parse()
                        .map_err(|_| Error::invalid(format!("Invalid value for {k}")))?
                }
                "GE_ML_LIVE_DIR" => cfg.ml_live_dir = Some(v.into()),
                "GE_CHECKIN_DIR" => cfg.checkin_dir = Some(v.into()),
                _ => (),
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }
    pub fn validate(&self) -> Result<()> {
        // A URI would resolve differently in SQLite and the filesystem
        // operations that create the split journal, writer lock and backup.
        if self.db_path.file_name().is_none()
            || self
                .db_path
                .as_os_str()
                .as_encoded_bytes()
                .starts_with(b"file:")
            || self.db_path.as_os_str() == ":memory:"
        {
            return Err(Error::invalid("db_path must name a local market file"));
        }
        // SQLite can silently delete a WAL, SHM or rollback journal on close.
        // None of these paths can safely hold the market database.
        let name = self.db_path.file_name().unwrap().as_encoded_bytes();
        let conflicts = |database: &[u8]| {
            matches!(
                name.strip_prefix(database),
                Some(b"" | b"-wal" | b"-shm" | b"-journal")
            )
        };
        if conflicts(b"account-registry.db") {
            return Err(Error::invalid(
                "db_path conflicts with the account registry",
            ));
        }
        if conflicts(b"default.db")
            && let Some(dir) = &self.accounts_dir
        {
            let market = std::path::absolute(&self.db_path)?;
            let parent = market.parent().unwrap();
            let account = std::path::absolute(dir)?;
            if parent == account
                || matches!(
                    (parent.canonicalize(), account.canonicalize()),
                    (Ok(a), Ok(b)) if a == b
                )
            {
                return Err(Error::invalid(
                    "db_path conflicts with the account database",
                ));
            }
        }
        if self
            .accounts_dir
            .as_ref()
            .is_some_and(|dir| dir.as_os_str().is_empty())
        {
            return Err(Error::invalid("accounts_dir must not be empty"));
        }
        if self.host.trim().is_empty() {
            return Err(Error::invalid("host must not be empty"));
        }
        let ua = self.user_agent.trim().to_ascii_lowercase();
        if ua.is_empty() {
            return Err(Error::invalid("user_agent must not be empty"));
        }
        if self
            .user_agent
            .bytes()
            .any(|b| b.is_ascii_control() && b != b'\t')
        {
            return Err(Error::invalid(
                "user_agent contains an invalid header character",
            ));
        }
        if [
            "python-requests",
            "python-urllib",
            "curl",
            "java",
            "apache-httpclient",
            "restsharp",
        ]
        .iter()
        .any(|prefix| ua.starts_with(prefix))
        {
            return Err(Error::invalid("user_agent looks like a default library UA"));
        }
        if !self.min_request_interval_s.is_finite() || self.min_request_interval_s < 2.0 {
            return Err(Error::invalid(
                "min_request_interval_s must be >= 2.0 (API etiquette)",
            ));
        }
        if self.latest_poll_s <= 0 {
            return Err(Error::invalid("latest_poll_s must be positive"));
        }
        if self.first_delay_5m_s < 0 || self.first_delay_1h_s < 0 {
            return Err(Error::invalid(
                "first_delay_5m_s and first_delay_1h_s must be >= 0",
            ));
        }
        if self.empty_retry_s < 15 {
            return Err(Error::invalid("empty_retry_s must be >= 15"));
        }
        if self.repoll_offsets_s.iter().any(|&v| v <= 0) {
            return Err(Error::invalid("repoll_offsets_s must all be positive"));
        }
        if self.settle_s <= 0 || self.mapping_refresh_s <= 0 || self.backfill_rescan_s <= 0 {
            return Err(Error::invalid(
                "settle_s, mapping_refresh_s and backfill_rescan_s must be positive",
            ));
        }
        if self.backfill_1h_start.is_some_and(|s| s < 0) {
            return Err(Error::invalid("backfill_1h_start must be >= 0"));
        }
        let last = jiff::Timestamp::MAX.as_second();
        if !(0..=last).contains(&self.model_epoch)
            || self.backfill_1h_start.is_some_and(|value| value > last)
        {
            return Err(Error::invalid(
                "market timestamps must be valid non-negative UTC seconds",
            ));
        }
        // Health and freshness add up to three polling periods to a
        // timestamp. Reject unsafe settings before starting the writer.
        let max_delay = (i64::MAX - last) / 3;
        let delays = [
            self.latest_poll_s,
            self.first_delay_5m_s,
            self.first_delay_1h_s,
            self.empty_retry_s,
            self.settle_s,
            self.mapping_refresh_s,
            self.backfill_rescan_s,
        ];
        if self.min_request_interval_s > max_delay as f64
            || delays
                .iter()
                .chain(&self.repoll_offsets_s)
                .any(|&s| s > max_delay)
        {
            return Err(Error::invalid(
                "polling interval exceeds the supported range",
            ));
        }
        if !(0.0 < self.suspect_share && self.suspect_share <= 1.0) {
            return Err(Error::invalid("suspect_share must be in (0,1]"));
        }
        if self.visitor_budget_bytes <= 0 || self.visitor_store_bytes <= 0 {
            return Err(Error::invalid(
                "visitor_budget_bytes and visitor_store_bytes must be positive",
            ));
        }
        if self.min_free_disk_bytes < 0 {
            return Err(Error::invalid("min_free_disk_bytes must be >= 0"));
        }
        if self.client_address_header.as_ref().is_some_and(|h| {
            h.is_empty() || !h.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-')
        }) {
            return Err(Error::invalid(
                "client_address_header must be a header name",
            ));
        }
        if self.public_active_accounts == 0 {
            return Err(Error::invalid("public_active_accounts must be positive"));
        }
        // A negative retention interval would put the pruning cutoff in
        // the future, deleting every five-minute observation at startup.
        if self.retention_5m_days < 0 || self.backfill_5m_days < 0 {
            return Err(Error::invalid(
                "retention_5m_days and backfill_5m_days must not be negative",
            ));
        }
        if self.retention_5m_days < self.backfill_5m_days {
            return Err(Error::invalid(
                "retention_5m_days must be >= backfill_5m_days",
            ));
        }
        jiff::tz::TimeZoneDatabase::bundled()
            .get(&self.display_tz)
            .map_err(|_| Error::invalid(format!("unknown display_tz {:?}", self.display_tz)))?;
        Ok(())
    }

    /// The lower bound for all analytical reads.
    pub fn since(&self, ts: i64) -> i64 {
        ts.max(self.model_epoch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retention_never_prunes_against_a_future_cutoff() {
        for (keep, fill) in [("-1", "-1"), ("30", "-1"), ("-1", "0"), ("6", "7")] {
            assert!(
                Config::load([
                    ("GE_RETENTION_5M_DAYS", keep),
                    ("GE_BACKFILL_5M_DAYS", fill)
                ])
                .is_err()
            );
        }
        assert!(
            Config::load([("GE_RETENTION_5M_DAYS", "0"), ("GE_BACKFILL_5M_DAYS", "0")]).is_ok()
        );
    }
    #[test]
    fn ambiguous_paths_and_unsafe_schedule_settings_fail_early() {
        for entry in [
            ("GE_DB_PATH", ""),
            ("GE_DB_PATH", "/"),
            ("GE_DB_PATH", ":memory:"),
            ("GE_DB_PATH", "data/account-registry.db"),
            ("GE_DB_PATH", "data/account-registry.db-wal"),
            ("GE_DB_PATH", "data/account-registry.db-shm"),
            ("GE_DB_PATH", "data/account-registry.db-journal"),
            ("GE_DB_PATH", "file:/tmp/data.db?mode=rwc"),
            ("GE_ACCOUNTS_DIR", ""),
            ("GE_HOST", " "),
            ("GE_USER_AGENT", "project\r\nother-header: test"),
            ("GE_MODEL_EPOCH", "-1"),
            ("GE_MODEL_EPOCH", "9223372036854775807"),
            ("GE_BACKFILL_1H_START", "9223372036854775807"),
            ("GE_MIN_REQUEST_INTERVAL_S", "1e150"),
            ("GE_LATEST_POLL_S", "9223372036854775807"),
            ("GE_FIRST_DELAY_1H_S", "9223372036854775807"),
            ("GE_REPOLL_OFFSETS_S", "1,9223372036854775807"),
            ("GE_EMPTY_RETRY_S", "9223372036854775807"),
        ] {
            assert!(Config::load([entry]).is_err(), "{entry:?}");
        }
        assert!(
            Config::load([
                ("GE_DB_PATH", "data/test.db"),
                ("GE_MODEL_EPOCH", "0"),
                ("GE_REPOLL_OFFSETS_S", ""),
                ("GE_HOST", "0.0.0.0")
            ])
            .is_ok()
        );
    }
    #[test]
    fn config_overrides_and_validation() {
        let cfg = Config::load([
            ("GE_REPOLL_OFFSETS_S", "3700, 7300,"),
            ("GE_PORT", "9010"),
            ("GE_ACCOUNTS_DIR", "private"),
        ])
        .unwrap();
        assert_eq!(cfg.repoll_offsets_s, [3700, 7300]);
        assert_eq!(cfg.port, 9010);
        assert_eq!(cfg.accounts_dir, Some(PathBuf::from("private")));
        assert_eq!(cfg.since(0), MODEL_EPOCH);
        for bad in [
            ("GE_USER_AGENT", " CURL/8.1"),
            ("GE_USER_AGENT", "  "),
            ("GE_LATEST_POLL_S", "0"),
            ("GE_MIN_REQUEST_INTERVAL_S", "NaN"),
            ("GE_MIN_REQUEST_INTERVAL_S", "1.99"),
            ("GE_EMPTY_RETRY_S", "14"),
            ("GE_CLIENT_ADDRESS_HEADER", "X-Key: hi"),
            ("GE_DISPLAY_TZ", "../etc/passwd"),
            ("GE_SUSPECT_SHARE", "NaN"),
            ("GE_RETENTION_5M_DAYS", "6"),
        ] {
            assert!(Config::load([bad]).is_err(), "{bad:?}");
        }
    }
}
