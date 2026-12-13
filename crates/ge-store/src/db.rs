//! Connections and the three original migration families. No DDL is synthesized.
pub use crate::storage_split::initialize as initialize_storage;
use crate::{Error, Result, config::Config};
use rusqlite::{Connection, OpenFlags, Transaction, TransactionBehavior};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use url::Url;

/// Convert a named SQLite row into a record without losing integer precision.
pub fn row_value(r: &rusqlite::Row<'_>) -> rusqlite::Result<serde_json::Value> {
    use rusqlite::types::ValueRef;
    use serde_json::{Map, Value};
    let stmt = r.as_ref();
    let mut out = Map::with_capacity(stmt.column_count());
    for idx in 0..stmt.column_count() {
        let name = stmt.column_name(idx)?;
        let value = match r.get_ref(idx)? {
            ValueRef::Null => Value::Null,
            ValueRef::Integer(i) => Value::from(i),
            ValueRef::Real(f) => Value::from(f),
            ValueRef::Text(_) => Value::String(r.get(idx)?),
            ValueRef::Blob(_) => {
                return Err(rusqlite::Error::InvalidColumnType(
                    idx,
                    name.into(),
                    rusqlite::types::Type::Blob,
                ));
            }
        };
        out.insert(name.to_owned(), value);
    }
    Ok(Value::Object(out))
}

pub const ACCOUNT_ID: i64 = 0x47454131;
pub const MARKET_ID: i64 = 0x47454D31;

pub const ACCOUNT_TABLES: &[&str] = &[
    "bank_snapshot",
    "cash_series",
    "event_decant_lots",
    "event_fills",
    "event_ledger_state",
    "event_offer_links",
    "event_offers",
    "event_trips",
    "fu_snapshot",
    "ge_bridge_buy_observations",
    "ge_bridge_buy_slots",
    "ge_bridge_event_cursor",
    "ge_bridge_events",
    "ge_bridge_snapshot",
    "holding_dismissals",
    "offer_fill_events",
    "offer_fill_pairs",
    "offer_lifecycles",
    "offer_slot_observations",
    "recommendation_exposures",
    "screener_recommendations",
    "settings",
    "shown_sells",
    "watchlist",
];
pub const MARKET_TABLES: &[&str] = &[
    "bucket_1h",
    "bucket_5m",
    "fetch_log",
    "items",
    "latest",
    "poll_state",
];
macro_rules! sql {
    ($id:literal,$file:literal) => {
        (
            $id,
            include_str!(concat!("../../../src/ge_advisor/migrations/", $file)),
        )
    };
}
type Migrations = &'static [(i64, &'static str)];
const COMBINED: Migrations = &[
    sql!(1, "0001_market_data.sql"),
    sql!(2, "0002_fetch_revisions.sql"),
    sql!(3, "0003_settings.sql"),
    sql!(4, "0004_trade_log.sql"),
    sql!(5, "0005_paper.sql"),
    sql!(6, "0006_fill_price_known.sql"),
    sql!(7, "0007_fu_snapshot.sql"),
    sql!(8, "0008_bank_snapshot.sql"),
    sql!(9, "0009_ge_bridge.sql"),
    sql!(10, "0010_import_events.sql"),
    sql!(11, "0011_watchlist.sql"),
    sql!(12, "0012_forward_evidence.sql"),
    sql!(13, "0013_offer_reconciliation.sql"),
    sql!(14, "0014_fill_price_corrections.sql"),
    sql!(15, "0015_overnight_schedule.sql"),
    sql!(16, "0016_atomic_forward_scoring.sql"),
    sql!(17, "0017_import_review.sql"),
    sql!(18, "0018_submission_receipts.sql"),
    sql!(19, "0019_cash_submission_receipts.sql"),
    sql!(20, "0020_observed_buy_usage.sql"),
    sql!(21, "0021_observed_buy_cost.sql"),
    sql!(22, "0022_offer_lifecycle.sql"),
    sql!(23, "0023_forget_backfilled_buy_cost.sql"),
    sql!(24, "0024_bridge_ledger_proceeds.sql"),
    sql!(25, "0025_ge_bridge_events.sql"),
    sql!(26, "0026_profit_attribution.sql"),
    sql!(27, "0027_bid_placement_test.sql"),
    sql!(28, "0028_item_icon.sql"),
    sql!(29, "0029_shadow_scores.sql"),
    sql!(30, "0030_ml_slot.sql"),
    sql!(31, "0031_shown_rows.sql"),
    sql!(32, "0032_shown_sells.sql"),
    sql!(33, "0033_cash_series.sql"),
    sql!(34, "0034_bond_resales.sql"),
    sql!(35, "0035_exposure_forecast.sql"),
];
const MARKET: Migrations = &[sql!(1, "market/0001_baseline.sql")];
const ACCOUNT: Migrations = &[
    sql!(1, "account/0001_baseline.sql"),
    sql!(2, "account/0002_shadow_scores.sql"),
    sql!(3, "account/0003_ml_slot.sql"),
    sql!(4, "account/0004_shown_rows.sql"),
    sql!(5, "account/0005_shown_sells.sql"),
    sql!(6, "account/0006_cash_series.sql"),
    sql!(7, "account/0007_bond_resales.sql"),
    sql!(8, "account/0008_exposure_forecast.sql"),
];
pub fn connect(path: impl AsRef<Path>) -> Result<Connection> {
    let path = path.as_ref();
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?
    }
    let conn = open(path, false, true)?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    Ok(conn)
}

pub(crate) fn open(path: &Path, readonly: bool, create: bool) -> Result<Connection> {
    open_with_flags(path, readonly, create, OpenFlags::SQLITE_OPEN_URI)
}

pub(crate) fn open_with_flags(
    path: &Path,
    readonly: bool,
    create: bool,
    flags: OpenFlags,
) -> Result<Connection> {
    let access = if readonly {
        OpenFlags::SQLITE_OPEN_READ_ONLY
    } else if create {
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE
    } else {
        OpenFlags::SQLITE_OPEN_READ_WRITE
    };
    let conn = Connection::open_with_flags(path, access | flags | OpenFlags::SQLITE_OPEN_NO_MUTEX)?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    conn.execute_batch("PRAGMA foreign_keys=ON; PRAGMA synchronous=NORMAL;")?;
    Ok(conn)
}

pub fn account_path(cfg: &Config) -> PathBuf {
    let dir = cfg
        .accounts_dir
        .clone()
        .unwrap_or_else(|| cfg.db_path.with_file_name("accounts"));
    let path = dir.join("default.db");
    std::path::absolute(&path).unwrap_or(path)
}

pub fn market_cache_identity(conn: &Connection) -> Result<String> {
    let path:String=conn.query_row(
        "SELECT file FROM pragma_database_list WHERE name IN ('main','market') ORDER BY name DESC LIMIT 1",[],|row|row.get(0))?;
    // Private memory connections must never share cached rows, even after address reuse.
    Ok(if path.is_empty() {
        format!("memory:{:032x}", rand::random::<u128>())
    } else {
        path
    })
}

pub(crate) fn objects(conn: &Connection, schema: &str) -> Result<BTreeSet<String>> {
    debug_assert!(matches!(schema, "temp" | "main" | "market"));
    let mut stmt = conn.prepare(&format!(
        "SELECT type,lower(name) FROM {schema}.sqlite_schema
        WHERE type IN ('table','view') AND name NOT GLOB 'sqlite_*'"
    ))?;
    let mut entries = stmt.query([])?;
    let mut names = BTreeSet::new();
    while let Some(row) = entries.next()? {
        if row.get::<_, String>(0)? != "table" && schema != "temp" {
            return Err(Error::invalid("Unexpected SQLite view"));
        }
        names.insert(row.get(1)?);
    }
    Ok(names)
}
pub(crate) fn owns(conn: &Connection, schema: &str, expected: &[&str]) -> Result<bool> {
    let tables = objects(conn, schema)?;
    Ok(tables.len() == expected.len() && expected.iter().all(|&name| tables.contains(name)))
}

pub fn check_layout(conn: &Connection) -> Result<()> {
    if application_id(conn)? != ACCOUNT_ID
        || conn.query_row("PRAGMA market.application_id", [], |r| r.get::<_, i64>(0))? != MARKET_ID
        || !owns(conn, "market", MARKET_TABLES)?
        || !owns(conn, "main", ACCOUNT_TABLES)?
        || objects(conn, "temp")?.iter().any(|name| {
            ACCOUNT_TABLES.contains(&name.as_str()) || MARKET_TABLES.contains(&name.as_str())
        })
    {
        return Err(Error::invalid(
            "Incomplete, invalid or shadowed account/market SQLite schema",
        ));
    }
    Ok(())
}

pub fn account_connection(cfg: &Config) -> Result<Connection> {
    let conn = open(&account_path(cfg), false, false)?;
    let mut uri = Url::from_file_path(cfg.db_path.canonicalize()?)
        .map_err(|_| Error::invalid("Invalid market path"))?;
    uri.set_query(Some("mode=ro"));
    conn.execute("ATTACH DATABASE ? AS market", [uri.as_str()])?;
    check_layout(&conn)?;
    Ok(conn)
}

pub fn market_connection(cfg: &Config, readonly: bool) -> Result<Connection> {
    let conn = open(&cfg.db_path, readonly, false)?;
    if application_id(&conn)? != MARKET_ID || !owns(&conn, "main", MARKET_TABLES)? {
        return Err(Error::invalid("Expected an initialized market database"));
    }
    Ok(conn)
}

pub fn application_id(conn: &Connection) -> Result<i64> {
    Ok(conn.query_row("PRAGMA main.application_id", [], |r| r.get(0))?)
}
pub fn version(conn: &Connection) -> Result<i64> {
    Ok(conn.query_row("PRAGMA main.user_version", [], |r| r.get(0))?)
}
fn family(id: i64) -> Result<Migrations> {
    match id {
        0 => Ok(COMBINED),
        ACCOUNT_ID => Ok(ACCOUNT),
        MARKET_ID => Ok(MARKET),
        _ => Err(Error::invalid("Unexpected SQLite application_id")),
    }
}
fn pending(conn: &Connection, id: i64) -> Result<Migrations> {
    let version = version(conn)?;
    let entries = family(id)?;
    if version < 0 || version > entries.last().unwrap().0 {
        return Err(Error::invalid(format!(
            "Unsupported database version {version}"
        )));
    }
    Ok(&entries[entries.partition_point(|(n, _)| *n <= version)..])
}
pub fn pending_migrations(conn: &Connection) -> Result<Vec<i64>> {
    Ok(pending(conn, application_id(conn)?)?
        .iter()
        .map(|(n, _)| *n)
        .collect())
}

pub(crate) fn immediate(conn: &Connection) -> Result<Transaction<'_>> {
    Ok(Transaction::new_unchecked(
        conn,
        TransactionBehavior::Immediate,
    )?)
}

fn apply(conn: &Connection, n: i64, sql: &str) -> Result<()> {
    conn.execute_batch(sql)?;
    conn.pragma_update(None, "user_version", n)?;
    Ok(())
}

pub(crate) fn migrate_in_tx(conn: &Connection, id: i64) -> Result<()> {
    debug_assert!(!conn.is_autocommit());
    for &(n, sql) in pending(conn, id)? {
        apply(conn, n, sql)?;
    }
    Ok(())
}

pub fn migrate(conn: &Connection) -> Result<i64> {
    let family = application_id(conn)?;
    for &(n, sql) in pending(conn, family)? {
        let tx = immediate(conn)?;
        // A second public worker could have finished a visitor migration in the interim.
        if version(&tx)? < n {
            apply(&tx, n, sql)?;
        }
        tx.commit()?;
    }
    version(conn)
}

/// Create a fresh private account or migrate a previously initialized one.
pub fn initialize_account(path: &Path, create: bool) -> Result<()> {
    let conn = open(path, false, create)?;
    let id = application_id(&conn)?;
    if id != ACCOUNT_ID
        && !(create && id == 0 && version(&conn)? == 0 && objects(&conn, "main")?.is_empty())
    {
        return Err(Error::invalid("Invalid account file"));
    }
    conn.pragma_update(None, "journal_mode", "WAL")?;
    let tx = immediate(&conn)?;
    migrate_in_tx(&tx, ACCOUNT_ID)?;
    tx.pragma_update(None, "application_id", ACCOUNT_ID)?;
    if !owns(&tx, "main", ACCOUNT_TABLES)? {
        return Err(Error::invalid("Invalid account schema"));
    }
    tx.commit()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_migrations_are_numbered_and_idempotent() {
        for (id, ver) in [(0, 35), (ACCOUNT_ID, 8), (MARKET_ID, 1)] {
            let conn = connect(":memory:").unwrap();
            conn.pragma_update(None, "application_id", id).unwrap();
            assert_eq!(
                pending_migrations(&conn).unwrap(),
                (1..=ver).collect::<Vec<_>>()
            );
            assert_eq!(migrate(&conn).unwrap(), ver);
            assert!(pending_migrations(&conn).unwrap().is_empty());
            assert_eq!(migrate(&conn).unwrap(), ver);
        }
    }

    #[test]
    fn market_is_read_only_even_in_a_writable_account() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config {
            db_path: dir.path().join("m? a#rket.db"),
            ..Config::default()
        };
        let market = connect(&cfg.db_path).unwrap();
        market
            .pragma_update(None, "application_id", MARKET_ID)
            .unwrap();
        migrate(&market).unwrap();
        fs::create_dir(dir.path().join("accounts")).unwrap();
        initialize_account(&account_path(&cfg), true).unwrap();
        let conn = account_connection(&cfg).unwrap();
        conn.execute("INSERT INTO settings VALUES('k','true')", [])
            .unwrap();
        assert!(conn.execute("DELETE FROM market.items", []).is_err());
        conn.execute_batch("CREATE TEMP TABLE ItEmS(value TEXT);")
            .unwrap();
        assert!(check_layout(&conn).is_err());
        assert_eq!(
            market_cache_identity(&conn).unwrap(),
            market_cache_identity(&market).unwrap()
        );
    }
}
