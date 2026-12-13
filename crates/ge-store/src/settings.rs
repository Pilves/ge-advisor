//! Account-local settings. Keep the existing keys and JSON readable across rollback.
use crate::{Error, Result};
use ge_core::model::{Gp, Params};
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use serde_json::Value;
use std::collections::BTreeSet;

pub const DEFAULT_OPENING_LIQUID: i64 = 14_000_000;
pub const MAX_GP: i64 = i64::MAX;
const HIDDEN: &str = "conversions.hidden";
const SLOT_ALERTS: &str = "alerts.slots";

pub fn load_params(mode: &str) -> Params {
    if mode == "overnight" {
        Params::overnight()
    } else {
        Params::session()
    }
}

/// Parse the decimal text as digits, including suffix scaling. No float rounding.
pub fn parse_gp(text: &str) -> Result<Gp> {
    let bad = || Error::invalid("must be a whole number of gp, like 14,000,000 or 14m");
    let mut digits: String = text
        .chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, ',' | '_'))
        .collect();
    let places = match digits.as_bytes().last() {
        Some(b'k' | b'K') => 3,
        Some(b'm' | b'M') => 6,
        Some(b'b' | b'B') => 9,
        _ => 0,
    };
    if places != 0 {
        digits.pop();
    }
    let (whole, fraction) = match digits.split_once('.') {
        None => (digits.as_str(), ""),
        Some((_, "")) => return Err(bad()),
        Some((w, f)) if places != 0 => (w, f.trim_end_matches('0')),
        _ => return Err(bad()),
    };
    if whole.is_empty()
        || fraction.len() > places
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return Err(bad());
    }
    let gp: i64 = format!("{whole}{fraction:0<places$}")
        .parse()
        .map_err(|_| {
            Error::invalid(format!(
                "must be at most {} gp",
                ge_core::pynum::grouped(MAX_GP)
            ))
        })?;
    if gp == 0 {
        return Err(Error::invalid("must be > 0"));
    }
    Gp::try_from(gp).map_err(Error::invalid)
}

fn get(conn: &Connection, key: &str) -> Result<Option<Value>> {
    let encoded = conn
        .query_row("SELECT value_json FROM settings WHERE key=?", [key], |r| {
            r.get::<_, String>(0)
        })
        .optional()?;
    Ok(encoded.and_then(|s| serde_json::from_str(&s).ok()))
}

fn put(conn: &Connection, key: &str, data: Option<&str>) -> Result<()> {
    if let Some(data) = data {
        conn.execute("INSERT INTO settings(key,value_json) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json", params![key,data])?;
    } else {
        conn.execute("DELETE FROM settings WHERE key=?", [key])?;
    }
    Ok(())
}

pub fn hidden_conversions(conn: &Connection) -> Result<BTreeSet<String>> {
    Ok(get(conn, HIDDEN)?
        .as_ref()
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect())
}

pub fn set_conversion_hidden(conn: &Connection, key: &str, hidden: bool) -> Result<()> {
    let txn = Transaction::new_unchecked(conn, TransactionBehavior::Immediate)?;
    let mut keys = hidden_conversions(&txn)?;
    if hidden {
        keys.insert(key.to_string());
    } else {
        keys.remove(key);
    }
    let data = if keys.is_empty() {
        None
    } else {
        // Match the separators used by json.dumps for the stored list.
        let encoded = keys
            .iter()
            .map(serde_json::to_string)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Some(format!("[{}]", encoded.join(", ")))
    };
    put(&txn, HIDDEN, data.as_deref())?;
    txn.commit()?;
    Ok(())
}

pub fn slot_alerts(conn: &Connection) -> Result<bool> {
    Ok(get(conn, SLOT_ALERTS)? == Some(Value::Bool(true)))
}
pub fn set_slot_alerts(conn: &Connection, on: bool) -> Result<()> {
    put(conn, SLOT_ALERTS, on.then_some("true"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_gp() {
        for (text, expected) in [
            ("14 000,000", 14_000_000),
            ("14_M", 14_000_000),
            ("1.23400k", 1234),
            ("1.500b", 1_500_000_000),
            ("9223372036.854775807b", MAX_GP),
        ] {
            assert_eq!(parse_gp(text).unwrap().get(), expected);
        }
        for bad in [
            "12.0",
            "0",
            "+5",
            "-4",
            "∞",
            "1.2.3b",
            "1.0001k",
            "9223372036.854775808b",
            "k",
            "1.k",
        ] {
            assert!(parse_gp(bad).is_err(), "{bad}");
        }
    }
    #[test]
    fn no_new_tables() -> Result<()> {
        let c = Connection::open_in_memory()?;
        c.execute_batch("CREATE TABLE settings(key TEXT PRIMARY KEY, value_json TEXT NOT NULL)")?;
        assert!(!slot_alerts(&c)?);
        set_slot_alerts(&c, true)?;
        assert!(slot_alerts(&c)?);
        set_conversion_hidden(&c, "abc", true)?;
        set_conversion_hidden(&c, "a", true)?;
        set_conversion_hidden(&c, "a", true)?;
        assert_eq!(
            hidden_conversions(&c)?,
            BTreeSet::from(["abc".to_string(), "a".to_string()])
        );
        set_slot_alerts(&c, false)?;
        for key in ["a", "abc"] {
            set_conversion_hidden(&c, key, false)?;
        }
        assert_eq!(
            c.query_row("SELECT count(*) FROM settings", [], |r| r.get::<_, i64>(0))?,
            0
        );
        Ok(())
    }
}
