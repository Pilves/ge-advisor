//! JSON on the existing SQLite boundary. A compact, sorted event body is the
//! deduplication key. Recommendation ids use the SHA-256 of compact JSON. Other
//! columns also have to round trip through the previous implementation.
use std::fmt::Write as _;

use crate::{Error, Result};
pub(crate) use ge_store::db::row_value;
use rusqlite::{Connection, OptionalExtension, Params};
use serde::Serialize;
use serde_json::Value;

pub(crate) fn exact_keys(v: &Value, required: &[&str], optional: &[&str]) -> bool {
    v.as_object().is_some_and(|obj| {
        required.iter().all(|k| obj.contains_key(*k))
            && obj
                .keys()
                .all(|k| required.contains(&k.as_str()) || optional.contains(&k.as_str()))
    })
}

pub(crate) fn between(v: &Value, lo: i64, hi: i64) -> bool {
    v.as_i64().is_some_and(|i| (lo..=hi).contains(&i))
}

/// Column helpers for values read from existing typed tables or validated objects.
/// API inputs always pass the corresponding whitelist before entering the ledger.
pub trait Fields {
    fn int(&self, key: &str) -> i64;
    fn text(&self, key: &str) -> &str;
    fn yes(&self, key: &str) -> bool;
    fn list(&self, key: &str) -> &[Value];
}
impl Fields for Value {
    fn int(&self, key: &str) -> i64 {
        self[key].as_i64().expect("required ledger integer")
    }

    fn text(&self, key: &str) -> &str {
        self[key].as_str().expect("required ledger string")
    }

    fn yes(&self, key: &str) -> bool {
        self[key] == true || self[key] == 1
    }

    fn list(&self, key: &str) -> &[Value] {
        self[key].as_array().map(Vec::as_slice).unwrap_or_default()
    }
}

pub(crate) fn one(conn: &Connection, sql: &str, p: impl Params) -> Result<Option<Value>> {
    Ok(conn
        .prepare_cached(sql)?
        .query_row(p, row_value)
        .optional()?)
}

pub(crate) fn many(conn: &Connection, sql: &str, p: impl Params) -> Result<Vec<Value>> {
    Ok(conn
        .prepare_cached(sql)?
        .query_map(p, row_value)?
        .collect::<rusqlite::Result<_>>()?)
}

pub(crate) fn exists(conn: &Connection, sql: &str, p: impl Params) -> Result<bool> {
    Ok(conn.prepare_cached(sql)?.exists(p)?)
}

pub(crate) fn setting(conn: &Connection, key: &str) -> Result<Option<Value>> {
    let raw = conn
        .prepare_cached("SELECT value_json FROM settings WHERE key=?")?
        .query_row([key], |r| r.get::<_, String>(0))
        .optional()?;
    Ok(raw.map(|s| serde_json::from_str(&s)).transpose()?)
}

pub(crate) fn store(conn: &Connection, key: &str, data: &Value) -> Result<()> {
    conn.prepare_cached("INSERT INTO settings(key,value_json) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json")?
        .execute((key, compact(data)))?;
    Ok(())
}

pub(crate) fn immediate<T>(
    conn: &Connection,
    apply: impl FnOnce(&Connection) -> Result<T>,
) -> Result<T> {
    let tx = rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)?;
    let result = apply(&tx)?;
    tx.commit()?;
    Ok(result)
}

pub(crate) fn ensure(ok: bool, message: impl Into<String>) -> Result<()> {
    if !ok {
        return Err(Error::Invalid(message.into()));
    }
    Ok(())
}

pub(crate) fn sorted_compact(v: &Value) -> String {
    // Whitelisted events have only ASCII keys and enum values, integers and
    // booleans. Sorting recursively includes decants' nested item arrays.
    let mut sorted = v.clone();
    sorted.sort_all_objects();
    sorted.to_string()
}

pub(crate) fn compact(v: &Value) -> String {
    let mut out = String::new();
    encode(v, false, &mut out);
    out
}

pub fn spaced<T: Serialize>(v: &T) -> Result<String> {
    let mut out = String::new();
    encode(&serde_json::to_value(v)?, true, &mut out);
    Ok(out)
}

fn string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                for unit in c.encode_utf16(&mut [0; 2]) {
                    write!(out, "\\u{unit:04x}").unwrap();
                }
            }
        }
    }
    out.push('"');
}

fn encode(v: &Value, spaced: bool, out: &mut String) {
    let sep = if spaced { ", " } else { "," };
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::String(s) => string(s, out),
        Value::Number(n) => {
            if n.is_f64() {
                let x = n.as_f64().unwrap();
                // Python switches to scientific notation below 1e-4 or at
                // 1e16 and always gives the exponent a sign and two digits.
                if x != 0.0 && !(1e-4..1e16).contains(&x.abs()) {
                    let s = format!("{x:e}");
                    let (mantissa, exponent) = s.split_once('e').unwrap();
                    write!(out, "{mantissa}e{:+03}", exponent.parse::<i32>().unwrap()).unwrap();
                } else {
                    write!(out, "{x:?}").unwrap();
                }
            } else {
                write!(out, "{n}").unwrap();
            }
        }
        Value::Array(values) => {
            out.push('[');
            for (i, item) in values.iter().enumerate() {
                if i != 0 {
                    out.push_str(sep)
                }
                encode(item, spaced, out);
            }
            out.push(']');
        }
        Value::Object(object) => {
            out.push('{');
            for (i, (k, item)) in object.iter().enumerate() {
                if i != 0 {
                    out.push_str(sep)
                }
                string(k, out);
                out.push_str(if spaced { ": " } else { ":" });
                encode(item, spaced, out);
            }
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn compatible_json_spelling() {
        assert_eq!(
            spaced(&json!({"é": ["🎵\n",1e-5,0.0001,1e16,-0.0,1.0]})).unwrap(),
            r#"{"\u00e9": ["\ud83c\udfb5\n", 1e-05, 0.0001, 1e+16, -0.0, 1.0]}"#
        );
        assert_eq!(
            sorted_compact(&json!({"type":"decant","from":[{"quantity":2,"id":1}]})),
            r#"{"from":[{"id":1,"quantity":2}],"type":"decant"}"#
        );
    }
}
