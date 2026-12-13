//! Validate before any rows reach SQLite. In particular a missing required key is
//! different from an explicit null, and JSON booleans are never integer volumes.

use ge_core::model::{Gp, Ts};
use serde_json::{Map, Value};

use crate::{BucketRow, Error, ItemRow, LatestRow, Result};

type Object = Map<String, Value>;
pub type TimeSeries = (i64, Vec<(i64, BucketRow)>);

fn invalid(at: &str, expected: &str, value: &Value) -> Error {
    Error::Payload(format!(
        "{at}: expected {expected}, got {:.120}",
        value.to_string()
    ))
}

fn object<'a>(v: &'a Value, at: &str) -> Result<&'a Object> {
    v.as_object().ok_or_else(|| invalid(at, "an object", v))
}

fn list<'a>(v: &'a Value, at: &str) -> Result<&'a [Value]> {
    v.as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| invalid(at, "a list", v))
}

fn field<'a>(record: &'a Object, key: &str, at: &str) -> Result<&'a Value> {
    record
        .get(key)
        .ok_or_else(|| Error::Payload(format!("{at}: missing key '{key}'")))
}

fn int(v: &Value, at: &str) -> Result<i64> {
    v.as_i64().ok_or_else(|| {
        let expected = if v.is_u64() {
            "an integer within the database range"
        } else {
            "an integer"
        };
        invalid(at, expected, v)
    })
}

fn positive(v: &Value, at: &str) -> Result<i64> {
    let n = int(v, at)?;
    if n <= 0 {
        return Err(invalid(at, "a positive integer", v));
    }
    Ok(n)
}

fn volume(v: &Value, at: &str) -> Result<i64> {
    let n = int(v, at)?;
    if n < 0 {
        return Err(invalid(at, "a non-negative volume", v));
    }
    Ok(n)
}

fn item_id(key: &str, at: &str) -> Result<i64> {
    if !key.is_empty()
        && key.bytes().all(|c| c.is_ascii_digit())
        && let Ok(id) = key.parse::<i64>()
        && id > 0
    {
        return Ok(id);
    }
    Err(Error::Payload(format!(
        "{at}: expected a positive numeric item id, got '{key:.120}'"
    )))
}

fn average(v: &Value, at: &str) -> Result<Option<f64>> {
    // Check integers before casting. 2^53 + 1 would otherwise round down into range.
    const MAX: u64 = 1 << 53;
    if v.is_null() {
        return Ok(None);
    }
    if v.as_u64().is_none_or(|n| n <= MAX)
        && let Some(n) = v.as_f64()
        && (1.0..=MAX as f64).contains(&n)
    {
        return Ok(Some(n));
    }
    Err(invalid(at, "a finite price from 1 to 2**53 or null", v))
}

fn bucket_row(item_id: i64, rec: &Object, at: &str) -> Result<BucketRow> {
    let avg = |key| average(field(rec, key, at)?, &format!("{at}.{key}"));
    let vol = |key| volume(field(rec, key, at)?, &format!("{at}.{key}"));
    let row = BucketRow {
        item_id,
        avg_high: avg("avgHighPrice")?,
        high_vol: vol("highPriceVolume")?,
        avg_low: avg("avgLowPrice")?,
        low_vol: vol("lowPriceVolume")?,
    };
    for (price, volume) in [(row.avg_high, row.high_vol), (row.avg_low, row.low_vol)] {
        match (price, volume) {
            (None, n) if n != 0 => {
                return Err(Error::Payload(format!(
                    "{at}: null average with non-zero volume"
                )));
            }
            (Some(_), 0) => return Err(Error::Payload(format!("{at}: average with zero volume"))),
            _ => {}
        }
    }
    Ok(row)
}

pub fn parse_latest(payload: &Value) -> Result<Vec<LatestRow>> {
    let data = object(
        field(object(payload, "/latest")?, "data", "/latest")?,
        "/latest.data",
    )?;
    let mut rows = Vec::with_capacity(data.len());
    for (key, value) in data {
        let at = format!("/latest item {key}");
        let record = object(value, &at)?;
        let number = |k| {
            let v = field(record, k, &at)?;
            if v.is_null() {
                Ok(None)
            } else {
                positive(v, &format!("{at}.{k}")).map(Some)
            }
        };
        let price = |k| {
            number(k)?
                .map(Gp::try_from)
                .transpose()
                .map_err(|why| Error::Payload(format!("{at}: {why}")))
        };
        let row = LatestRow {
            item_id: item_id(key, &at)?,
            high: price("high")?,
            high_time: number("highTime")?.map(Ts),
            low: price("low")?,
            low_time: number("lowTime")?.map(Ts),
        };
        if row.high.is_some() != row.high_time.is_some()
            || row.low.is_some() != row.low_time.is_some()
        {
            return Err(Error::Payload(format!(
                "{at}: price and its time must be null together"
            )));
        }
        rows.push(row);
    }
    Ok(rows)
}

/// Empty buckets are valid. The scheduler decides when an empty result is final.
pub fn parse_bucket(payload: &Value, expected_ts: Option<i64>) -> Result<(i64, Vec<BucketRow>)> {
    let root = object(payload, "bucket")?;
    let ts = volume(field(root, "timestamp", "bucket")?, "bucket.timestamp")?;
    if let Some(expected) = expected_ts
        && ts != expected
    {
        return Err(Error::Payload(format!(
            "bucket: requested timestamp {expected}, got {ts}"
        )));
    }
    let at = format!("bucket {ts}");
    let data = object(field(root, "data", &at)?, &format!("{at}.data"))?;
    let mut rows = Vec::with_capacity(data.len());
    for (key, value) in data {
        let id = item_id(key, &at)?;
        let row_at = format!("{at} item {key}");
        rows.push(bucket_row(id, object(value, &row_at)?, &row_at)?);
    }
    Ok((ts, rows))
}

pub fn parse_mapping(payload: &Value) -> Result<Vec<ItemRow>> {
    let items = list(payload, "/mapping")?;
    let mut rows = Vec::with_capacity(items.len());
    for value in items {
        let record = object(value, "/mapping item")?;
        let id = positive(field(record, "id", "/mapping item")?, "/mapping item.id")?;
        let at = format!("/mapping item {id}");
        let name = field(record, "name", &at)?;
        let members = field(record, "members", &at)?;
        let optional = |key, parse: fn(&Value, &str) -> Result<i64>| {
            record
                .get(key)
                .filter(|v| !v.is_null())
                .map(|v| parse(v, &format!("{at}.{key}")))
                .transpose()
        };
        rows.push(ItemRow {
            item_id: id,
            name: name
                .as_str()
                .ok_or_else(|| invalid(&format!("{at}.name"), "a string", name))?
                .to_owned(),
            members: members
                .as_bool()
                .ok_or_else(|| invalid(&format!("{at}.members"), "a boolean", members))?,
            buy_limit: optional("limit", volume)?,
            lowalch: optional("lowalch", int)?,
            highalch: optional("highalch", int)?,
            value: optional("value", int)?,
            // A malformed decoration should not discard a valid market mapping.
            icon: record
                .get("icon")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty() && s.chars().count() <= 200 && !s.contains(['/', '\\']))
                .map(str::to_owned),
        });
    }
    Ok(rows)
}

/// Used only by the per-item chart client.
pub fn parse_timeseries(payload: &Value) -> Result<TimeSeries> {
    let root = object(payload, "/timeseries")?;
    let id = int(field(root, "itemId", "/timeseries")?, "/timeseries.itemId")?;
    let step = int(
        field(root, "timestep", "/timeseries")?,
        "/timeseries.timestep",
    )?;
    let data = list(field(root, "data", "/timeseries")?, "/timeseries.data")?;
    let mut points = Vec::with_capacity(data.len());
    let at = format!("/timeseries {id} point");
    for value in data {
        let record = object(value, &at)?;
        let ts = int(field(record, "timestamp", &at)?, &format!("{at}.timestamp"))?;
        points.push((ts, bucket_row(id, record, &format!("{at} {ts}"))?));
    }
    Ok((step, points))
}
