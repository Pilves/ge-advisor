//! Freeze the attribution seen when a buy was placed. The canonical signal
//! and across-panel evidence must each win a handoff race independently.
use std::collections::BTreeSet;

use crate::{
    Error, Result,
    event_ledger::{LINK_LOOKBACK_S, link_buy},
    offer_ledger::{EXPOSURE_BEFORE_OFFER, EXPOSURE_TIME_MS, RECOMMENDATION_RETENTION_S},
    wire::{Fields, compact, immediate, many},
};
use rusqlite::{Connection, named_params, params, params_from_iter, types::Value as Sql};
use serde_json::{Value, json};

const FORECAST: [&str; 15] = [
    "status",
    "rec_id",
    "mode",
    "shown_ts",
    "rec_bid",
    "rec_ask",
    "rec_qty",
    "expected_sold_qty",
    "forecast_json",
    "liquidity_tier",
    "shadow_a8",
    "shadow_a8_version",
    "shadow_fill5",
    "shadow_fill5_version",
    "ml_model",
];
const TEST: [&str; 3] = ["bid_arm", "bid_ref", "bid_test"];
const DETAIL: [&str; 2] = ["shown_rec_id", "shown_json"];
type Keys = BTreeSet<(i64, i64)>;

fn query(sources: &str, where_sql: &str) -> String {
    format!(
        "SELECT o.offer_id AS buy_offer_id,o.item_id,o.price,o.placed_ts,
                g.t_ms >= (g.received_at + 1) * 1000 AS pc_ahead,
                -- A stamp past receipt shows the PC's clock is at least that far ahead, so a
                -- pick counts only if it was served that much earlier than receipt.
                CASE WHEN g.t_ms >= (g.received_at + 1) * 1000
                THEN 2 * g.received_at * 1000 - g.t_ms
                ELSE min(g.t_ms,g.received_at * 1000) END AS cutoff_ms,l.*
             FROM {sources}
             LEFT JOIN event_offer_links l ON o.offer_id=l.offer_id
             WHERE o.side='buy' AND o.placed_ts IS NOT NULL {where_sql}"
    )
}

pub fn link_buys(conn: &Connection, now: i64, relink: bool) -> Result<usize> {
    let write = |conn: &Connection| {
        let rows = many(
            conn,
            &query(
                "event_offers o JOIN ge_bridge_events g ON g.event_id=o.offer_id",
                "AND (l.offer_id IS NULL OR (? AND o.placed_ts - ? >= ?)) ORDER BY o.offer_id",
            ),
            params![relink, LINK_LOOKBACK_S, now - RECOMMENDATION_RETENTION_S],
        )?;
        write_links(conn, now, rows, None)
    };
    if conn.is_autocommit() {
        immediate(conn, write)
    } else {
        write(conn)
    }
}

pub fn reconcile_sampled_buys(
    conn: &Connection,
    inserted: &Keys,
    shown_ts: i64,
    handoff_ms: i64,
    written_ms: i64,
) -> Result<usize> {
    if inserted.is_empty() {
        return Ok(0);
    }
    let items = serde_json::to_string(
        &inserted
            .iter()
            .map(|(item, _)| item)
            .collect::<BTreeSet<_>>(),
    )?;
    let rows = many(
        conn,
        &query(
            "ge_bridge_events g INDEXED BY ge_bridge_events_time CROSS JOIN event_offers o ON o.offer_id=g.event_id",
            "AND g.t_ms > :sent AND g.t_ms <= :written AND g.type='placed'
         AND g.received_at BETWEEN :sent / 1000 AND :written / 1000
         AND l.linked_at BETWEEN :sent / 1000 AND :written / 1000
         AND o.item_id IN (SELECT value FROM json_each(:items))
         AND (l.rec_id IS NULL OR l.forecast_json IS NOT NULL OR l.shown_rec_id IS NULL
              OR l.shown_json ->> '$.recorded_at_ms' IS NOT NULL)",
        ),
        named_params! {":sent":handoff_ms,":written":written_ms,":items":items},
    )?;
    let keys = inserted.iter().map(|&(_, rec)| (rec, shown_ts)).collect();
    write_links(conn, written_ms / 1000, rows, Some(&keys))
}

fn scalar(v: &Value) -> Result<Sql> {
    // rusqlite's JSON feature encodes a String with quotation marks. Text
    // columns here contain the underlying string, including any JSON text.
    match v {
        Value::Null => Ok(Sql::Null),
        Value::String(s) => Ok(Sql::Text(s.clone())),
        Value::Number(n) if n.is_i64() => Ok(Sql::Integer(n.as_i64().unwrap())),
        Value::Number(n) if n.is_f64() => Ok(Sql::Real(n.as_f64().unwrap())),
        _ => Err(Error::Corrupt("invalid offer link field")),
    }
}

fn write_links(
    conn: &Connection,
    now: i64,
    pending: Vec<Value>,
    raced: Option<&Keys>,
) -> Result<usize> {
    if pending.is_empty() {
        return Ok(0);
    }
    let first: Option<i64> = conn.query_row(
        &format!(
            "SELECT min({EXPOSURE_TIME_MS}) FROM recommendation_exposures e
                 JOIN screener_recommendations r USING(rec_id) WHERE r.record_only IS NULL"
        ),
        [],
        |r| r.get(0),
    )?;
    let coverage = first.map(|ms| (now - RECOMMENDATION_RETENTION_S).max((ms + 999) / 1000));
    let fields = FORECAST
        .into_iter()
        .chain(TEST)
        .chain(DETAIL)
        .collect::<Vec<_>>();
    let mut columns = vec!["offer_id"];
    columns.extend(&fields);
    columns.push("linked_at");
    let updates = columns[1..]
        .iter()
        .map(|k| format!("{k}=excluded.{k}"))
        .collect::<Vec<_>>()
        .join(",");
    let mut upsert=conn.prepare_cached(&format!(
        "INSERT INTO event_offer_links ({}) VALUES ({}) ON CONFLICT(offer_id) DO UPDATE SET {updates}",
        columns.join(","),vec!["?";columns.len()].join(",")))?;
    let show_sql = format!(
        "SELECT r.rec_id,r.mode,e.shown_ts,r.item_id,r.rec_buy_price,r.rec_sell_price,
                r.rec_qty,e.forecast_json ->> '$.expected_sold_qty' AS expected_sold_qty,
                r.liquidity_tier,r.bid_arm,r.bid_ref,
                r.shadow_a8,r.shadow_a8_version,r.shadow_fill5,r.shadow_fill5_version,
                r.ml_model,r.record_only,e.forecast_json,{EXPOSURE_TIME_MS} AS served_ms
         FROM recommendation_exposures e JOIN screener_recommendations r USING(rec_id)
         WHERE e.shown_ts <= :placed AND {EXPOSURE_TIME_MS} >= :start * 1000
           AND r.item_id=:item AND {EXPOSURE_BEFORE_OFFER}"
    );
    let mut written = 0;
    for offer in pending {
        let placed = offer.int("placed_ts");
        let start = placed - LINK_LOOKBACK_S;
        if raced.is_none() && !offer["offer_id"].is_null() && coverage.is_none_or(|t| start < t) {
            continue;
        }
        let item = offer.int("item_id");
        let price = offer.int("price");
        let cutoff = offer["cutoff_ms"].as_i64();
        // On a fast clock the order of pick and buy is only bounded: link the pick, inherit no
        // forecast (row 206), and never claim that nothing was shown.
        let ahead = offer.int("pc_ahead") != 0;
        let coverage = coverage.filter(|_| !ahead);
        let mut shown = many(
            conn,
            &show_sql,
            named_params! {
                ":placed":placed,":start":start,":item":item,":forecast_cutoff_ms":cutoff
            },
        )?;
        if ahead {
            for row in &mut shown {
                row["forecast_json"] = Value::Null;
                row["expected_sold_qty"] = Value::Null;
            }
        }
        let canonical = shown.iter().filter(|r| r["record_only"].is_null());
        let mut link = link_buy(item, price, placed, canonical, coverage);
        let all = link_buy(item, price, placed, &shown, coverage);
        let mut write_detail = offer["shown_rec_id"].is_null();
        if let Some(keys) = raced {
            let replace = won_race(&link, &offer["rec_id"], &offer["forecast_json"], keys)?;
            write_detail = won_race(&all, &offer["shown_rec_id"], &offer["shown_json"], keys)?;
            if !replace && !write_detail {
                continue;
            }
            if !replace {
                for field in FORECAST.into_iter().chain(TEST) {
                    link[field] = offer[field].clone();
                }
            }
        } else if !offer["rec_id"].is_null() {
            let same_card = link["rec_id"] == offer["rec_id"];
            let same_sample = same_card
                && link["shown_ts"] == offer["shown_ts"]
                && !link["forecast_json"].is_null();
            for field in FORECAST {
                if !offer[field].is_null()
                    || !same_card
                    || (matches!(field, "expected_sold_qty" | "forecast_json") && !same_sample)
                {
                    link[field] = offer[field].clone();
                }
            }
            if !link["ml_model"].is_null() {
                for field in TEST {
                    link[field] = Value::Null;
                }
            }
        }
        if write_detail {
            let (id, detail) = shown_link(&all)?;
            link["shown_rec_id"] = id;
            link["shown_json"] = detail;
        } else {
            for field in DETAIL {
                link[field] = offer[field].clone();
            }
        }
        if fields.iter().any(|&k| link[k] != offer[k]) {
            let mut values = vec![Sql::Integer(offer.int("buy_offer_id"))];
            for &key in &fields {
                values.push(scalar(&link[key])?);
            }
            values.push(Sql::Integer(now));
            written += upsert.execute(params_from_iter(values))?;
        }
    }
    Ok(written)
}

fn won_race(seen: &Value, previous_id: &Value, previous: &Value, keys: &Keys) -> Result<bool> {
    let Some(key) = seen["rec_id"].as_i64().zip(seen["shown_ts"].as_i64()) else {
        return Ok(false);
    };
    if !keys.contains(&key) {
        return Ok(false);
    }
    if previous_id.is_null() {
        return Ok(true);
    }
    let Some(previous) = previous.as_str() else {
        return Ok(false);
    };
    let prior: Value = serde_json::from_str(previous)?;
    let Some(ms) = prior["recorded_at_ms"].as_i64() else {
        return Ok(false);
    };
    let sample: Value = serde_json::from_str(seen.text("forecast_json"))?;
    Ok(sample.int("recorded_at_ms") > ms)
}

fn shown_link(seen: &Value) -> Result<(Value, Value)> {
    if seen["status"] != "app" {
        return Ok((Value::Null, Value::Null));
    }
    let mut record = if let Some(sample) = seen["forecast_json"].as_str() {
        serde_json::from_str(sample)?
    } else {
        json!({"forecast_source":"uncaptured"})
    };
    for (key, source) in [
        ("mode", "mode"),
        ("shown_ts", "shown_ts"),
        ("bid", "rec_bid"),
        ("ask", "rec_ask"),
        ("qty", "rec_qty"),
    ] {
        record[key] = seen[source].clone();
    }
    Ok((seen["rec_id"].clone(), Value::String(compact(&record))))
}
