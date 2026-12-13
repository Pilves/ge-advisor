//! The first exposure freezes the shown card and shadow scores. Each sampled
//! impression also freezes its own forecast and the actual post-send time.
use std::collections::{BTreeMap, BTreeSet};

use ge_core::{
    model::{Candidate, Numbers},
    pynum::round_ndigits,
    shadow::Scores,
};
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::{
    Error, Result,
    offer_ledger::{
        EXPOSURE_INTERVAL_S, EXPOSURE_TIME_MS, LINKED_RETENTION_S, RECOMMENDATION_RETENTION_S,
        SHOWN_STARTED_KEY,
    },
    wire::{Fields, compact, one},
};

pub const SHOWN_NUMBERS: &[&str] = &[
    "expected_bought_qty",
    "E_buy",
    "E_sell",
    "buy_time_h",
    "sell_time_h",
    "cycle_h",
    "touch_rate_buy",
    "touch_rate_sell",
    "tod_ratio",
    "xvol_buy",
    "xvol_sell",
    "buy_end_at",
    "sell_start_at",
    "sell_end_at",
    "horizon_h",
    "reaction_minutes",
    "rank_ep",
    "rank_per_hold_h",
    "session_profit",
    "quantity_bound",
    "cash_per_slot",
    "score",
    "fill_frequency",
    "nights_used",
    "horizon_limit_qty",
    "depth",
    "record",
    "recovered",
    "at_ask_units",
    "day_low",
    "day_high",
    "far_under_week",
];

fn shown_json(numbers: &Numbers) -> Option<Value> {
    let shown = numbers.get("shown")?.as_object()?;
    let mut record = json!({});
    for (key, value) in shown.iter().map(|(k, v)| (k.as_str(), v)).chain(
        SHOWN_NUMBERS
            .iter()
            .map(|&k| (k, numbers.get(k).unwrap_or(&Value::Null))),
    ) {
        if value.is_f64() {
            // Six significant figures per Python's .6g, then stored as a float.
            let rounded = format!("{:.5e}", value.as_f64()?).parse::<f64>().ok()?;
            if rounded.is_finite() {
                record[key] = rounded.into();
            }
        } else if value.is_number()
            || value.is_boolean()
            || value.is_string()
            || (value.is_null() && shown.contains_key(key))
        {
            record[key] = value.clone();
        }
    }
    Some(record)
}

/// Call inside the same transaction as the subsequent sampled buy
/// reconciliation. The return set includes only newly inserted samples.
#[allow(clippy::too_many_arguments)]
pub fn persist_recommendations(
    conn: &Connection,
    candidates: &[Candidate],
    now: i64,
    mode: &str,
    window_end_ts: Option<i64>,
    shadow: Option<&BTreeMap<i64, Scores>>,
    computed_at: Option<i64>,
    recorded_at_ms: Option<i64>,
) -> Result<BTreeSet<(i64, i64)>> {
    let mut inserted = BTreeSet::new();
    let mode = if mode == "overnight" {
        "overnight"
    } else {
        "flip_now"
    };
    let overnight_sample = recorded_at_ms.filter(|_| mode == "overnight");
    for candidate in candidates {
        let (Some(bid), Some(ask)) = (candidate.bid, candidate.ask) else {
            continue;
        };
        if !candidate.passed || candidate.qty <= 0 {
            continue;
        }
        let numbers = &candidate.numbers;
        let Some(capture) = numbers
            .get("capture")
            .and_then(Value::as_f64)
            .filter(|v| (0.0..=1.0).contains(v))
        else {
            continue;
        };
        let int = |k: &str| numbers.get(k).and_then(Value::as_i64);
        let text = |k: &str| numbers.get(k).and_then(Value::as_str);
        let tier = int("liquidity_tier").filter(|v| (1..=4).contains(v));
        let limit = int("buy_limit").filter(|&v| v >= 0);
        let remaining = int("limit_remaining").filter(|&v| v >= 0);
        let sold = numbers
            .get("expected_completed_qty")
            .and_then(Value::as_f64)
            .filter(|&v| v >= 0.);
        let item = candidate.item_id;
        let mut identity = vec![
            json!(mode),
            json!(item),
            json!(bid),
            json!(ask),
            json!(candidate.qty),
            json!(tier),
            json!(round_ndigits(capture, 8)),
        ];
        let (arm, reference) = text("bid_arm")
            .zip(numbers.get("bid_ref").and_then(Value::as_f64))
            .unzip();
        if let Some(arm) = arm {
            identity.push(json!(arm));
        }
        let model = text("ml_model").filter(|s| !s.is_empty());
        if let Some(model) = model {
            identity.push(json!(["ml", model]));
        }
        let record_only = numbers.get("record_only") == Some(&Value::Bool(true));
        let shown = numbers.get("shown").unwrap_or(&Value::Null);
        if record_only {
            let panel = shown.get("panel").ok_or(Error::Corrupt(
                "missing panel on record-only recommendation",
            ))?;
            identity.push(json!(["shown", panel]));
        }
        let mut fingerprint = format!("{:x}", Sha256::digest(compact(&Value::Array(identity))));
        let sell_hour = shown["plan_sell_hour"].as_i64();
        let latest = if let Some(sent) = overnight_sample {
            one(
                conn,
                &format!(
                    "SELECT e.shown_ts,e.window_end_ts,e.buy_limit,e.remaining_limit,
                        e.forecast_json ->> '$.plan_sell_hour' AS sell_hour
                    FROM screener_recommendations r JOIN recommendation_exposures e USING (rec_id)
                    WHERE r.fingerprint GLOB ? AND e.shown_ts BETWEEN ? AND ?
                      AND {EXPOSURE_TIME_MS} <= ?
                    ORDER BY {EXPOSURE_TIME_MS} DESC,e.id DESC LIMIT 1"
                ),
                (
                    format!("{fingerprint}*"),
                    now - EXPOSURE_INTERVAL_S,
                    sent.div_euclid(1000),
                    sent,
                ),
            )?
        } else {
            one(
                conn,
                "SELECT e.shown_ts,e.window_end_ts,e.buy_limit,e.remaining_limit,NULL AS sell_hour
                   FROM screener_recommendations r JOIN recommendation_exposures e USING (rec_id)
                   WHERE r.fingerprint=? ORDER BY e.shown_ts DESC LIMIT 1",
                [&fingerprint],
            )?
        };
        if latest.as_ref().is_some_and(|row| {
            (0..EXPOSURE_INTERVAL_S).contains(&(now - row.int("shown_ts")))
                && sell_hour == row["sell_hour"].as_i64()
                && window_end_ts == row["window_end_ts"].as_i64()
                && limit == row["buy_limit"].as_i64()
                && remaining == row["remaining_limit"].as_i64()
        }) {
            continue;
        }
        if let Some(sent) = overnight_sample {
            // Keep both same-second samples if two tabs switched sale windows.
            let occupied: Option<Option<i64>> = conn
                .query_row(
                    "SELECT e.forecast_json ->> '$.plan_sell_hour' AS sell_hour
                   FROM screener_recommendations r JOIN recommendation_exposures e USING (rec_id)
                   WHERE r.fingerprint=? AND e.shown_ts=?",
                    (&fingerprint, now),
                    |r| r.get(0),
                )
                .optional()?;
            if occupied.is_some_and(|hour| {
                hour != sell_hour
                    || latest
                        .as_ref()
                        .is_some_and(|row| row["sell_hour"].as_i64() != sell_hour)
            }) {
                let hour = sell_hour
                    .map(|h| h.to_string())
                    .unwrap_or_else(|| "None".into());
                fingerprint.push_str(&format!(":{sent}:{hour}"));
            }
        }
        let shown = shown_json(numbers);
        let shown_text = shown.as_ref().map(compact);
        let sample = recorded_at_ms.map(|sent| {
            let mut sample = shown.unwrap_or_else(|| json!({}));
            sample["computed_at"] = json!(computed_at);
            sample["recorded_at_ms"] = json!(sent);
            sample["expected_sold_qty"] = json!(sold);
            compact(&sample)
        });
        let scores = shadow
            .and_then(|table| table.get(&item))
            .filter(|_| !record_only);
        let rec_id: i64 = conn
            .prepare_cached(
                "
            INSERT INTO screener_recommendations
                (fingerprint, mode, item_id, rec_buy_price, rec_sell_price, rec_qty,
                 liquidity_tier, created_ts, last_seen_ts, window_end_ts,
                 assumed_capture_rate, buy_limit, remaining_limit, expected_sold_qty,
                 bid_arm, bid_ref, shadow_a8, shadow_a8_version, shadow_fill5,
                 shadow_fill5_version, ml_model, shown_json, record_only)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(fingerprint) DO UPDATE SET
                last_seen_ts=max(last_seen_ts,excluded.last_seen_ts),
                window_end_ts=excluded.window_end_ts,
                expected_sold_qty=coalesce(excluded.expected_sold_qty,expected_sold_qty)
            RETURNING rec_id",
            )?
            .query_row(
                params![
                    fingerprint,
                    mode,
                    item,
                    bid,
                    ask,
                    candidate.qty,
                    tier,
                    now,
                    now,
                    window_end_ts,
                    capture,
                    limit,
                    remaining,
                    sold,
                    arm,
                    reference,
                    scores.and_then(|s| s.a8),
                    scores.and_then(|s| s.a8_version.as_deref()),
                    scores.and_then(|s| s.fill5),
                    scores.and_then(|s| s.fill5_version.as_deref()),
                    model,
                    shown_text,
                    record_only.then_some(1)
                ],
                |r| r.get(0),
            )?;
        let written = conn
            .prepare_cached(
                "INSERT OR IGNORE INTO recommendation_exposures
                (rec_id, shown_ts, window_end_ts, buy_limit, remaining_limit, forecast_json)
            VALUES (?, ?, ?, ?, ?, ?)",
            )?
            .execute((rec_id, now, window_end_ts, limit, remaining, &sample))?;
        if written != 0 && sample.is_some() {
            inserted.insert((item, rec_id));
        }
    }
    prune(
        conn,
        now - RECOMMENDATION_RETENTION_S,
        now - LINKED_RETENTION_S,
    )?;
    Ok(inserted)
}

pub fn mark_shown_started(conn: &Connection, now: i64) -> Result<()> {
    conn.execute(
        "INSERT OR IGNORE INTO settings (key,value_json) VALUES (?,?)",
        (SHOWN_STARTED_KEY, now.to_string()),
    )?;
    Ok(())
}

fn prune(conn: &Connection, cutoff: i64, linked_cutoff: i64) -> Result<()> {
    const LINKED: &str =
        "SELECT recommendation_id FROM offer_lifecycles WHERE recommendation_id IS NOT NULL";
    const BOUGHT: &str = "SELECT rec_id FROM event_offer_links WHERE rec_id IS NOT NULL
        UNION SELECT shown_rec_id FROM event_offer_links WHERE shown_rec_id IS NOT NULL";
    conn.prepare_cached(&format!(
        "DELETE FROM recommendation_exposures
        WHERE shown_ts < ? AND rec_id NOT IN ({LINKED})
          AND (shown_ts < ? OR rec_id NOT IN ({BOUGHT}))"
    ))?
    .execute((cutoff, linked_cutoff))?;
    conn.prepare_cached(&format!(
        "DELETE FROM screener_recommendations
        WHERE last_seen_ts < ? AND rec_id NOT IN ({LINKED})
          AND (last_seen_ts < ? OR rec_id NOT IN ({BOUGHT}))
          AND NOT EXISTS (
              SELECT 1 FROM recommendation_exposures e
              WHERE e.rec_id = screener_recommendations.rec_id)"
    ))?
    .execute((cutoff, linked_cutoff))?;
    Ok(())
}
