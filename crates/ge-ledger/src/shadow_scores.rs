//! Optional, display-only scores. Scoring failure must not block recording
//! the recommendation exactly as the player saw it.
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::LazyLock,
};

use ge_core::{
    model::{Bucket, Candidate},
    pynum::sum,
    shadow::{self, Scores, Tables},
};
use ge_store::{config::Config, quality, reference_data};
use rusqlite::Connection;
use serde_json::{Value, json};

use crate::{
    Result, fill_record, lead,
    panels::bucket,
    profit::ratio,
    wire::{Fields, many},
};

pub const PROFIT_HORIZON_S: i64 = 6 * 3600;
pub const MARK_MAX_AGE_S: i64 = 24 * 3600;
pub const FILL_HORIZON_S: i64 = 300;
pub const MIN_PER_THIRD: usize = 10;

pub fn load_tables(folder: Option<&Path>) -> Tables {
    let read = |filename: &str, embedded: &[u8]| -> Option<Value> {
        if let Some(dir) = folder {
            serde_json::from_slice(&std::fs::read(dir.join(filename)).ok()?).ok()
        } else {
            serde_json::from_slice(embedded).ok()
        }
    };
    let a8 = read(
        "ranker_points_a8.json",
        include_bytes!("../../../src/ge_advisor/data/shadow/ranker_points_a8.json"),
    )
    .and_then(|v| shadow::parse_points(&v).ok());
    let fill5 = read(
        "fill5_lr8.json",
        include_bytes!("../../../src/ge_advisor/data/shadow/fill5_lr8.json"),
    )
    .and_then(|v| shadow::parse_logistic(&v).ok());
    if a8.is_none() {
        tracing::warn!("unusable a8 shadow table");
    }
    if fill5.is_none() {
        tracing::warn!("unusable fill5 shadow table");
    }
    Tables { a8, fill5 }
}

pub fn default_tables() -> &'static Tables {
    static TABLES: LazyLock<Tables> = LazyLock::new(|| load_tables(None));
    &TABLES
}

type History = BTreeMap<i64, BTreeMap<i64, Bucket>>;
fn buckets(
    conn: &Connection,
    period: &str,
    ids: &BTreeSet<i64>,
    starts: &[i64],
    cfg: &Config,
) -> Result<History> {
    let lo = starts[0].max(cfg.model_epoch);
    let hi = starts[starts.len() - 1];
    let suspects = quality::suspect_buckets(conn, period, lo, hi + 1, cfg.suspect_share)?;
    let mut out: History = ids.iter().map(|&id| (id, BTreeMap::new())).collect();
    let mut query = conn.prepare_cached(&format!(
        "SELECT item_id,ts,avg_high,high_vol,avg_low,low_vol
        FROM bucket_{period} WHERE item_id IN (SELECT value FROM json_each(?))
          AND ts >= ? AND ts <= ?"
    ))?;
    let mut rows = query.query((serde_json::to_string(ids)?, lo, hi))?;
    while let Some(row) = rows.next()? {
        let bucket = bucket(row, 1)?;
        if !suspects.contains(&bucket.ts) {
            out.entry(row.get(0)?)
                .or_default()
                .insert(bucket.ts, bucket);
        }
    }
    Ok(out)
}

fn score(
    conn: &Connection,
    rows: &[Candidate],
    now: i64,
    mode: &str,
    cfg: &Config,
    tables: &Tables,
) -> Result<BTreeMap<i64, Scores>> {
    if tables.a8.is_none() && tables.fill5.is_none() {
        return Ok(BTreeMap::new());
    }
    let mode = if mode == "overnight" {
        "overnight"
    } else {
        "flip_now"
    };
    let shown = rows
        .iter()
        .filter(|r| r.passed && r.bid.is_some_and(|bid| bid > 0));
    let ids: BTreeSet<_> = shown.clone().map(|r| r.item_id).collect();
    if ids.is_empty() {
        return Ok(BTreeMap::new());
    }
    let five = buckets(conn, "5m", &ids, &shadow::five_starts(now), cfg)?;
    let hours = buckets(conn, "1h", &ids, &shadow::hour_starts(now), cfg)?;
    Ok(shown
        .map(|r| {
            let id = r.item_id;
            (
                id,
                shadow::row_scores(
                    tables,
                    now,
                    &five[&id],
                    &hours[&id],
                    mode,
                    r.bid.unwrap(),
                    &r.numbers,
                ),
            )
        })
        .collect())
}

pub fn score_rows_with_tables(
    conn: &Connection,
    rows: &[Candidate],
    now: i64,
    mode: &str,
    cfg: &Config,
    tables: &Tables,
) -> BTreeMap<i64, Scores> {
    score(conn, rows, now, mode, cfg, tables).unwrap_or_else(|_| {
        tracing::warn!("shadow scoring failed, recording without scores");
        BTreeMap::new()
    })
}

pub fn score_rows(
    conn: &Connection,
    rows: &[Candidate],
    now: i64,
    mode: &str,
    cfg: &Config,
) -> BTreeMap<i64, Scores> {
    score_rows_with_tables(conn, rows, now, mode, cfg, default_tables())
}

pub fn realised(
    conn: &Connection,
    pick: &Value,
    end: i64,
    through: Option<i64>,
    exempt: bool,
) -> Result<Option<i64>> {
    let Some(through) = through.filter(|&t| end <= t) else {
        return Ok(None);
    };
    lead::window_profit(
        conn,
        pick,
        end,
        through,
        exempt,
        Some((end - MARK_MAX_AGE_S, end - shadow::FIVE_KNOWN_S)),
    )
}

fn thirds<T: PartialOrd, U>(pairs: &mut [(T, U)]) -> [&[(T, U)]; 3] {
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let k = pairs.len() / 3;
    [&pairs[..k], &pairs[k..2 * k], &pairs[2 * k..]]
}

pub fn panel(conn: &Connection, now: i64) -> Result<Value> {
    let exempt = reference_data::load_tax_exempt();
    let through = fill_record::observed_until(conn, now)?;
    let picks = many(
        conn,
        "SELECT o.offer_id,o.item_id,o.placed_ts,o.ended,o.ended_ts,o.cleared_ts,o.unobserved,
               l.shadow_a8,l.shadow_fill5,
               (SELECT min(f.ts) FROM event_fills f
                WHERE f.offer_id=o.offer_id AND f.basis='exact') AS first_fill
        FROM event_offer_links l JOIN event_offers o USING (offer_id)
        WHERE l.status='app' AND o.side='buy' AND o.placed_ts IS NOT NULL
          AND o.placed_ts<=? AND (l.shadow_a8 IS NOT NULL OR l.shadow_fill5 IS NOT NULL)",
        [now],
    )?;
    let (mut profit, mut waits) = (vec![], vec![]);
    let (mut a8, mut fill) = (0, 0);
    let ends = if let Some(t) = through
        && picks.iter().any(|r| !r["shadow_fill5"].is_null())
    {
        fill_record::session_ends(conn, t)?
    } else {
        vec![]
    };
    for p in &picks {
        let placed = p.int("placed_ts");
        if let Some(score) = p["shadow_a8"].as_i64() {
            a8 += 1;
            if let Some(gp) = realised(
                conn,
                p,
                placed + PROFIT_HORIZON_S,
                through,
                exempt.contains(&p.int("item_id")),
            )? {
                profit.push((score, gp));
            }
        }
        let Some(score) = p["shadow_fill5"].as_f64() else {
            continue;
        };
        fill += 1;
        let Some(t) = through.filter(|&t| placed <= t) else {
            continue;
        };
        let cancelled = p["ended_ts"].as_i64().filter(|_| p["ended"] == "cancelled");
        let stop = fill_record::clock_stop(placed, &ends, t, p["cleared_ts"].as_i64(), cancelled);
        let first = p["first_fill"].as_i64().filter(|&ts| ts <= stop);
        waits.push((score, (first.unwrap_or(stop) - placed, first.is_some())));
    }
    let minimum = 3 * MIN_PER_THIRD;
    let a8_thirds = (profit.len() >= minimum).then(|| {
        thirds(&mut profit).map(|g| {
            json!({
                "n":g.len(),
                "score":ratio(g.iter().map(|r|i128::from(r.0)).sum(),g.len() as i128),
                "realised":ratio(g.iter().map(|r|i128::from(r.1)).sum(),g.len() as i128)
            })
        })
    });
    let fill_thirds = (waits.len() >= minimum).then(|| {
        thirds(&mut waits).map(|g| {
            json!({
                "n":g.len(),"predicted":sum(g.iter().map(|r|r.0))/g.len() as f64,
                "observed":fill_record::kaplan_meier(g.iter().map(|r|r.1),FILL_HORIZON_S)
            })
        })
    });
    Ok(
        json!({"a8":{"scored":a8,"known":profit.len(),"thirds":a8_thirds},
        "fill5":{"scored":fill,"known":waits.len(),"thirds":fill_thirds},"min_known":minimum}),
    )
}
