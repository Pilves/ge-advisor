//! Empirical chance of a first fill. Offer clocks stop at cancellation,
//! clearing or the end of the session. A same-time fill counts before censoring.
use std::{collections::BTreeMap, sync::Mutex};

use ge_core::{
    features::{BUCKET_5M, BUCKETS_PER_HOUR, HOUR},
    fill::{TOUCH_CAPTURE, touch_volume},
    max_order::BETA,
};
use ge_store::config::Config;
use rusqlite::{Connection, OptionalExtension};
use serde::Serialize;
use serde_json::{Value, json};

use crate::{
    Result,
    panels::{Cached, Scope, bucket, scope},
    profit,
};

pub const HORIZON_S: i64 = 300;
pub const MIN_OFFERS: usize = 20;
pub const DIP_CAPTURE: f64 = TOUCH_CAPTURE[1];
pub const DIP_WINDOW_S: i64 = HOUR;
pub const SETTLED_S: i64 = 3 * BUCKET_5M;
pub const THIRDS: [&str; 3] = ["fastest", "middle", "slowest"];

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Offer {
    pub side: String,
    pub placed: i64,
    pub first: Option<i64>,
    pub stop: i64,
    pub pace_h: f64,
    pub dip: bool,
}

pub fn pace_h(qty: i64, touch_units: f64, buckets: i64) -> f64 {
    let per_hour = if buckets != 0 {
        touch_units * BUCKETS_PER_HOUR as f64 / buckets as f64
    } else {
        0.
    };
    if per_hour > 0. {
        qty as f64 / (BETA * per_hour)
    } else {
        f64::INFINITY
    }
}

pub fn is_dip(touch_units: f64, side_units: f64) -> bool {
    side_units > 0. && touch_units <= DIP_CAPTURE * side_units
}

pub fn kaplan_meier(pairs: impl IntoIterator<Item = (i64, bool)>, t: i64) -> f64 {
    let mut pairs: Vec<_> = pairs.into_iter().collect();
    pairs.sort_by_key(|&(at, seen)| (at, !seen));
    let n = pairs.len();
    let mut survival = 1.;
    for (index, (at, seen)) in pairs.into_iter().enumerate() {
        if at > t {
            break;
        }
        if seen {
            survival *= 1. - 1. / (n - index) as f64;
        }
    }
    1. - survival
}

pub(crate) fn median_seconds(mut times: Vec<i64>) -> Value {
    if times.is_empty() {
        return Value::Null;
    }
    times.sort();
    let k = times.len() / 2;
    if times.len() % 2 == 1 {
        json!(times[k])
    } else {
        json!(profit::ratio(
            i128::from(times[k - 1]) + i128::from(times[k]),
            2
        ))
    }
}

fn cell(offers: &[&Offer]) -> Value {
    let pairs = offers
        .iter()
        .map(|o| (o.first.unwrap_or(o.stop) - o.placed, o.first.is_some()));
    let median = median_seconds(
        offers
            .iter()
            .filter_map(|o| Some(o.first? - o.placed))
            .collect(),
    );
    json!({"n":offers.len(),"p":kaplan_meier(pairs,HORIZON_S),"median_first_s":median})
}
fn third(pace: f64, cuts: [f64; 2]) -> usize {
    if pace < cuts[0] {
        0
    } else if pace >= cuts[1] {
        2
    } else {
        1
    }
}

pub fn summary(offers: &[Offer]) -> Value {
    let mut out = json!({});
    for side in ["buy", "sell"] {
        let mut mine: Vec<_> = offers.iter().filter(|o| o.side == side).collect();
        mine.sort_by(|a, b| a.pace_h.total_cmp(&b.pace_h));
        let mut entry = json!({"all":cell(&mine),"cuts":null,"thirds":null});
        if mine.len() >= 3 * MIN_OFFERS {
            let k = mine.len() / 3;
            let cuts = [mine[k].pace_h, mine[2 * k].pace_h];
            let mut groups: [Vec<&Offer>; 3] = Default::default();
            for &o in &mine {
                groups[third(o.pace_h, cuts)].push(o);
            }
            // JSON encodes an infinite cut as null. leg restores it.
            entry["cuts"] = json!(cuts);
            entry["thirds"] = json!(groups.map(|g| cell(&g)));
        }
        if side == "buy" {
            let dips: Vec<_> = mine.iter().filter(|o| o.dip).collect();
            let unfilled = dips
                .iter()
                .filter(|o| o.first.is_none())
                .map(|o| o.stop - o.placed)
                .collect();
            let filled = dips
                .iter()
                .filter(|o| o.first.is_some_and(|t| t - o.placed <= DIP_WINDOW_S))
                .count();
            entry["dip"] =
                json!({"n":dips.len(),"filled":filled,"median_open_s":median_seconds(unfilled)});
        }
        out[side] = entry;
    }
    out
}

pub fn leg(record: &Value, side: &str, pace: f64) -> Option<Value> {
    let entry = record.get(side)?;
    let choose = |cell: &Value, group: &str| {
        if cell.get("n")?.as_u64()? < MIN_OFFERS as u64 {
            return None;
        }
        let mut row = cell.clone();
        row["group"] = json!(group);
        Some(row)
    };
    if entry["thirds"].is_array() {
        let cuts = [0, 1].map(|i: usize| entry["cuts"][i].as_f64().unwrap_or(f64::INFINITY));
        let index = third(pace, cuts);
        if let Some(row) = choose(&entry["thirds"][index], THIRDS[index]) {
            return Some(row);
        }
    }
    choose(&entry["all"], "all")
}

fn pace(
    conn: &Connection,
    side: &str,
    item: i64,
    price: i64,
    qty: i64,
    placed: i64,
) -> Result<Option<(f64, bool)>> {
    let last = placed.div_euclid(BUCKET_5M) * BUCKET_5M - BUCKET_5M;
    let recent = conn
        .prepare_cached(
            "SELECT ts,avg_high,high_vol,avg_low,low_vol FROM bucket_5m
        WHERE item_id=? AND ts BETWEEN ? AND ? AND ts % ? = 0 ORDER BY ts",
        )?
        .query_map(
            [
                item,
                last - (BUCKETS_PER_HOUR - 1) * BUCKET_5M,
                last,
                BUCKET_5M,
            ],
            |r| bucket(r, 0),
        )?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    if recent.is_empty() {
        return Ok(None);
    }
    let (units, dip) = if side == "buy" {
        let units = touch_volume(&recent, price, 1 << 31).0;
        (units, is_dip(units, recent.iter().map(|b| b.low_vol).sum()))
    } else {
        (touch_volume(&recent, 1, price).1, false)
    };
    Ok(Some((pace_h(qty, units, BUCKETS_PER_HOUR), dip)))
}

pub fn observed_until(conn: &Connection, now: i64) -> Result<Option<i64>> {
    Ok(conn
        .query_row(
            "SELECT covered_to FROM ge_bridge_event_cursor WHERE id=1",
            [],
            |r| r.get::<_, Option<i64>>(0),
        )
        .optional()?
        .flatten()
        .map(|t| now.min(t)))
}

pub fn session_ends(conn: &Connection, now: i64) -> Result<Vec<i64>> {
    let marks = conn
        .prepare_cached(
            "SELECT t_ms/1000,type,(SELECT max(p.t_ms)/1000 FROM ge_bridge_events p
        WHERE p.t_ms<e.t_ms) FROM ge_bridge_events e
        WHERE type IN ('start','login','logout') AND t_ms<? ORDER BY t_ms,event_id",
        )?
        .query_map([(now + 1) * 1000], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut ends: Vec<i64> = profit::logged_in(marks, now)
        .into_iter()
        .map(|(_, b)| b)
        .collect();
    ends.sort();
    Ok(ends)
}

pub fn clock_stop(
    placed: i64,
    ends: &[i64],
    now: i64,
    cleared: Option<i64>,
    cancelled: Option<i64>,
) -> i64 {
    let logout = ends
        .get(ends.partition_point(|&t| t < placed))
        .copied()
        .unwrap_or(now);
    now.min(logout)
        .min(cleared.unwrap_or(now))
        .min(cancelled.unwrap_or(now))
        .max(placed)
}

type PaceKey = (i64, i64, bool, i64, i64, i64);
type Paces = BTreeMap<PaceKey, Option<(f64, bool)>>;

pub fn offers(conn: &Connection, now: i64, cfg: &Config) -> Result<Vec<Offer>> {
    static PACES: Mutex<Option<(Scope, Paces)>> = Mutex::new(None);
    let Some(through) = observed_until(conn, now)? else {
        return Ok(vec![]);
    };
    let ends = session_ends(conn, through)?;
    let firsts = conn
        .prepare_cached(
            "SELECT offer_id,min(ts) FROM event_fills WHERE basis='exact' GROUP BY offer_id",
        )?
        .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)))?
        .collect::<rusqlite::Result<BTreeMap<_, _>>>()?;
    let account = scope(conn, cfg)?;
    let mut paces = PACES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .filter(|(old, _)| Some(old) == account.as_ref())
        .map(|(_, p)| p.clone())
        .unwrap_or_default();
    let mut query = conn.prepare_cached(
        "SELECT offer_id,side,item_id,price,total,placed_ts,ended,ended_ts,cleared_ts
        FROM event_offers WHERE placed_ts IS NOT NULL AND opening=0 AND placed_ts<=?
        ORDER BY placed_ts,offer_id",
    )?;
    let mut rows = query.query([through])?;
    let mut result = vec![];
    while let Some(row) = rows.next()? {
        let id = row.get(0)?;
        let side = row.get::<_, String>(1)?;
        let (item, price, qty, placed) = (row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?);
        let key = (id, placed, side == "buy", item, price, qty);
        let paced = if let Some(value) = paces.get(&key) {
            *value
        } else {
            let value = pace(conn, &side, item, price, qty, placed)?;
            if now - placed >= SETTLED_S {
                paces.insert(key, value);
            }
            value
        };
        let Some((pace_h, dip)) = paced else { continue };
        let cancelled = if row.get::<_, Option<String>>(6)?.as_deref() == Some("cancelled") {
            row.get(7)?
        } else {
            None
        };
        let stop = clock_stop(placed, &ends, through, row.get(8)?, cancelled);
        let first = firsts.get(&id).copied().filter(|&t| t <= stop);
        result.push(Offer {
            side,
            placed,
            first,
            stop,
            pace_h,
            dip,
        });
    }
    if let Some(account) = account {
        *PACES.lock().unwrap_or_else(|e| e.into_inner()) = Some((account, paces));
    }
    Ok(result)
}

pub fn load(conn: &Connection, now: i64, cfg: &Config) -> Result<Value> {
    static CACHE: Cached<i64> = Cached::new();
    CACHE.get(conn, cfg, now.div_euclid(60), || {
        Ok(summary(&offers(conn, now, cfg)?))
    })
}
