//! Bid placement experiment. Only buys linked to the exact shown arm
//! count. Results are descriptive and never change the placement policy.
use std::collections::BTreeMap;

use ge_core::{
    features::{BUCKET_5M, HOUR},
    model::Bucket,
    placement::{ARMS, HORIZON_S},
    pynum::round,
};
use ge_store::{config::Config, reference_data};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    Error, Result, fill_record, lead,
    panels::{Cached, bucket},
    profit::checked,
    wire::{Fields, exists, one, setting},
};

mod bootstrap;
mod outcomes;
pub use outcomes::outcomes;

pub const TARGET: usize = 150;
pub const MAX_DAYS: i64 = 14;
pub const TIER_EDGE: i64 = 1_000;
pub const TIERS: [&str; 2] = ["under_1k", "over_1k"];
pub const FIRST_S: [i64; 2] = [300, HORIZON_S];
pub const SHARE_S: [i64; 2] = [HORIZON_S, HOUR];
pub const PROFIT_HORIZON_S: i64 = 6 * HOUR;
pub const MARKOUT_S: [i64; 2] = [HORIZON_S, HOUR];
pub const BOOTSTRAP: usize = 400;
pub const SEED: u32 = 20261118;
pub const STARTED_KEY: &str = "bid_experiment.started";
pub const METRICS: [(&str, &str, &str); 12] = [
    ("first_5", "First fill ≤ 5 min", "share"),
    ("first_15", "First fill ≤ 15 min", "share"),
    ("share_15", "Fill share observed by 15 min", "share"),
    ("share_60", "Fill share observed by 60 min", "share"),
    ("improve_gp", "Under the +1 gp bid, gp/unit", "gp"),
    ("improve_bp", "Under the +1 gp bid, bp", "bp"),
    ("mark_15_gp", "Edge at 15 min, gp/unit", "gp"),
    ("mark_15_bp", "Edge at 15 min, bp", "bp"),
    ("mark_60_gp", "Edge at 60 min, gp/unit", "gp"),
    ("mark_60_bp", "Edge at 60 min, bp", "bp"),
    ("gp_per_order_6h", "Realised at 6 h, gp/placed order", "gp"),
    ("realised_gp", "Realised, gp/unit sold", "gp"),
];
pub const LABELS: [&str; 3] = ["+1 gp", "Join", "25 bp under"];
pub const TIER_LABELS: [&str; 2] = ["Under 1,000 gp", "1,000 gp and over"];

pub fn template_context() -> Value {
    json!({"LABELS":ARMS.into_iter().zip(LABELS).collect::<BTreeMap<_,_>>(),
        "TIER_LABELS":TIERS.into_iter().zip(TIER_LABELS).collect::<BTreeMap<_,_>>(),
        "MAX_DAYS":MAX_DAYS,"TIERS":TIERS,"TARGET":TARGET,"METRICS":METRICS})
}

pub fn tier(reference: f64) -> &'static str {
    TIERS[usize::from(round(reference) >= TIER_EDGE)]
}
pub fn started(conn: &Connection) -> Result<Option<i64>> {
    Ok(setting(conn, STARTED_KEY)?.and_then(|v| v.as_i64()))
}

pub fn mark_started(conn: &Connection, now: i64) -> Result<()> {
    conn.execute(
        "INSERT OR IGNORE INTO settings (key,value_json) VALUES (?,?)",
        (STARTED_KEY, now.to_string()),
    )?;
    Ok(())
}

pub type Counts = BTreeMap<&'static str, BTreeMap<&'static str, usize>>;
pub fn counts(conn: &Connection) -> Result<Counts> {
    let mut counts: Counts = TIERS
        .into_iter()
        .map(|t| (t, ARMS.into_iter().map(|a| (a, 0)).collect()))
        .collect();
    let mut query =
        conn.prepare_cached("SELECT bid_arm,bid_ref FROM event_offer_links WHERE bid_test=1")?;
    let mut rows = query.query([])?;
    while let Some(row) = rows.next()? {
        let arm = row.get::<_, String>(0)?;
        let t = tier(row.get(1)?);
        *counts
            .get_mut(t)
            .and_then(|c| c.get_mut(arm.as_str()))
            .ok_or(Error::Corrupt("unknown bid arm"))? += 1;
    }
    Ok(counts)
}

pub fn stop_reason(n: &Counts, start: Option<i64>, now: i64) -> Option<&'static str> {
    if start.is_some_and(|s| now >= s + MAX_DAYS * 86_400) {
        return Some("days");
    }
    if TIERS.iter().all(|t| {
        ARMS.iter().all(|a| {
            n.get(t)
                .and_then(|c| c.get(a))
                .is_some_and(|&n| n >= TARGET)
        })
    }) {
        return Some("target");
    }
    None
}

pub fn status(conn: &Connection, now: i64, on: bool) -> Result<Value> {
    let start = started(conn)?;
    let n = counts(conn)?;
    let stopped = stop_reason(&n, start, now);
    Ok(
        json!({"on":on,"started":start,"counts":n,"total":n.values().flat_map(|group|group.values()).sum::<usize>(),
        "target_total":TARGET*TIERS.len()*ARMS.len(),"stopped":stopped,"assigning":on&&stopped.is_none(),
        "day":start.map(|s|MAX_DAYS.min((now-s).div_euclid(86400)+1)),"ends":start.map(|s|s+MAX_DAYS*86400)}),
    )
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Buy {
    pub offer_id: i64,
    pub item_id: i64,
    pub arm: String,
    #[serde(rename = "ref")]
    pub reference: f64,
    pub total: i64,
    pub placed: i64,
    pub stop: i64,
    pub fills: Vec<(i64, i64, Option<i64>)>,
    pub priced: (i64, i64),
    pub sold: (i64, i64),
    pub exempt: bool,
    pub realised_6h: Option<i64>,
}

impl Buy {
    pub fn control(&self) -> i64 {
        round(self.reference) + 1
    }
}

fn realised_by(conn: &Connection, offer_id: i64, end: i64, through: i64) -> Result<Option<i64>> {
    if end > through
        || exists(
            conn,
            "SELECT 1 FROM event_decant_lots WHERE buy_offer_id=? AND ts<=? LIMIT 1",
            [offer_id, end],
        )?
    {
        return Ok(None);
    }
    let mut query = conn.prepare_cached(
        "SELECT t.sold_ts,t.profit_gp,f.basis,f.low_ts,s.placed_ts FROM event_trips t
        JOIN event_fills f ON f.fill_id=t.sell_fill_id
        JOIN event_fills b ON b.fill_id=t.lot_id AND b.offer_id=t.buy_offer_id
        JOIN event_offers s ON s.offer_id=t.sell_offer_id
        WHERE t.buy_offer_id=? AND t.sold_ts<=?",
    )?;
    let mut rows = query.query([offer_id, through])?;
    let mut profit = 0i128;
    while let Some(row) = rows.next()? {
        if row.get::<_, i64>(0)? <= end {
            let Some(gp) = row.get::<_, Option<i64>>(1)? else {
                return Ok(None);
            };
            profit += i128::from(gp);
        } else if row.get::<_, String>(2)? != "exact"
            && row.get::<_, Option<i64>>(3)?.is_none_or(|t| t < end)
            && row.get::<_, Option<i64>>(4)?.is_none_or(|t| t <= end)
        {
            return Ok(None);
        }
    }
    Ok(Some(checked(profit)?))
}

pub fn load_buys(
    conn: &Connection,
    now: i64,
    picks: impl IntoIterator<Item = (i64, String, f64)>,
) -> Result<Vec<Buy>> {
    let exempt = reference_data::load_tax_exempt();
    let Some(through) = fill_record::observed_until(conn, now)? else {
        return Ok(vec![]);
    };
    let ends = fill_record::session_ends(conn, through)?;
    let mut buys = vec![];
    let mut fills = conn.prepare_cached(
        "SELECT ts,qty,gp,gp_known,basis FROM event_fills WHERE offer_id=?
        AND ts<=? ORDER BY ts,fill_id",
    )?;
    for (offer_id, arm, reference) in picks {
        let Some(o) = one(
            conn,
            "SELECT item_id,total,placed_ts,ended,ended_ts,cleared_ts,unobserved
            FROM event_offers WHERE offer_id=? AND side='buy'
            AND placed_ts IS NOT NULL AND placed_ts<=?",
            [offer_id, through],
        )?
        else {
            continue;
        };
        let placed = o.int("placed_ts");
        let cancelled = o["ended_ts"].as_i64().filter(|_| o["ended"] == "cancelled");
        let stop =
            fill_record::clock_stop(placed, &ends, through, o["cleared_ts"].as_i64(), cancelled);
        let mut rows = fills.query([offer_id, through])?;
        let (mut units, mut paid) = (0i128, 0i128);
        let mut seen = vec![];
        while let Some(f) = rows.next()? {
            let ts = f.get(0)?;
            let qty = f.get::<_, i64>(1)?;
            let gp = if f.get::<_, bool>(3)? {
                let gp = f.get::<_, i64>(2)?;
                units += i128::from(qty);
                paid += i128::from(gp);
                Some(gp)
            } else {
                None
            };
            if ts <= stop && f.get::<_, String>(4)? == "exact" {
                seen.push((ts, qty, gp));
            }
        }
        let item_id = o.int("item_id");
        buys.push(Buy {
            offer_id,
            item_id,
            arm,
            reference,
            total: o.int("total"),
            placed,
            stop,
            fills: seen,
            priced: (checked(units)?, checked(paid)?),
            sold: lead::original_lot_sales(conn, offer_id, through)?,
            exempt: exempt.contains(&item_id),
            realised_6h: if o.yes("unobserved") {
                None
            } else {
                realised_by(conn, offer_id, placed + PROFIT_HORIZON_S, through)?
            },
        });
    }
    Ok(buys)
}

pub fn market(conn: &Connection, buys: &[Buy], now: i64) -> Result<BTreeMap<i64, Vec<Bucket>>> {
    let mut since = BTreeMap::new();
    for b in buys {
        let first = since.entry(b.item_id).or_insert(b.placed);
        *first = (*first).min(b.placed);
    }
    let mut query = conn.prepare_cached(
        "SELECT ts,avg_high,high_vol,avg_low,low_vol FROM bucket_5m
        WHERE item_id=? AND ts>=? AND ts<=? ORDER BY ts",
    )?;
    let mut result = BTreeMap::new();
    for (item, start) in since {
        let series = query
            .query_map([item, start - HOUR, now], |r| bucket(r, 0))?
            .collect::<rusqlite::Result<_>>()?;
        result.insert(item, series);
    }
    Ok(result)
}

pub fn load(conn: &Connection, now: i64, cfg: &Config) -> Result<Value> {
    static CACHE: Cached<(Option<i64>, i64)> = Cached::new();
    let through = fill_record::observed_until(conn, now)?;
    CACHE.get(conn, cfg, (through, now.div_euclid(BUCKET_5M)), || {
        let picks = conn
            .prepare_cached(
                "SELECT offer_id,bid_arm,bid_ref FROM event_offer_links
            WHERE bid_test=1 ORDER BY offer_id",
            )?
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let buys = load_buys(conn, now, picks)?;
        outcomes(&buys, &market(conn, &buys, now)?, now, SEED, through)
    })
}

fn grouped(x: f64, signed: bool) -> String {
    let magnitude = format!("{:.1}", x.abs());
    let (whole, tenths) = magnitude.split_once('.').unwrap();
    let mut out = if x.is_sign_negative() {
        "-"
    } else if signed {
        "+"
    } else {
        ""
    }
    .to_owned();
    for (idx, c) in whole.chars().enumerate() {
        if idx != 0 && (whole.len() - idx).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    format!("{out}.{tenths}")
}

fn compare(label: &str, fill: &Value, kept: &Value) -> String {
    let values = |v: &Value| {
        Some((
            v["value"].as_f64()?,
            v["ci"][0].as_f64()?,
            v["ci"][1].as_f64()?,
        ))
    };
    let more = |v: f64| if v > 0. { "more" } else { "less" };
    let first = if let Some((v, lo, hi)) = values(fill) {
        let (lo, hi) = (lo * 100., hi * 100.);
        if lo > 0. || hi < 0. {
            format!(
                "{label} got a first fill within 15 min {:.0} points {} often than +1 gp ({lo:+.0} to {hi:+.0})",
                v.abs() * 100.,
                more(v)
            )
        } else {
            format!(
                "{label} showed no measurable difference from +1 gp in first fills within 15 min ({lo:+.0} to {hi:+.0} points)"
            )
        }
    } else {
        format!("{label}: no comparable first fills yet")
    };
    let Some((v, lo, hi)) = values(kept) else {
        return format!("{first}; no 60-min markouts to compare yet.");
    };
    if lo > 0. || hi < 0. {
        format!(
            "{first}, and kept {} gp {} per unit 60 min after the fill ({} to {}).",
            grouped(v.abs(), false),
            more(v),
            grouped(lo, true),
            grouped(hi, true)
        )
    } else {
        format!(
            "{first}, and no measurable difference in the edge kept 60 min after the fill ({} to {} gp per unit).",
            grouped(lo, true),
            grouped(hi, true)
        )
    }
}

pub fn conclusions(result: &Value) -> Value {
    let mut out = json!({});
    for t in TIERS {
        let arms = &result[t]["arms"];
        let fewest = ARMS.iter().map(|&a| arms[a].int("n")).min().unwrap();
        out[t] = if fewest < TARGET as i64 {
            json!([format!(
                "{fewest} of the {TARGET} test buys needed in the arm with the fewest: too few to conclude anything. The ranges show how wide the uncertainty still is."
            )])
        } else {
            json!([1, 2].map(|i: usize| {
                let m = &arms[ARMS[i]]["metrics"];
                compare(LABELS[i], &m["first_15"]["diff"], &m["mark_60_gp"]["diff"])
            }))
        };
    }
    out
}
