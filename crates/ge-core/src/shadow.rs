//! Display-only A8 and fill5 scores. Every feature uses the market buckets
//! available at the recorded decision time, including their publication delay.

use crate::estimates::numbers;
pub use crate::features::{BUCKET_5M, HOUR};
use crate::fill::touch_capture;
use crate::max_order::forecast;
use crate::model::{Bucket, Numbers};
use crate::pynum::{fsum, median, pstdev, stdev, sum};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub const FIVE_KNOWN_S: i64 = BUCKET_5M + 15;
pub const HOUR_KNOWN_S: i64 = HOUR + 10 * 60;
pub const N_FIVE: i64 = 72;
pub const N_HOURS: i64 = 168;
pub const POS_NEW_CLIP_BP: f64 = 500.0;
pub const POS_MED_CLIP_BP: f64 = 1000.0;
pub const Z_CLIP: f64 = 4.0;

pub type Features = Numbers;
type Buckets = BTreeMap<i64, Bucket>;
type PointFeature = (String, Vec<f64>, Vec<i64>, i64);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Points {
    pub version: String,
    pub base: i64,
    pub slot_cash: i64,
    pub kappa: f64,
    pub features: Vec<PointFeature>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Logistic {
    pub version: String,
    pub intercept: f64,
    pub terms: Vec<(String, f64, f64, f64)>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Tables {
    pub a8: Option<Points>,
    pub fill5: Option<Logistic>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Scores {
    pub a8: Option<i64>,
    pub a8_version: Option<String>,
    pub fill5: Option<f64>,
    pub fill5_version: Option<String>,
}

fn starts(t: i64, lag: i64, period: i64, n: i64) -> Vec<i64> {
    let newest = (t - lag).div_euclid(period) * period;
    (0..n).rev().map(|k| newest - period * k).collect()
}

pub fn five_starts(t: i64) -> Vec<i64> {
    starts(t, FIVE_KNOWN_S, BUCKET_5M, N_FIVE)
}

pub fn hour_starts(t: i64) -> Vec<i64> {
    starts(t, HOUR_KNOWN_S, HOUR, N_HOURS)
}

fn center(prices: &[f64]) -> Option<f64> {
    (!prices.is_empty()).then(|| median(prices))
}

fn log_ratio(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    let a = a.filter(|x| *x > 0.0)?;
    let b = b.filter(|x| *x > 0.0)?;
    Some((a / b).ln())
}

pub fn diff_std(prices: &[Option<f64>]) -> Option<f64> {
    let d: Vec<_> = prices
        .windows(2)
        .filter_map(|p| Some(p[1]?.ln() - p[0]?.ln()))
        .collect();
    (!d.is_empty()).then(|| pstdev(&d) * 1e4)
}

/// Preserve missing positions for features that require consecutive slots.
pub fn market_features(t: i64, five: &Buckets, hours: &Buckets) -> Features {
    let window: Vec<_> = five_starts(t).iter().map(|s| five.get(s)).collect();
    let history: Vec<_> = hour_starts(t).iter().map(|s| hours.get(s)).collect();
    let r12 = &window[window.len() - 12..];
    let r24 = &window[window.len() - 24..];
    let r3 = &window[window.len() - 3..];
    let h24 = &history[history.len() - 24..];
    let lows = |rows: &[Option<&Bucket>]| {
        rows.iter()
            .flatten()
            .filter_map(|b| b.avg_low)
            .collect::<Vec<_>>()
    };
    let lows12 = lows(r12);
    let highs12: Vec<_> = r12.iter().flatten().filter_map(|b| b.avg_high).collect();
    let low_vol = |rows: &[Option<&Bucket>]| sum(rows.iter().flatten().map(|b| b.low_vol));
    let high_vol = |rows: &[Option<&Bucket>]| sum(rows.iter().flatten().map(|b| b.high_vol));
    let (lv12, hv12) = (low_vol(r12), high_vol(r12));
    let (lv3, hv3) = (low_vol(r3), high_vol(r3));
    let ofi = |lv: f64, hv: f64| {
        if lv + hv > 0.0 {
            (hv - lv) / (lv + hv).max(1.0)
        } else {
            0.0
        }
    };
    let since = |volume: fn(&Bucket) -> f64| {
        r24.iter()
            .rev()
            .position(|row| row.is_some_and(|b| volume(b) > 0.0))
            .unwrap_or(r24.len()) as f64
    };
    let moves = (lows12.len() >= 3).then(|| {
        let changes: Vec<_> = lows12.windows(2).map(|p| p[1].ln() - p[0].ln()).collect();
        stdev(&changes) * 3.0f64.sqrt()
    });
    let med12 = center(&lows12);
    let med72 = center(&lows(&window));
    let med24 = center(&lows(h24));
    let med7d = center(&lows(&history));
    let turnover = fsum(
        h24.iter()
            .flatten()
            .filter_map(|b| Some(b.low_vol * b.avg_low?)),
    ) + fsum(
        h24.iter()
            .flatten()
            .filter_map(|b| Some(b.high_vol * b.avg_high?)),
    );
    let min_vol = lv12.min(hv12);
    let persist = r12
        .iter()
        .flatten()
        .filter(|b| b.avg_high.zip(b.avg_low).is_some_and(|(hi, lo)| hi > lo))
        .count();
    let low_prices: Vec<_> = r24.iter().map(|b| b.and_then(|b| b.avg_low)).collect();
    let high_prices: Vec<_> = r24.iter().map(|b| b.and_then(|b| b.avg_high)).collect();
    numbers! {
        "lv12": lv12, "hv12": hv12, "ofi12": ofi(lv12, hv12), "ofi3": ofi(lv3, hv3),
        "since_low": since(|b| b.low_vol), "since_high": since(|b| b.high_vol),
        "nbuck_low12": r12.iter().flatten().filter(|b| b.low_vol > 0.0).count() as f64,
        "nbuck_high12": r12.iter().flatten().filter(|b| b.high_vol > 0.0).count() as f64,
        "persist12": persist as f64 / 12.0,
        "sig5": diff_std(&low_prices), "sig5h": diff_std(&high_prices), "move15": moves,
        "newest_low": lows12.last(), "med_low": med12, "med_high": center(&highs12),
        "dev6h": log_ratio(med12, med72), "dev24h": log_ratio(med12, med24),
        "trend24_7d": log_ratio(med24, med7d), "turn24h_gp": turnover,
        "log_turn24": (1.0 + turnover).log10(), "min_vol": min_vol, "liq": (1.0 + min_vol).log10(),
    }
}

pub fn bid_features(
    t: i64,
    five: &Buckets,
    market: &Features,
    bid: i64,
    qty: Option<i64>,
) -> Features {
    let starts = five_starts(t);
    let rows = starts[starts.len() - 12..]
        .iter()
        .filter_map(|s| five.get(s));
    let bid = bid as f64;
    let touch = fsum(
        rows.clone()
            .filter_map(|b| Some(touch_capture((bid - b.avg_low?) / bid * 1e4) * b.low_vol)),
    );
    let cross = sum(rows
        .filter(|b| b.avg_low.is_some_and(|p| p <= bid))
        .map(|b| b.low_vol));
    let position = |key: &str, clip: f64| {
        market
            .get(key)
            .and_then(Value::as_f64)
            .map(|x| ((bid - x) / bid * 1e4).clamp(-clip, clip))
    };
    numbers! {
        "touch12": touch, "cross12": cross,
        "log_touch": (1.0 + touch).log10(), "log_cross": (1.0 + cross).log10(),
        "pos_new_bp": position("newest_low", POS_NEW_CLIP_BP),
        "pos_med_bp": position("med_low", POS_MED_CLIP_BP),
        "q_rel": qty.map(|q| ((q as f64 + 1.0) / (touch + 1.0)).log10()),
        "log_bid": bid.log10(),
    }
}

fn version(doc: &Value) -> Result<String, &'static str> {
    doc["version"]
        .as_str()
        .filter(|s| !s.is_empty() && s.chars().count() <= 64)
        .map(str::to_owned)
        .ok_or("version must be a short string")
}

fn integer(x: &Value) -> Result<i64, &'static str> {
    x.as_i64().ok_or("expected an integer")
}

fn number(x: &Value) -> Result<f64, &'static str> {
    x.as_f64()
        .filter(|x| x.is_finite())
        .ok_or("expected a finite number")
}

pub fn parse_points(doc: &Value) -> Result<Points, &'static str> {
    let mut features = Vec::new();
    for feature in doc["features"].as_array().ok_or("no features")? {
        let name = feature["feature"]
            .as_str()
            .ok_or("expected a feature name")?;
        let edges = feature["edges"]
            .as_array()
            .ok_or("missing edges")?
            .iter()
            .map(number)
            .collect::<Result<Vec<_>, _>>()?;
        let values = feature["points"]
            .as_array()
            .ok_or("missing points")?
            .iter()
            .map(integer)
            .collect::<Result<Vec<_>, _>>()?;
        if values.len() != edges.len() + 1 {
            return Err("a feature needs a name and one more point than edges");
        }
        if edges.windows(2).any(|p| p[1] <= p[0]) {
            return Err("edges must increase");
        }
        features.push((
            name.to_owned(),
            edges,
            values,
            integer(&feature["missing"])?,
        ));
    }
    if features.is_empty() {
        return Err("no features");
    }
    let slot_cash = integer(&doc["slot_cash_gp"])?;
    if slot_cash <= 0 {
        return Err("slot_cash_gp must be positive");
    }
    Ok(Points {
        version: version(doc)?,
        base: integer(&doc["base"])?,
        slot_cash,
        kappa: number(&doc["kappa_item_default"])?,
        features,
    })
}

pub fn parse_logistic(doc: &Value) -> Result<Logistic, &'static str> {
    let mut terms = Vec::new();
    for term in doc["terms"].as_array().ok_or("no terms")? {
        let name = term["feature"].as_str().ok_or("expected a feature name")?;
        let sd = number(&term["sd"])?;
        if sd <= 0.0 {
            return Err("a term needs a name and a positive sd");
        }
        terms.push((
            name.to_owned(),
            number(&term["mean"])?,
            sd,
            number(&term["coef"])?,
        ));
    }
    if terms.is_empty() {
        return Err("no terms");
    }
    Ok(Logistic {
        version: version(doc)?,
        intercept: number(&doc["intercept"])?,
        terms,
    })
}

pub fn points_score(table: &Points, x: &Features) -> Option<i64> {
    let mut total = table.base;
    for (name, edges, points, missing) in &table.features {
        // A computed missing value has its own bin. A key that's absent means
        // the input was never computed and the table must abstain.
        let points = match x.get(name)?.as_f64().filter(|v| v.is_finite()) {
            Some(v) => *points.get(edges.partition_point(|edge| *edge < v))?,
            None => *missing,
        };
        total = total.checked_add(points)?;
    }
    Some(total)
}

pub fn probability(table: &Logistic, x: &Features) -> Option<f64> {
    let mut z = table.intercept;
    for (name, mean, sd, coef) in &table.terms {
        if let Some(value) = x.get(name)?.as_f64().filter(|v| v.is_finite()) {
            z += coef * ((value - mean) / sd).clamp(-Z_CLIP, Z_CLIP);
        }
    }
    Some(if z > -700.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        0.0
    })
}

pub fn a8_features(
    table: &Points,
    market: &Features,
    bid: i64,
    unit_profit: i64,
    e_buy_rank: f64,
    e_sell_rank: f64,
    limit_remaining: i64,
) -> Option<Features> {
    if bid <= 0 {
        return None;
    }
    let qty = limit_remaining.min(table.slot_cash / bid);
    if qty <= 0 {
        return None;
    }
    let ep = forecast(qty as f64, unit_profit, e_buy_rank, e_sell_rank).ep;
    let margin_bp = unit_profit as f64 / bid as f64 * 1e4;
    let edge = market
        .get("sig5")?
        .as_f64()
        .map(|s| margin_bp / (s * 3.0f64.sqrt()).max(1.0));
    Some(numbers! {
        "log_turn24": market.get("log_turn24")?,
        "log_rank_ep": (1.0 + ep.max(0.0)).log10(),
        "margin_bp": margin_bp, "edge_sig": edge,
        "log_up": (unit_profit.max(1) as f64).log10(),
        "log_bid": (bid as f64).log10(),
        "kappa_item": table.kappa,
        "log_cash": ((i128::from(qty) * i128::from(bid)) as f64).log10(),
    })
}

pub fn row_scores(
    tables: &Tables,
    t: i64,
    five: &Buckets,
    hours: &Buckets,
    mode: &str,
    bid: i64,
    numbers: &Numbers,
) -> Scores {
    let mut market = market_features(t, five, hours);
    let fill5 = tables.fill5.as_ref().and_then(|table| {
        market.extend(bid_features(t, five, &market, bid, None));
        probability(table, &market)
    });
    let a8 = tables
        .a8
        .as_ref()
        .filter(|_| mode == "flip_now")
        .and_then(|table| {
            let shown = numbers.get("bid")?.as_i64()?;
            let control = numbers
                .get("control_bid")
                .and_then(Value::as_i64)
                .filter(|&b| b != 0)
                .unwrap_or(shown);
            let profit = numbers
                .get("unit_profit")?
                .as_i64()?
                .checked_add(shown)?
                .checked_sub(control)?;
            let features = a8_features(
                table,
                &market,
                control,
                profit,
                numbers.get("E_buy_rank")?.as_f64()?,
                numbers.get("E_sell_rank")?.as_f64()?,
                numbers.get("limit_remaining")?.as_i64()?,
            )?;
            points_score(table, &features)
        });
    Scores {
        a8,
        a8_version: tables
            .a8
            .as_ref()
            .filter(|_| a8.is_some())
            .map(|m| m.version.clone()),
        fill5,
        fill5_version: tables
            .fill5
            .as_ref()
            .filter(|_| fill5.is_some())
            .map(|m| m.version.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn edges_missing_bins_and_uncomputed_features_are_distinct() {
        let mut doc = json!({
            "version": "toy", "base": 100, "slot_cash_gp": 1000, "kappa_item_default": 1.0,
            "features": [{"feature":"x","edges":[1.0,2.0],"points":[-5,0,7],"missing":3}]
        });
        let table = parse_points(&doc).unwrap();
        assert_eq!(points_score(&table, &numbers! {"x":1.0}), Some(95));
        assert_eq!(points_score(&table, &numbers! {"x":2.0}), Some(100));
        assert_eq!(points_score(&table, &numbers! {"x":Value::Null}), Some(103));
        assert_eq!(points_score(&table, &Numbers::new()), None);
        doc["features"][0]["points"][2] = json!(2.5);
        assert!(parse_points(&doc).is_err());
    }

    #[test]
    fn shipped_tables_match_the_fit_probes() {
        let points = parse_points(
            &serde_json::from_str(include_str!(
                "../../../src/ge_advisor/data/shadow/ranker_points_a8.json"
            ))
            .unwrap(),
        )
        .unwrap();
        let probes: Vec<Value> = serde_json::from_str(include_str!(
            "../../../tests/fixtures/shadow/probes_a8.json"
        ))
        .unwrap();
        for p in probes {
            let score = points_score(&points, p["x"].as_object().unwrap()).unwrap();
            assert!((score as f64 - p["lightgbm"].as_f64().unwrap()).abs() <= 3.0);
        }
        let logistic = parse_logistic(
            &serde_json::from_str(include_str!(
                "../../../src/ge_advisor/data/shadow/fill5_lr8.json"
            ))
            .unwrap(),
        )
        .unwrap();
        let probes: Vec<Value> = serde_json::from_str(include_str!(
            "../../../tests/fixtures/shadow/probes_fill5.json"
        ))
        .unwrap();
        for p in probes {
            let score = probability(&logistic, p["x"].as_object().unwrap()).unwrap();
            assert!((score - p["lr8"].as_f64().unwrap()).abs() <= 1e-12);
        }
    }
}
