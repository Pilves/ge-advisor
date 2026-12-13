//! Inference and slot planning for the published ten-feature ranker. Its
//! training-time feature order, tree summation and stable ties are part of
//! the model format. The caller supplies parsed weights and the clock.

use crate::estimates::{float_value, numbers};
use crate::max_order;
use crate::model::{Candidate, Context, Numbers, Params};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const SCHEMA: &str = "native-warm-ten-v1";
pub const TREES: usize = 40;
pub const FEATURES: usize = 10;
pub const EXTRA: i64 = 4;
pub const NUMBERS: [(&str, &str); 11] = [
    ("e_buy_rank", "E_buy_rank"),
    ("e_sell_rank", "E_sell_rank"),
    ("buy_limit", "buy_limit"),
    ("limit_remaining", "limit_remaining"),
    ("expected_sold_units", "expected_sold_units"),
    ("e_buy", "E_buy"),
    ("e_sell", "E_sell"),
    ("touch_rate_buy", "touch_rate_buy"),
    ("touch_rate_sell", "touch_rate_sell"),
    ("vol_ratio", "vol_ratio"),
    ("margin_fraction", "margin_fraction"),
];
pub const TERMS: [&str; 4] = ["item_id", "bid", "ask", "qty"];
pub const REQUIRED: [&str; 10] = [
    "qty",
    "bid",
    "unit_profit",
    "rank_ep",
    "e_buy_rank",
    "e_sell_rank",
    "touch_rate_buy",
    "touch_rate_sell",
    "margin_fraction",
    "vol_ratio",
];

/// Serialized nodes retain the original one- or four-element array shape.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(untagged)]
pub enum Node {
    Leaf([f64; 1]),
    Split(usize, f64, usize, usize),
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Ranker {
    pub base: f64,
    pub trees: Vec<Vec<Node>>,
}

pub type Scores = IndexMap<i64, Option<f64>>;

pub fn ranker(weights: &Value) -> Option<Ranker> {
    let model = Ranker::deserialize(weights).ok()?;
    if !model.base.is_finite() || model.trees.len() != TREES {
        return None;
    }
    for tree in &model.trees {
        if tree.is_empty() {
            return None;
        }
        for (i, node) in tree.iter().enumerate() {
            let valid = match *node {
                Node::Leaf([v]) => v.is_finite(),
                Node::Split(feature, threshold, left, right) => {
                    feature < FEATURES
                        && threshold.is_finite()
                        && i < left
                        && left < tree.len()
                        && i < right
                        && right < tree.len()
                }
            };
            if !valid {
                return None;
            }
        }
    }
    Some(model)
}

// Python multiplies whole quantities and prices as integers, converting to
// double only once for log1p. Fractional fixture inputs follow float math.
fn qty_times(row: &Numbers, field: &str, qty: f64, price: f64) -> f64 {
    match (row["qty"].as_i64(), row[field].as_i64()) {
        (Some(q), Some(p)) if price == p as f64 => (i128::from(q) * i128::from(p)) as f64,
        _ => qty * price,
    }
}

pub fn features(row: &Numbers) -> Result<[f64; FEATURES], &'static str> {
    let read = |key: &str| {
        row.get(key)
            .and_then(Value::as_f64)
            .ok_or("missing numeric ticket feature")
    };
    let qty = read("qty")?;
    let bid = read("bid")?;
    let profit = read("unit_profit")?.max(0.0);
    if qty == 0.0 {
        return Err("ticket quantity is zero");
    }
    let vector = [
        bid.ln_1p(),
        qty_times(row, "bid", qty, bid).ln_1p(),
        qty_times(row, "unit_profit", qty, profit).ln_1p(),
        read("rank_ep")?.max(0.0).ln_1p(),
        (read("e_buy_rank")? / qty).ln_1p(),
        (read("e_sell_rank")? / qty).ln_1p(),
        (read("touch_rate_buy")? / qty).ln_1p(),
        (read("touch_rate_sell")? / qty).ln_1p(),
        read("margin_fraction")?,
        read("vol_ratio")?.ln_1p(),
    ];
    if vector.iter().all(|v| v.is_finite()) {
        Ok(vector)
    } else {
        Err("math domain error")
    }
}

pub fn prediction(model: &Ranker, vector: &[f64]) -> Result<f64, &'static str> {
    if vector.len() != FEATURES || !vector.iter().all(|v| v.is_finite()) {
        return Err("Expected ten finite issued features");
    }
    let mut result = model.base;
    for tree in &model.trees {
        let mut i = 0;
        loop {
            match tree.get(i) {
                Some(Node::Leaf([value])) => {
                    result += value;
                    break;
                }
                Some(&Node::Split(feature, threshold, left, right))
                    if feature < FEATURES && left > i && right > i =>
                {
                    i = if vector[feature] <= threshold {
                        left
                    } else {
                        right
                    };
                }
                _ => return Err("invalid ranker tree"),
            }
        }
    }
    Ok(result)
}

pub fn score(model: &Ranker, ticket: &Numbers) -> Option<f64> {
    if ticket.get("qty")?.as_f64()? <= 0.0 || ticket.get("bid")?.as_f64()? <= 0.0 {
        return None;
    }
    prediction(model, &features(ticket).ok()?).ok()
}

pub fn ticket(c: &Candidate, ts: i64) -> Numbers {
    let mut row = numbers! {
        "ts":ts,
        "item_id":c.item_id,
        "bid":c.bid,
        "ask":c.ask,
        "qty":c.qty,
        "buy_limit_group":c.buy_limit_group,
        "family":max_order::selection_key(c),
        "rank_ep":float_value(max_order::rank_ep(c)),
        "unit_profit":c.unit_profit,
    };
    for (field, source) in NUMBERS {
        row.insert(
            field.into(),
            c.numbers.get(source).cloned().unwrap_or(Value::Null),
        );
    }
    row
}

fn top(mut pool: Vec<Candidate>, scores: &Scores, n: i64) -> Vec<Candidate> {
    let key = |c: &Candidate| scores[&c.item_id].unwrap_or(0.0).max(0.0);
    // Negative forecasts and abstentions tie at zero, in engine order.
    pool.sort_by(|a, b| {
        key(b)
            .partial_cmp(&key(a))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    pool.truncate(n.max(0) as usize);
    pool
}

pub fn plan(
    model: &Ranker,
    ranked: &[Candidate],
    params: &Params,
    cash: i64,
    n: i64,
    now: i64,
) -> Option<(Vec<Candidate>, Numbers)> {
    let own = Context {
        now,
        bankroll: cash,
        liquid: cash,
        slots: Some(n),
        ..Default::default()
    };
    let mut pool = Vec::new();
    let mut given = Scores::new();
    for c in max_order::top_offers(ranked, n.saturating_add(EXTRA)) {
        let (sized, _) = max_order::plan(std::slice::from_ref(&c), params, &own, 1);
        if sized[0].qty != 0 {
            given.insert(c.item_id, score(model, &ticket(&sized[0], now)));
            pool.push(c);
        }
    }
    if pool.is_empty() {
        return None;
    }
    let (planned, mut meta) = max_order::plan_owned(top(pool, &given, n), params, &own, n);
    meta.insert("ml_scores".into(), serde_json::json!(given));
    Some((planned, meta))
}

pub fn next_up(
    model: &Ranker,
    ranked: &[Candidate],
    shown: i64,
    now: i64,
) -> (Vec<Candidate>, Scores) {
    let pool = max_order::top_offers(ranked, shown.saturating_add(EXTRA));
    let given = pool
        .iter()
        .map(|c| (c.item_id, score(model, &ticket(c, now))))
        .collect();
    (top(pool, &given, shown), given)
}

pub fn unselected(c: &Candidate, params: &Params) -> Candidate {
    let qty = c.numbers.get("q_slot").and_then(Value::as_i64).unwrap_or(0);
    let bound = if Some(qty) == c.numbers.get("limit_remaining").and_then(Value::as_i64) {
        "buy limit"
    } else {
        "cash"
    };
    let mut screened = max_order::resize(c, qty, bound, params);
    screened.selected = false;
    screened
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    const WEIGHTS: &[u8] = include_bytes!("../../../tests/fixtures/ml_slot/weights.json");
    fn sealed() -> Ranker {
        ranker(&serde_json::from_slice(WEIGHTS).unwrap()).unwrap()
    }

    #[test]
    fn published_weights_and_real_tickets_match_binary64_for_binary64() {
        let expected: Value = serde_json::from_slice(include_bytes!(
            "../../../tests/fixtures/ml_slot/expected.json"
        ))
        .unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(WEIGHTS)),
            expected["weights_sha256"]
        );
        let model = sealed();
        let tickets = expected["tickets"].as_array().unwrap();
        let scores = expected["scores"].as_array().unwrap();
        assert!(tickets.len() >= 30);
        assert_eq!(tickets.len(), scores.len());
        for (row, want) in tickets.iter().zip(scores) {
            let t = row.as_object().unwrap();
            assert_eq!(
                score(&model, t).unwrap().to_bits(),
                want.as_f64().unwrap().to_bits()
            );
            for k in REQUIRED {
                let mut missing = t.clone();
                missing.remove(k);
                assert_eq!(score(&model, &missing), None);
            }
        }
    }

    #[test]
    fn corrupt_trees_are_rejected_and_prediction_takes_left_at_threshold() {
        let mut weights = json!({"base":1.0,"trees":vec![json!([[0.0]]);TREES]});
        for split in [
            json!([10, 0.5, 1, 2]),
            json!([0, 0.5, 0, 2]),
            json!([0, 0.5, 1, 3]),
            json!([0.0, 0.5, 1, 2]),
            json!([0, "0.5", 1, 2]),
            json!([true, 0.5, 1, 2]),
            json!([1.0, 2.0]),
            json!([]),
        ] {
            weights["trees"][0] = json!([split, [1.0], [2.0]]);
            assert_eq!(ranker(&weights), None);
        }
        weights["trees"][0] = json!([[0, 0.5, 1, 2], [1.0], [2.0]]);
        let model = ranker(&weights).unwrap();
        assert_eq!(prediction(&model, &[0.5; FEATURES]), Ok(2.0));
        assert_eq!(prediction(&model, &[0.5f64.next_up(); FEATURES]), Ok(3.0));
        assert!(prediction(&model, &[f64::NAN; FEATURES]).is_err());
    }

    #[test]
    fn one_slot_resizing_then_full_plan_matches_all_sixteen_recorded_screens() {
        #[derive(Deserialize)]
        struct Screen {
            pool: Vec<Candidate>,
            cash: i64,
            slots: i64,
            now: i64,
            expected: Vec<Numbers>,
        }
        #[derive(Deserialize)]
        struct Fixture {
            params: Params,
            screens: Vec<Screen>,
        }
        let data: Fixture =
            serde_json::from_slice(include_bytes!("../../../tests/fixtures/ml_slot/plans.json"))
                .unwrap();
        assert_eq!(data.screens.len(), 16);
        let model = sealed();
        for sc in data.screens {
            let (planned, meta) =
                plan(&model, &sc.pool, &data.params, sc.cash, sc.slots, sc.now).unwrap();
            assert!(meta["plan_capital"].as_i64().unwrap() <= sc.cash);
            let got: Vec<_> = planned
                .iter()
                .filter(|c| c.selected)
                .map(|c| ticket(c, sc.now))
                .collect();
            assert_eq!(got.len(), sc.expected.len());
            for (row, want) in got.iter().zip(&sc.expected) {
                assert_eq!(row, want);
            }
        }
    }
}
