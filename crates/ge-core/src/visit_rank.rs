//! Manual-visit model validation and scoring, followed by deterministic funding.
//! The parsed model can be reused across tickets only after all heads validate.

use crate::checkins::{self, FEATURES, Market, Result, Ticket};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

pub const SCHEMA: &str = "visit-return-v1";
pub const HEADS: [&str; 3] = ["upside", "downside", "stock"];
pub const METHODS: [&str; 4] = ["rule", "flow", "learned", "agreement"];
pub const LEARNED: [&str; 2] = ["learned", "agreement"];

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Forecast {
    pub upside: f64,
    pub downside: f64,
    pub stock: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub ticket: Ticket,
    pub score: f64,
    pub forecast: Option<Forecast>,
}

#[derive(Debug)]
enum Node {
    Leaf(f64),
    Split {
        feature: usize,
        cut: f64,
        left: usize,
        right: usize,
    },
}

#[derive(Debug)]
pub struct Head {
    base: f64,
    trees: Vec<Vec<Node>>,
}

#[derive(Debug)]
pub struct Model {
    pub cutoff: i64,
    heads: [Head; 3],
}

fn number(value: &Value) -> Option<f64> {
    value.as_f64().filter(|n| n.is_finite())
}

fn index(value: &Value, bound: usize) -> Option<usize> {
    usize::try_from(value.as_u64()?).ok().filter(|n| *n < bound)
}

impl Head {
    pub fn parse(head: &Value) -> Result<Self> {
        let invalid = "Invalid tree ensemble";
        let base = number(&head["base"]).ok_or(invalid)?;
        let trees = head["trees"].as_array().ok_or(invalid)?;
        if trees.len() != 96 {
            return Err(invalid);
        }
        let mut parsed = Vec::with_capacity(trees.len());
        for tree in trees {
            let tree = tree.as_array().ok_or("Invalid tree length")?;
            if !(1..=29).contains(&tree.len()) {
                return Err("Invalid tree length");
            }
            let mut nodes = Vec::with_capacity(tree.len());
            for (i, node) in tree.iter().enumerate() {
                let invalid = "Invalid tree node";
                let child =
                    |value: &Value| index(value, tree.len()).filter(|v| *v > i).ok_or(invalid);
                nodes.push(match node.as_array().ok_or(invalid)?.as_slice() {
                    [value] => Node::Leaf(number(value).ok_or(invalid)?),
                    [feature, cut, left, right] => Node::Split {
                        feature: index(feature, FEATURES.len()).ok_or(invalid)?,
                        cut: number(cut).ok_or(invalid)?,
                        left: child(left)?,
                        right: child(right)?,
                    },
                    _ => return Err(invalid),
                });
            }
            parsed.push(nodes);
        }
        Ok(Self {
            base,
            trees: parsed,
        })
    }
}

pub fn validate(model: &Value) -> Result<Model> {
    let invalid = "Incompatible check-in model";
    let features = model["features"].as_array().ok_or(invalid)?;
    let heads = model["heads"].as_object().ok_or(invalid)?;
    let fit = &model["fit"];
    let cutoff = fit["cutoff"].as_i64().ok_or(invalid)?;
    let last = fit["last_target"].as_i64().ok_or(invalid)?;
    if model["schema"] != SCHEMA
        || features.len() != FEATURES.len()
        || features.iter().zip(FEATURES).any(|(got, key)| got != key)
        || heads.len() != HEADS.len()
        || HEADS.iter().any(|key| !heads.contains_key(*key))
        || !(0 < last && last < cutoff)
    {
        return Err(invalid);
    }
    let [upside, downside, stock] = HEADS.map(|key| Head::parse(&heads[key]));
    Ok(Model {
        cutoff,
        heads: [upside?, downside?, stock?],
    })
}

pub fn predict(head: &Head, features: &[f64]) -> Result<f64> {
    let mut score = head.base;
    for tree in &head.trees {
        let mut i = 0;
        loop {
            match tree[i] {
                Node::Leaf(value) => {
                    score += value;
                    break;
                }
                Node::Split {
                    feature,
                    cut,
                    left,
                    right,
                } => {
                    let value = *features.get(feature).ok_or("Incomplete features")?;
                    i = if value <= cut { left } else { right };
                }
            }
        }
    }
    Ok(score)
}

pub fn estimate(ticket: &Ticket, model: &Model) -> Result<Forecast> {
    let [upside, downside, stock] = &model.heads;
    Ok(Forecast {
        upside: predict(upside, &ticket.features)?,
        downside: predict(downside, &ticket.features)?,
        stock: predict(stock, &ticket.features)?,
    })
}

pub fn rate(ticket: &Ticket, method: &str, prediction: Option<Forecast>) -> Result<f64> {
    let invalid = "Expected a compatible policy and forecast";
    match method {
        "rule" => return Ok(ticket.rule),
        "flow" => return Ok(ticket.flow),
        "learned" | "agreement" => {}
        _ => return Err(invalid),
    }
    let forecast = prediction.ok_or(invalid)?;
    let gain =
        (i128::from(ticket.net) * i128::from(ticket.qty)) as f64 * forecast.upside.clamp(0.0, 1.5);
    let damage = ticket.cost() as f64 * forecast.downside.clamp(0.0, 1.0);
    let [buy, sell, ..] = ticket.features.as_slice() else {
        return Err("Incomplete features");
    };
    let duration = buy + sell * (1.0 + forecast.stock.clamp(0.0, 1.0));
    let learned = (gain - damage) / duration;
    Ok(if method == "agreement" {
        learned.min(ticket.rule)
    } else {
        learned
    })
}

pub fn tickets(offers: &[Market], capital: i64) -> Result<Vec<Ticket>> {
    if capital < 1 {
        return Err("Use positive capital");
    }
    let mut orders = vec![];
    for offer in offers {
        if offer.bid <= 0 {
            return Err("Invalid check-in offer");
        }
        let mut previous = 0;
        for divisor in [32, 8, 4] {
            let qty = offer.limit_qty.min(capital / divisor / offer.bid);
            if qty > previous {
                orders.push(checkins::ticket(offer, qty)?);
                previous = qty;
            }
        }
    }
    Ok(orders)
}

fn ordering(a: &Choice, b: &Choice) -> Ordering {
    let (x, y) = (&a.ticket, &b.ticket);
    b.score
        .total_cmp(&a.score)
        .then_with(|| x.cost().cmp(&y.cost()))
        .then_with(|| x.item_id.cmp(&y.item_id))
        .then_with(|| x.recipe.cmp(&y.recipe))
        .then_with(|| x.qty.cmp(&y.qty))
}

pub fn ranked(
    orders: impl IntoIterator<Item = Ticket>,
    method: &str,
    model: Option<&Model>,
) -> Result<Vec<Choice>> {
    if !METHODS.contains(&method) {
        return Err("Unknown check-in ranking");
    }
    let model = if LEARNED.contains(&method) {
        Some(model.ok_or("Incompatible check-in model")?)
    } else {
        None
    };
    let mut out = vec![];
    for ticket in orders {
        let forecast = model.map(|m| estimate(&ticket, m)).transpose()?;
        let score = rate(&ticket, method, forecast)?;
        if score > 0.0 && score.is_finite() {
            out.push(Choice {
                ticket,
                score,
                forecast,
            });
        }
    }
    out.sort_by(ordering);
    Ok(out)
}

/// Funding always sees actual order cost and quantity. Enlarging a standing
/// bid must leave the ticket that the model scored intact.
pub(crate) struct Wallet {
    remaining: i64,
    free: i64,
    used: BTreeSet<i64>,
}

impl Wallet {
    pub(crate) fn new(cash: i64, free: i64, blocked: &BTreeSet<i64>) -> Result<Self> {
        if cash < 0 || !(0..=8).contains(&free) {
            return Err("Invalid cash or slot count");
        }
        Ok(Self {
            remaining: cash,
            free,
            used: blocked.clone(),
        })
    }
    pub(crate) fn full(&self) -> bool {
        self.free == 0 || self.remaining == 0
    }

    pub(crate) fn reserve(&mut self, row: &Choice, qty: i64, allowed: i64) -> bool {
        let item = &row.ticket;
        let cost = i128::from(qty) * i128::from(item.bid);
        if self.full()
            || row.score <= 0.0
            || !row.score.is_finite()
            || self.used.contains(&item.family)
            || !(1..=i128::from(self.remaining)).contains(&cost)
            || !(1..=allowed).contains(&qty)
        {
            return false;
        }
        self.remaining -= cost as i64;
        self.free -= 1;
        self.used.insert(item.family);
        true
    }
}

pub fn fund(
    ranking: &[Choice],
    cash: i64,
    free: i64,
    blocked: &BTreeSet<i64>,
    allowances: &BTreeMap<i64, i64>,
) -> Result<Vec<Choice>> {
    let mut wallet = Wallet::new(cash, free, blocked)?;
    let mut chosen = vec![];
    for row in ranking {
        if wallet.full() {
            break;
        }
        let allowed = allowances
            .get(&row.ticket.item_id)
            .copied()
            .unwrap_or_default();
        if wallet.reserve(row, row.ticket.qty, allowed) {
            chosen.push(row.clone());
        }
    }
    Ok(chosen)
}
