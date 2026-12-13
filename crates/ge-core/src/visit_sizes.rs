//! Size standing orders separately from the fixed single-limit ticket that
//! was ranked. An incomplete allowance never grants a second limit.

use crate::checkins::{self, HOUR, Market, Result, Ticket};
use crate::visit_rank::{self, Choice, Wallet};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub const MODES: [&str; 4] = ["single", "spare", "priority", "guarded"];
pub const WINDOW: i64 = 4 * HOUR;

pub type Bounds = BTreeMap<(i64, String), (i64, i64)>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Order {
    pub choice: Choice,
    pub qty: i64,
    pub limit: i64,
}

impl Order {
    pub fn ticket(&self) -> &Ticket {
        &self.choice.ticket
    }
    pub fn cost(&self) -> i128 {
        i128::from(self.ticket().bid) * i128::from(self.qty)
    }
}

pub fn windows(seconds: i64) -> Result<i64> {
    if seconds <= 0 {
        return Err("A future visit is required");
    }
    Ok((seconds / WINDOW).clamp(1, 3))
}

pub fn capacities(offers: &[Market], capital: i64, seconds: i64, mode: &str) -> Result<Bounds> {
    if !MODES.contains(&mode) || capital <= 0 {
        return Err("Invalid sizing policy");
    }
    let count = windows(seconds)?;
    let mut out = Bounds::new();
    for offer in offers {
        let limit = offer.limit;
        let mut ceiling = limit;
        if mode != "single" && count > 1 && offer.limit_qty == limit {
            if offer.bid <= 0 {
                return Err("Invalid check-in offer");
            }
            let mut demand = offer.passages.map(|p| p.demand);
            demand.sort_unstable();
            let mut depth = checkins::percentile(&demand, 25);
            if mode == "guarded" {
                let supply = checkins::middle(offer.passages.iter().map(|p| p.supply));
                depth = supply.min(depth) / 2;
            }
            ceiling = limit.max(
                limit
                    .saturating_mul(count)
                    .min(capital / 4 / offer.bid)
                    .min(depth / 10),
            );
        }
        out.insert((offer.item_id, offer.recipe.clone()), (limit, ceiling));
    }
    Ok(out)
}

fn capacity(bounds: &Bounds, ticket: &Ticket) -> Result<(i64, i64)> {
    bounds
        .get(&(ticket.item_id, ticket.recipe.clone()))
        .copied()
        .ok_or("Missing visit sizing limit")
}

pub fn allocate(
    ranking: &[Choice],
    cash: i64,
    free: i64,
    blocked: &BTreeSet<i64>,
    allowances: &BTreeMap<i64, i64>,
    bounds: &Bounds,
    mode: &str,
) -> Result<Vec<Order>> {
    if !MODES.contains(&mode) {
        return Err("Unknown visit sizing rule");
    }
    let mut result = vec![];
    if matches!(mode, "single" | "spare") {
        let rows = visit_rank::fund(ranking, cash, free, blocked, allowances)?;
        let mut spare = i128::from(cash) - rows.iter().map(|r| r.ticket.cost()).sum::<i128>();
        for choice in rows {
            let ticket = &choice.ticket;
            let (limit, maximum) = capacity(bounds, ticket)?;
            let mut qty = ticket.qty;
            if mode == "spare" && qty == limit && allowances.get(&ticket.item_id) == Some(&limit) {
                qty = i128::from(maximum).min(i128::from(qty) + spare / i128::from(ticket.bid))
                    as i64;
                spare -= (i128::from(qty) - i128::from(ticket.qty)) * i128::from(ticket.bid);
            }
            result.push(Order { choice, qty, limit });
        }
        return Ok(result);
    }

    let mut caps = allowances.clone();
    for ((item, _), &(limit, maximum)) in bounds {
        if allowances.get(item) == Some(&limit) {
            caps.entry(*item)
                .and_modify(|cap| *cap = (*cap).max(maximum));
        }
    }
    let mut wallet = Wallet::new(cash, free, blocked)?;
    for row in ranking {
        if wallet.full() {
            break;
        }
        let ticket = &row.ticket;
        let (limit, maximum) = capacity(bounds, ticket)?;
        let allowed = caps.get(&ticket.item_id).copied().unwrap_or_default();
        // A larger order gets first refusal, then the original can fit.
        let qty = if ticket.qty == limit
            && maximum > limit
            && allowances.get(&ticket.item_id) == Some(&limit)
            && wallet.reserve(row, maximum, allowed)
        {
            maximum
        } else if wallet.reserve(row, ticket.qty, allowed) {
            ticket.qty
        } else {
            continue;
        };
        result.push(Order {
            choice: row.clone(),
            qty,
            limit,
        });
    }
    Ok(result)
}
