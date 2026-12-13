//! Slot and cash accounting for the day and overnight checklists.
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

pub const REPLAY_SLOT: i64 = 2_500_000;
pub const BID_RANGE: (i64, i64) = (45_600, 79_900);
pub const DIP_RANGE: (i64, i64) = (24_800, 52_600);

pub(crate) type Checked<T> = Result<T, &'static str>;
pub(crate) fn amount(gp: i128) -> Checked<i64> {
    gp.try_into()
        .map_err(|_| "amount outside the supported integer range")
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BuyCall {
    pub action: String,
    pub why: String,
    pub frees: i64,
}
pub fn freed_gp(price: i64, qty: i64, spent: i64, collected_gp: i64) -> Checked<i64> {
    amount((price as i128 * qty as i128 - spent as i128 - collected_gp as i128).max(0))
}
pub fn cancel_cash(
    price: i64,
    qty: i64,
    filled: i64,
    spent: i64,
    collected_gp: Option<i64>,
) -> Checked<i64> {
    let balance =
        (price as i128 * qty as i128 - spent as i128 - collected_gp.unwrap_or(0) as i128).max(0);
    // Without a collection record, only unfilled units have certain escrow.
    amount(if collected_gp.is_none() {
        balance.min(price as i128 * (qty as i128 - filled as i128))
    } else {
        balance
    })
}

pub fn open_buy_call(
    price: i64,
    qty: i64,
    spent: i64,
    rule_bid: Option<i64>,
    dip_bid: Option<i64>,
    filled: i64,
    collected_gp: Option<i64>,
) -> Checked<BuyCall> {
    let frees = cancel_cash(price, qty, filled, spent, collected_gp)?;
    let (a, w) = if rule_bid.is_some_and(|p| price <= p) {
        ("leave", "tonight's bid")
    } else if dip_bid.is_some_and(|p| price <= p) {
        ("leave", "at a dip")
    } else {
        ("cancel", "priced for the day")
    };
    Ok(BuyCall {
        action: a.into(),
        why: w.into(),
        frees,
    })
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Budget {
    pub cash: i64,
    pub freed: i64,
    pub collect: i64,
    pub amount: i64,
    pub slots: i64,
    pub staying: i64,
    pub listing: i64,
    pub leaving: i64,
}
pub fn budget(
    cash: i64,
    freed: &[i64],
    collect: &[i64],
    total_slots: i64,
    staying: i64,
    listing: i64,
    leaving: i64,
) -> Checked<Budget> {
    let total = |a: &[i64]| amount(a.iter().map(|&n| n.max(0) as i128).sum());
    let cash = cash.max(0);
    let freed = total(freed)?;
    let collect = total(collect)?;
    Ok(Budget {
        cash,
        freed,
        collect,
        amount: amount(cash as i128 + freed as i128 + collect as i128)?,
        slots: amount(
            (total_slots as i128 - staying as i128 - listing as i128 - leaving as i128).max(0),
        )?,
        staying,
        listing,
        leaving,
    })
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SessionBudget {
    pub carried: i64,
    pub freed: i64,
    pub bids: i64,
    pub amount: i64,
    pub slots: i64,
    pub listing_items: BTreeSet<i64>,
}
pub fn session_budget(
    carried: i64,
    empty: i64,
    cancels: &[(i64, i64, i64)],
) -> Checked<SessionBudget> {
    let carried = carried.max(0);
    let freed = amount(cancels.iter().map(|c| c.1.max(0) as i128).sum())?;
    let listing_items = cancels
        .iter()
        .filter(|c| c.2 > 0)
        .map(|c| c.0)
        .collect::<BTreeSet<_>>();
    let bids = cancels.len() as i64;
    let slots = amount(empty.max(0) as i128 + bids as i128 - listing_items.len() as i128)?;
    Ok(SessionBudget {
        carried,
        freed,
        bids,
        amount: amount(carried as i128 + freed as i128)?,
        slots,
        listing_items,
    })
}
/// Return indices so callers retain their original rows and stable order.
pub fn fit(costs: &[i64], amount: i64, slots: i64) -> Vec<usize> {
    let mut left = amount;
    costs
        .iter()
        .enumerate()
        .filter_map(|(i, &cost)| {
            if cost > 0 && cost <= left {
                left -= cost;
                Some(i)
            } else {
                None
            }
        })
        .take(slots.max(0) as usize)
        .collect()
}
pub fn night_range(bids: &[i64], dips: &[i64]) -> (i64, i64) {
    let (mut low, mut high) = (0.0, 0.0);
    for (costs, (lo, hi)) in [(bids, BID_RANGE), (dips, DIP_RANGE)] {
        for cost in costs {
            let share = ((*cost).max(0) as f64 / REPLAY_SLOT as f64).min(1.0);
            low += lo as f64 * share;
            high += hi as f64 * share;
        }
    }
    (low.round_ties_even() as i64, high.round_ties_even() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn fits_both_limits(costs in proptest::collection::vec(-100i64..1_000_000,0..80),cash in 0i64..10_000_000,slots in 0i64..9){
            let rows=fit(&costs,cash,slots);
            prop_assert!(rows.len()<=slots as usize);
            prop_assert!(rows.iter().all(|&i|costs[i]>0));
            prop_assert!(rows.iter().map(|&i|costs[i]).sum::<i64>()<=cash);
            prop_assert!(rows.windows(2).all(|p|p[0]<p[1]));
        }
    }
    #[test]
    fn refunds_and_listing() {
        assert_eq!(cancel_cash(100, 10, 5, 490, None), Ok(500));
        assert_eq!(cancel_cash(100, 10, 5, 490, Some(0)), Ok(510));
        let b = session_budget(1000, 1, &[(7, 10, 2), (7, 20, 1), (8, 40, 0)]).unwrap();
        assert_eq!((b.amount, b.slots), (1070, 3));
        assert!(freed_gp(i64::MAX, 2, 0, 0).is_err());
    }
}
