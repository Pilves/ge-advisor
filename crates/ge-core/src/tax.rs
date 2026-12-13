//! Money primitives for whole, nonnegative GP. Validate untrusted amounts with
//! [crate::model::Gp] before calling these functions.
pub const TAX_RATE_PERCENT: i64 = 2;
pub const TAX_CAP: i64 = 5_000_000;
pub const ROUND_ASK_MAX: i64 = TAX_CAP * 100 / TAX_RATE_PERCENT;

pub fn tax(price: i64, exempt: bool) -> i64 {
    debug_assert!(price >= 0);
    if exempt { 0 } else { (price / 50).min(TAX_CAP) }
}

pub fn net_proceeds(price: i64, exempt: bool) -> i64 {
    price - tax(price, exempt)
}

/// In the uncapped branch, every 49 net GP costs an extra GP, except at
/// the exact end of a block where the *next* ask pays the same net.
pub fn checked_break_even_ask(cost: i64, exempt: bool) -> Option<i64> {
    if cost < 0 {
        return None;
    }
    let increment = if exempt || cost == 0 {
        0
    } else {
        ((cost - 1) / 49).min(TAX_CAP)
    };
    cost.checked_add(increment)
}

pub fn break_even_ask(cost: i64, exempt: bool) -> i64 {
    checked_break_even_ask(cost, exempt).expect("break-even ask outside the GP domain")
}

pub fn unit_profit(bid: i64, ask: i64, exempt: bool) -> i64 {
    debug_assert!(bid >= 0);
    net_proceeds(ask, exempt) - bid
}

pub fn off_round_ask(ask: i64, exempt: bool) -> i64 {
    if !exempt && (50..=ROUND_ASK_MAX).contains(&ask) && ask % 50 == 0 {
        ask - 1
    } else {
        ask
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn exact_cap_transition() {
        for (cost, ask) in [
            (0, 0),
            (49, 49),
            (50, 51),
            (1000, 1020),
            (244_999_999, 249_999_998),
            (245_000_000, 249_999_999),
            (245_000_001, 250_000_001),
        ] {
            assert_eq!(break_even_ask(cost, false), ask);
        }
        assert_eq!(checked_break_even_ask(i64::MAX, false), None);
        assert_eq!(tax(i64::MAX, false), TAX_CAP);
    }

    proptest! {
        #[test]
        fn capped_monotone_tax_and_unchanged_round_quote(price in 0..=i64::MAX,exempt in any::<bool>()) {
            let paid=tax(price,exempt);
            prop_assert!((0..=TAX_CAP).contains(&paid));
            prop_assert_eq!(paid, if exempt {0} else {(i128::from(price)*2/100).min(TAX_CAP.into()) as i64});
            let lower=off_round_ask(price,exempt);
            prop_assert_eq!(net_proceeds(lower,exempt),net_proceeds(price,exempt));
        }

        #[test]
        fn minimal_ask(cost in 1..=i64::MAX-TAX_CAP,exempt in any::<bool>()) {
            let ask=break_even_ask(cost,exempt);
            prop_assert_eq!(net_proceeds(ask,exempt),cost);
            prop_assert!(net_proceeds(ask-1,exempt)<cost);
        }
    }
}
