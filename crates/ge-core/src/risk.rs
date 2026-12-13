//! A disclosed historical exit scenario for a session quote.

use crate::estimates::numbers;
use crate::model::{ItemData, Numbers};
use crate::pynum::median;
use crate::tax::net_proceeds;

pub fn exit_scenario(item: &ItemData, bid: i64) -> Numbers {
    let prices = |b: &crate::model::Bucket| b.avg_low.filter(|&price| price > 0.0);
    let mut baseline: Vec<_> = item.baseline.iter().filter_map(prices).collect();
    let recent: Vec<_> = item.recent.iter().filter_map(prices).collect();
    if baseline.is_empty() || recent.is_empty() {
        return Numbers::new();
    }
    baseline.sort_by(f64::total_cmp);
    let lower_decile = baseline[baseline.len().div_ceil(10) - 1];
    let reference = (lower_decile.min(median(&recent)).floor() as i64).max(1);
    numbers! {
        "stress_exit": reference,
        "exit_loss_per_unit": (bid - net_proceeds(reference, item.exempt)).max(0),
    }
}
