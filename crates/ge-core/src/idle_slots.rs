//! Count only logged-in time for a slot whose emptying was observed.
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
pub const EMPTY_SLOT_S: i64 = 600;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IdleLine {
    pub slots: i64,
    pub empty_s: i64,
    pub cash: i64,
}
pub fn empty_for(
    events: &[(i64, String, Option<i64>)],
    empty: &[i64],
    now: i64,
) -> BTreeMap<i64, i64> {
    let mut since = BTreeMap::new();
    let mut login = None;
    for &(t, ref kind, slot) in events {
        match (kind.as_str(), slot) {
            ("start", _) => {
                since = (0..8).map(|i| (i, t)).collect();
                login = Some(t);
            }
            ("baseline" | "placed", Some(i)) => {
                since.remove(&i);
            }
            ("cleared", Some(i)) => {
                since.insert(i, t);
            }
            ("login", _) => login = Some(t),
            ("logout", _) => login = None,
            _ => {}
        }
    }
    empty
        .iter()
        .filter_map(|i| {
            let t = *since.get(i)?;
            let start = login?.max(t);
            (t <= now).then(|| (*i, now.saturating_sub(start)))
        })
        .collect()
}
pub fn idle_line(
    empty: &BTreeMap<i64, i64>,
    buy_slots: i64,
    cash: i64,
    cheapest: Option<i64>,
) -> Option<IdleLine> {
    if cash < cheapest? {
        return None;
    }
    let mut long: Vec<_> = empty
        .values()
        .copied()
        .filter(|&s| s >= EMPTY_SLOT_S)
        .collect();
    long.sort_by(|a, b| b.cmp(a));
    long.truncate(buy_slots.max(0) as usize);
    Some(IdleLine {
        slots: long.len() as i64,
        empty_s: *long.last()?,
        cash,
    })
}
