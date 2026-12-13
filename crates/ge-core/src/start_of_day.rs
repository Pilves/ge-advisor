//! Attribute overnight fills to the last observed long logout.
use crate::{
    end_of_session::{Checked, amount, cancel_cash},
    tax::net_proceeds,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const NIGHT_GAP_S: i64 = 4 * 3600;

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct Night {
    pub start: i64,
    pub end: Option<i64>,
}

pub fn last_night(events: &[(i64, String)], now: i64) -> Option<Night> {
    let mut sorted: Vec<_> = events.iter().collect();
    sorted.sort_by_key(|e| e.0);
    let mut night = None;
    let mut out = None;
    for &(ts, ref kind) in sorted {
        if ts > now {
            break;
        }
        match kind.as_str() {
            "logout" => {
                out.get_or_insert(ts);
            }
            "login" => {
                if let Some(start) = out.take()
                    && ts.saturating_sub(start) >= NIGHT_GAP_S
                {
                    night = Some(Night {
                        start,
                        end: Some(ts),
                    });
                }
            }
            _ => {}
        }
    }
    if let Some(start) = out
        && now.saturating_sub(start) >= NIGHT_GAP_S
    {
        night = Some(Night { start, end: None });
    }
    night
}

pub fn due(night: Option<Night>, left: i64, picks_shown: bool, placed_since: bool) -> bool {
    night.is_some() && (left > 0 || (picks_shown && !placed_since))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BidCall {
    pub action: String,
    pub why: String,
    pub frees: i64,
    pub until: Option<i64>,
}
pub fn open_bid_call(
    price: i64,
    qty: i64,
    spent: i64,
    window_end: Option<i64>,
    now: i64,
    filled: i64,
    collected_gp: Option<i64>,
) -> Checked<BidCall> {
    let frees = cancel_cash(price, qty, filled, spent, collected_gp)?;
    let (a, w, until) = match window_end {
        Some(t) if now < t => ("leave", "buy window open", Some(t)),
        Some(_) => ("cancel", "window over", None),
        _ => ("cancel", "day bid", None),
    };
    Ok(BidCall {
        action: a.into(),
        why: w.into(),
        frees,
        until,
    })
}
#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct NightResult {
    pub bids: i64,
    pub picks: i64,
    pub filled: i64,
    pub units: i64,
    pub paid: i64,
    pub worth: i64,
    pub priced_paid: i64,
    pub unpriced: i64,
    pub idle: i64,
    pub day_bids: i64,
    pub day_gp: i64,
    pub picks_shown: bool,
}
pub fn night_result(bids: &[Value], picks_shown: bool) -> Checked<NightResult> {
    let mut r = NightResult {
        bids: bids.len() as i64,
        picks_shown,
        ..NightResult::default()
    };
    for b in bids {
        let get = |key: &str| b[key].as_i64().ok_or("missing integer in night result");
        let yes = |key: &str| {
            b[key]
                .as_bool()
                .unwrap_or_else(|| b[key].as_i64().is_some_and(|n| n != 0))
        };
        if yes("pick") {
            r.picks += 1;
        } else {
            r.day_bids += 1;
            r.day_gp = amount(r.day_gp as i128 + get("price")? as i128 * get("qty")? as i128)?;
        }
        r.idle = amount(r.idle as i128 + get("unspent")? as i128)?;
        let done = get("done")?;
        if done <= 0 {
            continue;
        }
        r.filled += 1;
        r.units = amount(r.units as i128 + done as i128)?;
        r.paid = amount(r.paid as i128 + get("spent")? as i128)?;
        if let Some(price) = b["list_price"].as_i64() {
            if price < 0 {
                return Err("price must be >= 0");
            }
            r.worth = amount(
                r.worth as i128 + done as i128 * net_proceeds(price, yes("exempt")) as i128,
            )?;
            r.priced_paid = amount(r.priced_paid as i128 + get("spent")? as i128)?;
        } else {
            r.unpriced = amount(r.unpriced as i128 + done as i128)?;
        }
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_logouts_keep_first() {
        let events = vec![
            (20, "logout".into()),
            (10, "logout".into()),
            (20000, "login".into()),
        ];
        assert_eq!(last_night(&events, 16000).unwrap().end, None);
        assert_eq!(last_night(&events, 20000).unwrap().start, 10);
        assert!(last_night(&events, 50).is_none());
    }
}
