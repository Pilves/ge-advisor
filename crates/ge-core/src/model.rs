//! Pure input and output types. UTC time and account state are supplied by the caller.
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// A nonnegative whole GP amount at an input or storage boundary. Profit may be signed.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(try_from = "i64", into = "i64")]
pub struct Gp(i64);

impl Gp {
    pub fn get(self) -> i64 {
        self.0
    }
    pub fn cost(self, qty: i64) -> Option<Self> {
        if qty < 0 {
            return None;
        }
        let total = i128::from(self.0) * i128::from(qty);
        i64::try_from(total).ok().map(Self)
    }
}
impl TryFrom<i64> for Gp {
    type Error = &'static str;
    fn try_from(n: i64) -> Result<Self, Self::Error> {
        if n < 0 {
            Err("GP must be nonnegative")
        } else {
            Ok(Self(n))
        }
    }
}
impl From<Gp> for i64 {
    fn from(gp: Gp) -> i64 {
        gp.0
    }
}

/// UTC seconds since the Unix epoch.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Ts(pub i64);

pub type Latest = (Option<i64>, Option<i64>, Option<i64>, Option<i64>);
pub type Numbers = Map<String, Value>;

/// One item's 5m or 1h bucket. An average is None exactly when its volume is 0.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Copy)]
pub struct Bucket {
    pub ts: i64,
    pub avg_high: Option<f64>,
    pub high_vol: f64,
    pub avg_low: Option<f64>,
    pub low_vol: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ItemData {
    pub item_id: i64,
    pub name: String,
    /// None for ~518 items /mapping doesn't give a limit for
    pub buy_limit: Option<i64>,
    /// tax-exempt
    pub exempt: bool,
    pub recent_ts: Vec<i64>,
    pub recent: Vec<Bucket>,
    pub limit_used: i64,
    pub baseline: Vec<Bucket>,
    pub baseline_ts: Option<BTreeSet<i64>>,
    pub latest: Option<Latest>,
    pub capture: Option<f64>,
    pub kappa: Option<f64>,
    pub members: bool,
    /// a pending logged or freshly observed buy for this item
    pub active_buy: bool,
    /// Unsold GE inventory GE Bridge observed.
    pub held_inventory: bool,
    /// Verified variants sharing one buy allowance.
    pub buy_limit_group: Option<i64>,
    pub limit_reset_at: Option<i64>,
}

/// Model knobs. A mode (session/overnight) is a Params instance, not a code path.
/// Every gp threshold is a fraction of bankroll or liquid, never absolute gp.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Params {
    /// session: 1-3 h
    pub horizon_h: f64,
    /// Combined human delay per buy/sell round trip, session only.
    pub reaction_minutes: f64,
    /// usable 5m buckets in the recent window (~1 h)
    pub k_recent: i64,
    pub baseline_days: f64,
    pub min_history_days: f64,
    /// both sides traded in >= this share of the K buckets
    pub two_sided_share: f64,
    /// |recent median mid - baseline median mid| <= z_max * robust sigma(mid)
    pub z_max: f64,
    /// recent hourly volume <= this x baseline median hourly volume
    pub vol_spike_max: f64,
    /// recent median spread <= this x baseline median spread
    pub spread_spike_max: f64,
    /// owner's prior share of crossing volume; calibrated per tier in M5
    pub capture: f64,
    /// realised/predicted unit-profit ratio; calibrated per tier in M5
    pub kappa: f64,
    pub capture_prior_thin: f64,
    pub capture_prior_mid: f64,
    pub capture_prior_deep: f64,
    pub kappa_prior_thin: f64,
    pub kappa_prior_mid: f64,
    pub kappa_prior_deep: f64,
    pub retained_share_thin: f64,
    pub retained_share_mid: f64,
    pub retained_share_deep: f64,
    /// GE offer slots (members 8, F2P 3)
    pub slots: i64,
    /// False restricts suggestions to free-to-play items and at most 3 slots.
    pub members: bool,
    pub min_unit_profit: i64,
    /// share of post-placement 5m buckets trading beyond our quote
    pub overcut_share: f64,
    pub cut_loss_fraction: f64,
    /// ...or when it has been held this long
    pub max_hold_h: f64,
    /// whole hours, matching hourly comparable windows
    pub overnight_horizon_h: i64,
    /// how many past nights the overnight rule backtests
    pub comparable_days: i64,
    /// usual play hours in display_tz, when overnight buys are sold
    pub play_start_h: i64,
    pub play_end_h: i64,
    pub min_margin_fraction: f64,
    pub volume_flip_turnover: f64,
    pub volume_flip_min_units_h: f64,
    pub volume_flip_min_margin: f64,
    pub overnight_depth: f64,
    pub bid_experiment: bool,
    pub trailing_flow_weight: f64,
    pub rank_hold_floor_h: f64,
    pub bid_life_min: f64,
    pub hold_market_h: f64,
    pub hold_dump_h: f64,
    pub hold_no_rebuy_h: f64,
    pub bank_relist: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            horizon_h: 2.0,
            reaction_minutes: 5.0,
            k_recent: 12,
            baseline_days: 14.0,
            min_history_days: 7.0,
            two_sided_share: 0.75,
            z_max: 4.0,
            vol_spike_max: 5.0,
            spread_spike_max: 3.0,
            capture: 0.05,
            kappa: 1.0,
            capture_prior_thin: 0.2,
            capture_prior_mid: 0.2,
            capture_prior_deep: 0.2,
            kappa_prior_thin: 0.0,
            kappa_prior_mid: 0.0,
            kappa_prior_deep: 0.0,
            retained_share_thin: 0.8,
            retained_share_mid: 0.69,
            retained_share_deep: 0.53,
            slots: 8,
            members: true,
            min_unit_profit: 3,
            overcut_share: 0.5,
            cut_loss_fraction: 1.0,
            max_hold_h: 48.0,
            overnight_horizon_h: 8,
            comparable_days: 14,
            play_start_h: 18,
            play_end_h: 23,
            min_margin_fraction: 0.01,
            volume_flip_turnover: 3.0,
            volume_flip_min_units_h: 1000.0,
            volume_flip_min_margin: 0.01,
            overnight_depth: 0.05,
            bid_experiment: false,
            trailing_flow_weight: 0.5,
            rank_hold_floor_h: 0.5,
            bid_life_min: 0.0,
            hold_market_h: 0.0,
            hold_dump_h: 0.0,
            hold_no_rebuy_h: 0.0,
            bank_relist: false,
        }
    }
}

/// Weekly game update, scheduled by Jagex in UK time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct UpdateWindow {
    /// Monday=0, so Wednesday
    pub weekday: i64,
    /// local time in `tz`
    pub start: String,
    pub duration_h: f64,
    pub tz: String,
}

impl Default for UpdateWindow {
    fn default() -> Self {
        Self {
            weekday: 2,
            start: "11:00".into(),
            duration_h: 4.0,
            tz: "Europe/London".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Context {
    /// unix seconds; the engine never reads the clock
    pub now: i64,
    /// capital at cost: opening liquid + deposits - withdrawals + realised P&L
    pub bankroll: i64,
    /// bankroll - open buys at cost - inventory at cost
    pub liquid: i64,
    /// time-of-day profile hours
    pub display_tz: String,
    pub update_window: UpdateWindow,
    pub slots: Option<i64>,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            now: 0,
            bankroll: 0,
            liquid: 0,
            display_tz: "Europe/Tallinn".into(),
            update_window: UpdateWindow::default(),
            slots: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Candidate {
    pub item_id: i64,
    pub name: String,
    /// survived every filter and the EP threshold
    pub passed: bool,
    /// why it failed (empty if passed)
    pub reasons: Vec<String>,
    /// risk/data warnings shown even when passed
    pub flags: Vec<String>,
    pub bid: Option<i64>,
    pub ask: Option<i64>,
    /// ask - tax(ask) - bid
    pub unit_profit: Option<i64>,
    /// Actual order quantity; modeled completion is separate from this commitment.
    pub qty: i64,
    /// bid x qty: what the GE reserves when the lot is placed
    pub capital_tied: i64,
    /// expected profit over the horizon, after kappa and the risk penalty
    pub ep: f64,
    /// ep / capital_tied
    pub ep_per_capital: f64,
    /// one buy->sell cycle of the lot
    pub t_roundtrip_h: Option<f64>,
    /// chosen within capital, slots, risk and shared-family constraints
    pub selected: bool,
    pub numbers: Numbers,
    pub buy_limit_group: Option<i64>,
}

impl Params {
    /// Settings for the interactive session screen.
    pub fn session() -> Self {
        Self {
            capture: 0.2,
            ..Self::default()
        }
    }
    pub fn overnight() -> Self {
        Self {
            baseline_days: 15.0,
            horizon_h: 8.0,
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Gp, Ts};
    use serde_json::{from_str, to_string};

    #[test]
    fn amounts_and_timestamps_require_whole_integers() {
        for input in ["1.0", "1.5", "1e2", "true", "\"12\"", "9223372036854775808"] {
            assert!(from_str::<Gp>(input).is_err());
            assert!(from_str::<Ts>(input).is_err());
        }
        assert!(from_str::<Gp>("-1").is_err());
        assert_eq!(from_str::<Ts>("-1").unwrap().0, -1);
        let max: Gp = from_str("9223372036854775807").unwrap();
        assert_eq!(max.get(), i64::MAX);
        assert_eq!(to_string(&max).unwrap(), i64::MAX.to_string());
    }

    #[test]
    fn order_cost_rejects_negative_counts_and_out_of_range_products() {
        let price = Gp::try_from(i64::MAX).unwrap();
        let zero = Gp::try_from(0).unwrap();
        assert_eq!(price.cost(1), Some(price));
        assert_eq!(price.cost(0), Some(zero));
        assert_eq!(zero.cost(i64::MAX), Some(zero));
        assert_eq!(zero.cost(-1), None);
        assert_eq!(price.cost(i64::MAX), None);
        assert_eq!(price.cost(2), None);
    }
}
