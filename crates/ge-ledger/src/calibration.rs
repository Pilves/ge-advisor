//! Measured fill shares, pooled and shrunk by liquidity band and by side.
//! Only the market tiers are shared between accounts.
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Mutex,
};

use crate::{
    Result, offer_ledger,
    profit::{checked, ratio},
    wire::Fields,
};
use ge_core::model::Params;
use ge_store::{config::Config, db, quality};
use rusqlite::{Connection, params};
use serde_json::{Value, json};

pub const BANDS: [&str; 3] = ["thin", "mid", "deep"];
pub const BAND_EDGES: [i64; 2] = [1_000, 20_000];
pub const CAPTURE_MIN_OFFERS: i64 = 10;
pub const CAPTURE_PRIOR_STRENGTH: i64 = 20;
pub const OVERNIGHT_PRIOR_STRENGTH: i64 = 20;
pub const SIDES: [&str; 2] = ["buy", "sell"];
pub type Tiers = BTreeMap<i64, usize>;

pub fn tier_priors(p: &Params) -> ([f64; 3], [f64; 3]) {
    let capture = [
        p.capture_prior_thin,
        p.capture_prior_mid,
        p.capture_prior_deep,
    ];
    let kappa = [p.kappa_prior_thin, p.kappa_prior_mid, p.kappa_prior_deep]
        .map(|x| if x == 0.0 { p.kappa } else { x });
    (capture, kappa)
}

#[derive(PartialEq)]
struct Key {
    first: i64,
    last: i64,
    excluded: BTreeSet<i64>,
    fetched: (Option<i64>, i64, Option<i64>, Option<i64>),
    market: String,
}

/// A missing row on an observed hour counts as zero. Use every observed hour
/// as denominator, excluding partial and not-yet-closed hours.
pub fn liquidity_tiers(conn: &Connection, now: i64, cfg: &Config) -> Result<Tiers> {
    static CACHE: Mutex<Option<(Key, Tiers)>> = Mutex::new(None);
    let start = cfg.model_epoch.max(now - 7 * 86400);
    let first = -(-start).div_euclid(3600) * 3600;
    let last = (now - 3600).div_euclid(3600) * 3600;
    let mut excluded = quality::suspect_buckets(conn, "1h", start, now, cfg.suspect_share)?;
    excluded.retain(|ts| *ts <= last);
    let fetched = conn.query_row(
        "SELECT max(fetched_at),count(*),sum(n_items),sum(revised) FROM fetch_log
         WHERE endpoint='1h' AND ts>=? AND ts<=?",
        [first, last],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
    )?;
    let key = Key {
        first,
        last,
        excluded,
        fetched,
        market: db::market_cache_identity(conn)?,
    };
    if let Some((old, tiers)) = CACHE.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
        && *old == key
    {
        return Ok(tiers.clone());
    }
    let omit = serde_json::to_string(&key.excluded)?;
    let args = params![start, now - 3600, omit];
    let hours: i64 = conn.query_row(
        "SELECT count(DISTINCT ts) FROM bucket_1h WHERE ts>=? AND ts<=?
         AND ts NOT IN (SELECT value FROM json_each(?))",
        args,
        |r| r.get(0),
    )?;
    let tiers = conn
        .prepare(
            "SELECT item_id,sum(high_vol),sum(low_vol) FROM bucket_1h WHERE ts>=? AND ts<=?
         AND ts NOT IN (SELECT value FROM json_each(?)) GROUP BY item_id",
        )?
        .query_map(args, |r| {
            let side = r.get::<_, i64>(1)?.min(r.get(2)?);
            Ok((
                r.get(0)?,
                BAND_EDGES
                    .iter()
                    .filter(|&&edge| side >= edge * hours)
                    .count(),
            ))
        })?
        .collect::<rusqlite::Result<Tiers>>()?;
    *CACHE.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, tiers.clone()));
    Ok(tiers)
}

#[derive(Default)]
struct Stats {
    offers: i64,
    // Several offers can rest through the same high-volume bucket.
    filled: i128,
    crossing: i128,
}

impl Stats {
    fn add(&mut self, s: &Value) {
        self.offers += 1;
        self.filled += i128::from(s.int("filled"));
        self.crossing += i128::from(s.int("crossing"));
    }
    fn observed(&self) -> Option<f64> {
        (self.crossing != 0).then(|| ratio(self.filled, self.crossing))
    }
    fn shrunk(&self, prior: f64, strength: i64) -> f64 {
        if self.offers >= CAPTURE_MIN_OFFERS {
            (self
                .observed()
                .expect("eligible captures have crossing volume")
                * self.offers as f64
                + strength as f64 * prior)
                / (self.offers + strength) as f64
        } else {
            prior
        }
    }
    fn observation(&self) -> Value {
        json!({"offers":self.offers,"observed":self.observed()})
    }
}

#[derive(Default)]
struct Side {
    stats: Stats,
    open: i64,
    unexplained: i64,
}

impl Side {
    fn add(&mut self, s: &Value) {
        if s.int("filled") > s.int("crossing") {
            self.unexplained += 1;
        } else if s.int("crossing") != 0 {
            self.stats.add(s);
            self.open += i64::from(s.yes("open"));
        }
    }
    fn summary(&self, estimate: f64) -> Result<Value> {
        Ok(
            json!({"offers":self.stats.offers,"bridge_offers":self.stats.offers,
            "filled":checked(self.stats.filled)?,"crossing":checked(self.stats.crossing)?,
            "observed":self.stats.observed(),"estimate":estimate,
            "calibrated":self.stats.offers>=CAPTURE_MIN_OFFERS,"open_offers":self.open,
            "unexplained":self.unexplained}),
        )
    }
}

#[derive(Default)]
struct Band {
    overnight: Stats,
    exact: Stats,
    modified: Stats,
    price_overrides: Stats,
    quantity_overrides: Stats,
    speed: i64,
    buy: Side,
    sell: Side,
}

impl Band {
    fn add_overnight(&mut self, s: &Value) {
        self.overnight.add(s);
        if s["match"] == "EXACT" {
            self.exact.add(s);
        }
        if s["match"] == "MODIFIED" {
            self.modified.add(s);
        }
        if s.yes("price_override") {
            self.price_overrides.add(s);
        }
        if s.yes("quantity_override") {
            self.quantity_overrides.add(s);
        }
    }
    fn summary(&self, tier: usize, prior: f64, kappa: f64) -> Result<Value> {
        let buy = &self.buy;
        let sell = &self.sell;
        let rest = Stats {
            offers: buy.stats.offers + sell.stats.offers,
            filled: buy.stats.filled + sell.stats.filled,
            crossing: buy.stats.crossing + sell.stats.crossing,
        };
        let buy_est = buy.stats.shrunk(prior, CAPTURE_PRIOR_STRENGTH).min(1.0);
        let sell_est = sell.stats.shrunk(prior, CAPTURE_PRIOR_STRENGTH).min(1.0);
        let slow = usize::from(sell_est < buy_est);
        let night = &self.overnight;
        let overnight = json!({
            "offers":night.offers,"filled":checked(night.filled)?,"crossing":checked(night.crossing)?,
            "observed":night.observed(),"estimate":night.shrunk(prior,OVERNIGHT_PRIOR_STRENGTH).clamp(0.0,1.0),
            "calibrated":night.offers>=CAPTURE_MIN_OFFERS,"exact":self.exact.observation(),
            "modified":self.modified.observation(),"price_overrides":self.price_overrides.observation(),
            "quantity_overrides":self.quantity_overrides.observation()
        });
        let kappa = kappa.min(1.0);
        Ok(json!({
            "tier":tier+1,"band":BANDS[tier],"prior":prior,"kappa_prior":kappa,
            "offers":rest.offers,"filled":checked(rest.filled)?,"crossing":checked(rest.crossing)?,"observed":rest.observed(),
            "estimate":buy_est.min(sell_est),"estimate_side":SIDES[slow],"estimate_offers":([buy,sell][slow].stats.offers),
            "calibrated":buy.stats.offers.max(sell.stats.offers)>=CAPTURE_MIN_OFFERS,
            "unexplained":buy.unexplained+sell.unexplained,
            "sides":{"buy":buy.summary(buy_est)?,"sell":sell.summary(sell_est)?},
            "overnight_capture":overnight,"flip_fill_speed_samples":self.speed,
            "open_offers":buy.open+sell.open,"profit_offers":0,"observed_kappa":null,"kappa":kappa,
            "incomplete_profit":0,"unknown_price_profit":0
        }))
    }
}

pub fn capture_estimates(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    params: &Params,
) -> Result<(Tiers, Vec<Value>)> {
    let (priors, kappas) = tier_priors(params);
    let tiers = liquidity_tiers(conn, now, cfg)?;
    let since = cfg
        .model_epoch
        .max(now.saturating_sub(cfg.retention_5m_days.saturating_mul(86400)));
    let band = |s: &Value| {
        if let Some(t) = s["tier"].as_i64() {
            usize::try_from(t).ok().filter(|&i| i < BANDS.len())
        } else {
            tiers.get(&s.int("item_id")).copied()
        }
    };
    let mut groups: [Band; 3] = Default::default();
    for s in offer_ledger::overnight_capture_samples(conn, cfg, now)? {
        if let Some(i) = band(&s) {
            groups[i].add_overnight(&s);
        }
    }
    for s in offer_ledger::fill_speed_samples(conn, offer_ledger::FILL_TIME_QUALITY_S, Some(since))?
    {
        if let Some(&i) = tiers.get(&s.int("item_id")) {
            groups[i].speed += 1;
        }
    }
    for s in offer_ledger::resting_capture_samples(conn, cfg, now)? {
        if let Some(i) = band(&s) {
            let side = if s["side"] == "buy" {
                &mut groups[i].buy
            } else {
                &mut groups[i].sell
            };
            side.add(&s);
        }
    }
    let summaries = groups
        .iter()
        .enumerate()
        .map(|(i, g)| g.summary(i, priors[i], kappas[i]))
        .collect::<Result<_>>()?;
    Ok((tiers, summaries))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_overlapping_volumes_keep_the_exact_share_or_report_overflow() -> Result<()> {
        let mut band = Band::default();
        let big = (1_i64 << 53) + 1;
        band.buy.add(&json!({"crossing":big,"filled":1}));
        let summary = band.summary(0, 0.2, 0.8)?;
        // CPython 1 / (2**53 + 1) rounds differently from 1.0 / float(2**53 + 1).
        assert_eq!(summary["observed"], 1.1102230246251564e-16);
        band.sell.add(&json!({"crossing":i64::MAX,"filled":0}));
        assert!(matches!(
            band.summary(0, 0.2, 0.8),
            Err(crate::Error::Overflow)
        ));
        band.buy.add(&json!({"crossing":i64::MAX,"filled":1}));
        assert!(matches!(band.buy.summary(0.2), Err(crate::Error::Overflow)));
        Ok(())
    }
}
