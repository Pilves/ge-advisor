//! Display-only forecast calibration from completed app picks.
use ge_core::{features::BUCKET_5M, model::Params, pynum::round, tax::net_proceeds};
use ge_store::{config::Config, reference_data};
use rusqlite::{Connection, OptionalExtension};
use serde_json::{Value, json};

use crate::{
    Result,
    panels::Cached,
    profit::{checked, ratio, raw_plan_profit},
    wire::{Fields, exists, many},
};
pub use crate::{calibration::BANDS, profit::MARK_MAX_AGE_S};
pub const RANGE: [f64; 2] = [0., 1.93];
pub const RANGE_QUANTILES: [f64; 2] = [0.1, 0.9];
pub const RANGE_MIN_PICKS: usize = 100;
pub const RANGE_WINDOW_S: i64 = 6 * 3600;
pub const KEPT_MIN_TRIPS: usize = 30;
pub type Pairs = Vec<(i64, i64)>;

pub fn shown(session_profit: i64, kept: f64) -> i64 {
    round(session_profit as f64 * kept)
}
pub fn lead_range(session_profit: i64, ratios: [f64; 2]) -> (i64, i64) {
    (
        (session_profit as f64 * ratios[0]).floor() as i64,
        (session_profit as f64 * ratios[1]).ceil() as i64,
    )
}

pub fn quantile(values: &[f64], q: f64) -> f64 {
    let mut xs = values.to_vec();
    xs.sort_by(f64::total_cmp);
    let pos = q * (xs.len() - 1) as f64;
    let lo = pos.floor() as usize;
    xs[lo] + (xs[(lo + 1).min(xs.len() - 1)] - xs[lo]) * (pos - lo as f64)
}

pub fn fit_range(pairs: &[(i64, i64)]) -> Option<[f64; 2]> {
    let ratios: Vec<_> = pairs
        .iter()
        .filter(|(pred, _)| *pred > 0)
        .map(|&(pred, real)| ratio(real.into(), pred.into()))
        .collect();
    (ratios.len() >= RANGE_MIN_PICKS).then(|| RANGE_QUANTILES.map(|q| quantile(&ratios, q)))
}

pub fn fit_kept(prior: f64, trips: &[(i64, i64)]) -> f64 {
    let quoted: i128 = trips.iter().map(|t| i128::from(t.1)).sum();
    if trips.len() < KEPT_MIN_TRIPS || quoted <= 0 {
        return prior;
    }
    let observed = ratio(trips.iter().map(|t| i128::from(t.0)).sum(), quoted);
    let shrunk = (trips.len() as f64 * observed + KEPT_MIN_TRIPS as f64 * prior)
        / (trips.len() + KEPT_MIN_TRIPS) as f64;
    shrunk.clamp(0., 1.)
}

pub fn band_index(tier: Option<i64>) -> usize {
    match tier {
        Some(t @ 1..=3) => t as usize - 1,
        _ => 1,
    }
}

/// A decant produces a new lot and changes the unit, so only join sales
/// back to the original buy fill.
pub fn original_lot_sales(conn: &Connection, offer_id: i64, until: i64) -> Result<(i64, i64)> {
    Ok(conn
        .prepare_cached(
            "SELECT coalesce(sum(t.qty),0),coalesce(sum(t.profit_gp),0) FROM event_fills b
        JOIN event_trips t ON t.lot_id=b.fill_id AND t.buy_offer_id=b.offer_id
        WHERE b.offer_id=? AND t.profit_gp IS NOT NULL AND t.sold_ts<=?",
        )?
        .query_row([offer_id, until], |r| Ok((r.get(0)?, r.get(1)?)))?)
}

/// Net sale receipts plus marked original units less cost. A fill whose
/// time interval straddles the deadline leaves the outcome unknown.
pub fn window_profit(
    conn: &Connection,
    pick: &Value,
    end: i64,
    now: i64,
    exempt: bool,
    mark_starts: Option<(i64, i64)>,
) -> Result<Option<i64>> {
    let id = pick.int("offer_id");
    if pick.yes("unobserved")
        || exists(
            conn,
            "SELECT 1 FROM event_decant_lots WHERE buy_offer_id=? AND ts<=? LIMIT 1",
            [id, end],
        )?
    {
        return Ok(None);
    }
    let (mut remaining, mut gp) = (0i128, 0i128);
    let mut buys = conn.prepare_cached(
        "SELECT ts,low_ts,basis,qty,gp,gp_known FROM event_fills WHERE offer_id=? AND ts<=?",
    )?;
    let mut rows = buys.query([id, now])?;
    while let Some(row) = rows.next()? {
        if row.get::<_, i64>(0)? <= end {
            if !row.get::<_, bool>(5)? {
                return Ok(None);
            }
            remaining += i128::from(row.get::<_, i64>(3)?);
            gp -= i128::from(row.get::<_, i64>(4)?);
        } else if row.get::<_, String>(2)? != "exact"
            && row.get::<_, Option<i64>>(1)?.is_none_or(|t| t < end)
        {
            return Ok(None);
        }
    }
    let mut sales = conn.prepare_cached(
        "SELECT t.sold_ts,f.low_ts,f.basis,t.qty,t.gross_gp,t.tax_gp,o.placed_ts
        FROM event_trips t JOIN event_fills f ON f.fill_id=t.sell_fill_id
        JOIN event_fills b ON b.fill_id=t.lot_id AND b.offer_id=t.buy_offer_id
        JOIN event_offers o ON o.offer_id=t.sell_offer_id
        WHERE t.buy_offer_id=? AND t.sold_ts<=?",
    )?;
    let mut rows = sales.query([id, now])?;
    while let Some(row) = rows.next()? {
        if row.get::<_, i64>(0)? <= end {
            let (Some(gross), Some(tax)) =
                (row.get::<_, Option<i64>>(4)?, row.get::<_, Option<i64>>(5)?)
            else {
                return Ok(None);
            };
            remaining -= i128::from(row.get::<_, i64>(3)?);
            gp += i128::from(gross) - i128::from(tax);
        } else if row.get::<_, String>(2)? != "exact"
            && row.get::<_, Option<i64>>(1)?.is_none_or(|t| t < end)
            && row.get::<_, Option<i64>>(6)?.is_none_or(|t| t <= end)
        {
            return Ok(None);
        }
    }
    if remaining != 0 {
        let (oldest, newest) =
            mark_starts.unwrap_or((end - BUCKET_5M - MARK_MAX_AGE_S, end - BUCKET_5M));
        let mark = conn
            .prepare_cached(
                "SELECT avg_low FROM bucket_5m WHERE item_id=? AND ts<=? AND ts>?
            AND avg_low IS NOT NULL ORDER BY ts DESC LIMIT 1",
            )?
            .query_row([pick.int("item_id"), newest, oldest], |r| {
                r.get::<_, f64>(0)
            })
            .optional()?;
        let Some(mark) = mark else { return Ok(None) };
        gp += remaining * i128::from(net_proceeds(mark.floor() as i64, exempt));
    }
    Ok(Some(checked(gp)?))
}

pub fn outcomes(conn: &Connection, now: i64) -> Result<([Pairs; 3], Pairs)> {
    let exempt = reference_data::load_tax_exempt();
    let mut trips: [Pairs; 3] = Default::default();
    let mut pairs = Pairs::new();
    let covered = conn.query_row(
        "SELECT coalesce(max(covered_to),0) FROM ge_bridge_event_cursor",
        [],
        |r| r.get::<_, i64>(0),
    )?;
    let picks = many(
        conn,
        "SELECT o.offer_id,o.item_id,o.total,o.placed_ts,o.unobserved,
                   l.rec_bid,l.rec_ask,l.rec_qty,l.expected_sold_qty,l.liquidity_tier
            FROM event_offer_links l JOIN event_offers o USING (offer_id)
            WHERE l.status='app' AND o.side='buy' AND o.placed_ts IS NOT NULL
              AND o.placed_ts<=? AND l.rec_bid IS NOT NULL AND l.rec_ask IS NOT NULL
              AND l.rec_qty IS NOT NULL",
        [now],
    )?;
    for p in &picks {
        let is_exempt = exempt.contains(&p.int("item_id"));
        let quoted = net_proceeds(p.int("rec_ask"), is_exempt) - p.int("rec_bid");
        let (qty, gp) = original_lot_sales(conn, p.int("offer_id"), now)?;
        if qty != 0 && !p["liquidity_tier"].is_null() {
            trips[band_index(p["liquidity_tier"].as_i64())]
                .push((gp, checked(i128::from(qty) * i128::from(quoted))?));
        }
        let end = p.int("placed_ts") + RANGE_WINDOW_S;
        if let Some(expected) = p["expected_sold_qty"].as_f64()
            && end <= now.min(covered)
        {
            let predicted = raw_plan_profit(quoted, expected, p.int("total"), p.int("rec_qty"))?;
            if let Some(realised) = window_profit(conn, p, end, now, is_exempt, None)? {
                pairs.push((predicted, realised));
            }
        }
    }
    Ok((trips, pairs))
}

pub fn load(conn: &Connection, now: i64, cfg: &Config, p: &Params) -> Result<Value> {
    static CACHE: Cached<(i64, [f64; 3])> = Cached::new();
    let priors = [
        p.retained_share_thin,
        p.retained_share_mid,
        p.retained_share_deep,
    ];
    CACHE.get(conn, cfg, (now.div_euclid(60), priors), || {
        let (trips, pairs) = outcomes(conn, now)?;
        let kept = [0, 1, 2].map(|i| fit_kept(priors[i], &trips[i]));
        let own = fit_range(&pairs);
        Ok(json!({"kept":kept,"range":own.unwrap_or(RANGE),"range_own":own.is_some()}))
    })
}
