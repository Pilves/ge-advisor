//! Durable slot lifecycles reconstructed from consecutive slot snapshots.
//! A blank price or unseen slot proves nothing. A buy is paired to a sell
//! only when its fill could predate the listing.
use std::collections::{BTreeMap, BTreeSet};

pub use crate::recommendations::{SHOWN_NUMBERS, mark_shown_started, persist_recommendations};
use crate::{
    Error, Result, calibration,
    wire::{Fields, exists, many, one},
};
use ge_core::{
    filters::{TRADEABLE_BOND, resale_supported},
    tax::{net_proceeds, tax},
};
use ge_store::{config::Config, reference_data};
use rusqlite::{Connection, OptionalExtension, named_params, params};
use serde_json::{Value, json};

pub const BUY_STATES: [&str; 3] = ["BUYING", "BOUGHT", "CANCELLED_BUY"];
pub const SELL_STATES: [&str; 3] = ["SELLING", "SOLD", "CANCELLED_SELL"];
pub const FILL_TIME_QUALITY_S: i64 = 600;
pub const BUY_LIMIT_WINDOW_S: i64 = 4 * 3600;
pub const PERIOD: i64 = 300;
pub const EXPOSURE_INTERVAL_S: i64 = 5 * 60;
pub const RECOMMENDATION_RETENTION_S: i64 = 2 * 86400;
pub const LINKED_RETENTION_S: i64 = 30 * 86400;
pub const SHOWN_STARTED_KEY: &str = "shown_rows.started";

pub const EXPOSURE_TIME_MS: &str =
    "coalesce(e.forecast_json ->> '$.recorded_at_ms', e.shown_ts * 1000)";
pub const EXPOSURE_BEFORE_OFFER: &str = "
    (e.forecast_json IS NULL OR
      (e.forecast_json ->> '$.recorded_at_ms' < :forecast_cutoff_ms AND
       coalesce(e.forecast_json ->> '$.computed_at', 0) * 1000
          <= (e.forecast_json ->> '$.recorded_at_ms')))";

/// Cumulative, half-up allocation. Consecutive pieces always sum exactly to
/// the original cost, even for prices above the 32-bit cash limit.
pub fn share(total: i64, count: i64, before: i64, take: i64) -> i64 {
    let count = i128::from(count);
    let upto = |n: i128| (i128::from(total) * n + count / 2) / count;
    let before = i128::from(before);
    (upto(before + i128::from(take)) - upto(before)) as i64
}

pub fn average_price(gross: i64, qty: i64) -> i64 {
    ((2 * i128::from(gross) + i128::from(qty)) / (2 * i128::from(qty))) as i64
}

pub fn sale_tax(gross: i64, qty: i64, exempt: bool) -> i64 {
    tax(average_price(gross, qty), exempt) * qty
}

fn side(slot: &Value) -> Option<&'static str> {
    let state = slot.text("state");
    if BUY_STATES.contains(&state) {
        Some("BUY")
    } else if SELL_STATES.contains(&state) {
        Some("SELL")
    } else {
        None
    }
}

fn same_fingerprint(life: &Value, slot: &Value, side: &str) -> bool {
    life["side"] == side
        && life["item_id"] == slot["item_id"]
        && life["limit_price"] == slot["price"]
        && life["total_quantity"] == slot["qty"]
}

fn continues(life: &Value, slot: &Value, side: &str) -> bool {
    let filled = slot.int("filled");
    let spent = slot.int("spent");
    same_fingerprint(life, slot, side)
        && filled >= life.int("last_filled")
        && spent >= life.int("last_spent")
        && (filled > life.int("last_filled") || spent == life.int("last_spent"))
}

fn awaiting_collection(conn: &Connection, slot: &Value, side: &str) -> Result<bool> {
    if !slot.text("state").starts_with("CANCELLED_") {
        return Ok(false);
    }
    let last = one(
        conn,
        "SELECT * FROM offer_lifecycles WHERE slot_index=? ORDER BY lifecycle_id DESC LIMIT 1",
        [slot.int("slot")],
    )?;
    Ok(last.is_some_and(|life| {
        life["state"] != "OPEN"
            && same_fingerprint(&life, slot, side)
            && life["last_filled"] == slot["filled"]
            && life["last_spent"] == slot["spent"]
    }))
}

fn remember(conn: &Connection, s: &Value, at: i64) -> Result<()> {
    conn.prepare_cached(
        "INSERT INTO offer_slot_observations
          (slot_index,state,item_id,price,qty,filled,spent,observed_ts)
         VALUES (?,?,?,?,?,?,?,?)
         ON CONFLICT(slot_index) DO UPDATE SET
          state=excluded.state,item_id=excluded.item_id,price=excluded.price,
          qty=excluded.qty,filled=excluded.filled,spent=excluded.spent,
          observed_ts=excluded.observed_ts",
    )?
    .execute(params![
        s.int("slot"),
        s.text("state"),
        s.int("item_id"),
        s.int("price"),
        s.int("qty"),
        s.int("filled"),
        s.int("spent"),
        at
    ])?;
    Ok(())
}

fn open(conn: &Connection, s: &Value, side: &str, low: Option<i64>, now: i64) -> Result<i64> {
    let quality = if low.is_some() {
        "BRACKETED"
    } else {
        "FIRST_SEEN"
    };
    conn.execute(
        "INSERT INTO offer_lifecycles
          (slot_index,side,item_id,limit_price,total_quantity,opened_min_ts,
           opened_max_ts,last_observed_ts,filled_qty,last_filled,last_spent,open_quality)
         VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        params![
            s.int("slot"),
            side,
            s.int("item_id"),
            s.int("price"),
            s.int("qty"),
            low.unwrap_or(now),
            now,
            now,
            s.int("filled"),
            s.int("filled"),
            s.int("spent"),
            quality
        ],
    )?;
    Ok(conn.last_insert_rowid())
}

fn close(
    conn: &Connection,
    id: i64,
    low: i64,
    high: i64,
    state: &str,
    complete: bool,
) -> Result<()> {
    conn.execute(
        "UPDATE offer_lifecycles SET closed_min_ts=?,closed_max_ts=?,state=?,fill_count_complete=?
         WHERE lifecycle_id=? AND state='OPEN'",
        params![low, high, state, complete, id],
    )?;
    Ok(())
}

fn fill(
    conn: &Connection,
    id: i64,
    slot: &Value,
    qty: i64,
    gp: i64,
    low: i64,
    high: i64,
) -> Result<()> {
    let sell = side(slot) == Some("SELL");
    let bound = i128::from(slot.int("price")) * i128::from(qty);
    let known = gp > 0
        && if sell {
            i128::from(gp) >= bound
        } else {
            i128::from(gp) <= bound
        };
    conn.execute(
        "INSERT INTO offer_fill_events
          (lifecycle_id,qty_delta,spent_delta,spend_known,interval_low_ts,interval_high_ts,censor_width_s)
         VALUES (?,?,?,?,?,?,?)",params![id,qty,if known{gp}else{0},known,low,high,high-low])?;
    if sell {
        pair_sell(conn, conn.last_insert_rowid())?;
    }
    Ok(())
}

fn advance(conn: &Connection, life: &Value, slot: &Value, now: i64) -> Result<()> {
    let id = life.int("lifecycle_id");
    let filled = slot.int("filled");
    let spent = slot.int("spent");
    let delta = filled - life.int("last_filled");
    let last = life.int("last_observed_ts");
    if delta > 0 {
        fill(
            conn,
            id,
            slot,
            delta,
            spent - life.int("last_spent"),
            last.min(now),
            now,
        )?;
    }
    conn.execute(
        "UPDATE offer_lifecycles SET filled_qty=?,last_filled=?,last_spent=?,
            last_observed_ts=max(last_observed_ts,?) WHERE lifecycle_id=?",
        [filled, filled, spent, now, id],
    )?;
    if slot.text("state").starts_with("CANCELLED_") {
        let state = if filled == life.int("total_quantity") {
            "FILLED"
        } else {
            "CANCELLED"
        };
        close(conn, id, last, now, state, true)?;
    }
    Ok(())
}

/// Called inside the accepting snapshot's write transaction.
pub(crate) fn process_snapshot(
    conn: &Connection,
    current: &Value,
    now: i64,
    received_at: i64,
    cfg: Option<&Config>,
) -> Result<()> {
    if !current.yes("logged_in") || !current.yes("ge_loaded") {
        return Ok(());
    }
    let previous = conn
        .prepare_cached(
            "SELECT lifecycle_id,last_observed_ts FROM offer_lifecycles
         WHERE state='OPEN' AND rec_window_end_ts IS NOT NULL AND window_outcome IS NULL",
        )?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<BTreeMap<_, _>>>()?;
    let mut observed = current
        .list("slots")
        .iter()
        .filter(|s| s.yes("seen") && (side(s).is_none() || s.int("price") > 0))
        .collect::<Vec<_>>();
    // Buys first, so that a sale can pair against a buy first observed alongside it.
    observed.sort_by_key(|s| (side(s) == Some("SELL"), s.int("slot")));
    let mut opened = Vec::new();
    let mut seen = BTreeSet::new();
    for new in observed {
        let index = new.int("slot");
        seen.insert(index);
        let old: Option<i64> = conn
            .prepare_cached("SELECT observed_ts FROM offer_slot_observations WHERE slot_index=?")?
            .query_row([index], |r| r.get(0))
            .optional()?;
        let life = one(
            conn,
            "SELECT * FROM offer_lifecycles WHERE slot_index=? AND state='OPEN'",
            [index],
        )?;
        let new_side = side(new);
        if let Some(life) = &life {
            if new_side.is_some_and(|s| continues(life, new, s)) {
                advance(conn, life, new, now)?;
                remember(conn, new, now)?;
                continue;
            }
            let complete = life["filled_qty"] == life["total_quantity"];
            let repriced = new_side == life["side"].as_str()
                && new["item_id"] == life["item_id"]
                && new["price"] != life["limit_price"];
            let state = if complete {
                "FILLED"
            } else if repriced {
                "REPRICED"
            } else {
                "CANCELLED"
            };
            close(
                conn,
                life.int("lifecycle_id"),
                life.int("last_observed_ts"),
                now,
                state,
                complete,
            )?;
        }
        if let Some(side) = new_side
            && !awaiting_collection(conn, new, side)?
        {
            let lower = old.filter(|&t| t <= now).max(
                life.as_ref()
                    .map(|l| l.int("last_observed_ts"))
                    .filter(|&t| t <= now),
            );
            let id = open(conn, new, side, lower, now)?;
            opened.push((id, new.int("item_id")));
            if let Some(low) = lower {
                if new.int("filled") > 0 {
                    fill(conn, id, new, new.int("filled"), new.int("spent"), low, now)?;
                }
                if side == "BUY" {
                    // The oldest possible placement must follow a confirmed
                    // response on both game-PC and receipt clocks.
                    let observed:Option<i64>=conn.query_row(
                        "SELECT detected_at FROM ge_bridge_buy_slots WHERE slot=? AND source_at=?",
                        [index,low],|r|r.get(0)).optional()?;
                    let cutoff = if now <= received_at && observed.is_some_and(|t| low <= t) {
                        Some(low.checked_mul(1000).ok_or(Error::Overflow)?)
                    } else {
                        None
                    };
                    attribute(conn, id, new, low, now, cutoff)?;
                }
            }
            if new.text("state").starts_with("CANCELLED_") {
                let state = if new["filled"] == new["qty"] {
                    "FILLED"
                } else {
                    "CANCELLED"
                };
                close(conn, id, lower.unwrap_or(now), now, state, true)?;
            }
        }
        remember(conn, new, now)?;
    }
    if !opened.is_empty()
        && let Some(cfg) = cfg
    {
        let tiers = calibration::liquidity_tiers(conn, now, cfg)?;
        for (id, item) in opened {
            if let Some(&tier) = tiers.get(&item) {
                conn.execute(
                    "UPDATE offer_lifecycles SET liquidity_tier=? WHERE lifecycle_id=?",
                    (tier as i64 + 1, id),
                )?;
            }
        }
    }
    finish_windows(conn, now, &previous, &seen)
}

fn attribute(
    conn: &Connection,
    id: i64,
    slot: &Value,
    low: i64,
    high: i64,
    cutoff: Option<i64>,
) -> Result<()> {
    let rows=many(conn,&format!(
        "SELECT r.*,e.shown_ts,{EXPOSURE_TIME_MS} AS served_ms,
                e.window_end_ts AS exposure_window_end,e.buy_limit AS exposure_buy_limit,
                e.remaining_limit AS exposure_remaining_limit
         FROM recommendation_exposures e JOIN screener_recommendations r ON r.rec_id=e.rec_id
         WHERE r.item_id=:item AND e.shown_ts<=:stop AND {EXPOSURE_TIME_MS}>=:start*1000
           AND r.record_only IS NULL AND {EXPOSURE_BEFORE_OFFER}
           AND NOT EXISTS (SELECT 1 FROM offer_lifecycles linked WHERE linked.recommendation_id=r.rec_id)
         ORDER BY served_ms DESC,r.rec_id,e.shown_ts DESC"),
         named_params!{":item":slot.int("item_id"),":stop":high,":start":low-3600,":forecast_cutoff_ms":cutoff})?;
    let mut eligible = rows.iter().filter(|row| {
        let ttl = if row["mode"] == "flip_now" { 900 } else { 3600 };
        i128::from(row.int("served_ms")) >= i128::from(low - ttl) * 1000
    });
    let Some(row) = eligible.next() else {
        return Ok(());
    };
    if eligible.any(|r| r["rec_id"] != row["rec_id"]) {
        conn.execute(
            "UPDATE offer_lifecycles SET attribution_status='AMBIGUOUS' WHERE lifecycle_id=?",
            [id],
        )?;
        return Ok(());
    }
    let rec_price = i128::from(row.int("rec_buy_price"));
    let rec_qty = i128::from(row.int("rec_qty"));
    let qty = i128::from(slot.int("qty"));
    let gap = (i128::from(slot.int("price")) - rec_price).abs();
    let exact = gap * 1000 <= 5 * rec_price && 2 * qty >= rec_qty && 4 * qty <= 5 * rec_qty;
    let modified = gap * 100 <= 3 * rec_price || (4 * qty >= rec_qty && qty <= 2 * rec_qty);
    if !exact && !modified {
        return Ok(());
    }
    let end = row["exposure_window_end"]
        .as_i64()
        .or_else(|| row["window_end_ts"].as_i64());
    conn.execute(
        "UPDATE offer_lifecycles
         SET recommendation_id=?,attribution_status=?,rec_shown_ts=?,rec_window_end_ts=?,
             rec_liquidity_tier=?,rec_capture_rate=?,rec_buy_limit=?,rec_remaining_limit=?,
             price_override=?,quantity_override=?
         WHERE lifecycle_id=?",
        params![
            row.int("rec_id"),
            if exact { "EXACT" } else { "MODIFIED" },
            row.int("shown_ts"),
            end,
            row["liquidity_tier"].as_i64(),
            row["assumed_capture_rate"].as_f64(),
            row["exposure_buy_limit"].as_i64(),
            row["exposure_remaining_limit"].as_i64(),
            gap != 0,
            qty != rec_qty,
            id
        ],
    )?;
    Ok(())
}

fn pair_sell(conn: &Connection, sell_id: i64) -> Result<()> {
    let Some(sell) = one(
        conn,
        "SELECT e.*,l.item_id,l.limit_price,l.opened_max_ts
         FROM offer_fill_events e JOIN offer_lifecycles l USING(lifecycle_id)
         WHERE e.event_id=? AND l.side='SELL'",
        [sell_id],
    )?
    else {
        return Ok(());
    };
    let item = sell.int("item_id");
    let exempt = reference_data::load_tax_exempt().contains(&item);
    let priced = resale_supported(item).is_none();
    let sold = sell.int("qty_delta");
    let gross = sell.yes("spend_known").then(|| sell.int("spent_delta"));
    let unit_tax = gross.map(|gp| tax(average_price(gp, sold), exempt));
    let floor_per = net_proceeds(sell.int("limit_price"), exempt);
    let buys=many(conn,
        "SELECT e.event_id,e.qty_delta,e.spent_delta,e.spend_known,e.interval_low_ts,e.interval_high_ts,
                coalesce((SELECT sum(quantity) FROM offer_fill_pairs p
                          WHERE p.buy_event_id=e.event_id),0) AS consumed
         FROM offer_fill_events e JOIN offer_lifecycles l USING(lifecycle_id)
         WHERE l.item_id=? AND l.side='BUY' AND e.interval_low_ts<?
         ORDER BY e.interval_high_ts,e.event_id",
        [item,sell.int("opened_max_ts")])?;
    let mut paired = 0;
    for buy in buys {
        if paired == sold {
            break;
        }
        let consumed = buy.int("consumed");
        let available = buy.int("qty_delta") - consumed;
        if available <= 0 {
            continue;
        }
        let qty = available.min(sold - paired);
        let cost = buy
            .yes("spend_known")
            .then(|| share(buy.int("spent_delta"), buy.int("qty_delta"), consumed, qty));
        let proceeds = gross.map(|g| share(g, sold, paired, qty));
        let taxes = unit_tax
            .map(|unit| unit.checked_mul(qty).ok_or(Error::Overflow))
            .transpose()?;
        let profit = match (priced, proceeds, taxes, cost) {
            (true, Some(g), Some(t), Some(c)) => Some(
                g.checked_sub(t)
                    .and_then(|net| net.checked_sub(c))
                    .ok_or(Error::Overflow)?,
            ),
            _ => None,
        };
        let floor = floor_per.checked_mul(qty).ok_or(Error::Overflow)?;
        let minimum = cost.filter(|_| priced).map(|c| floor - c);
        let lo = (sell.int("interval_low_ts") - buy.int("interval_high_ts")).max(0);
        let hi = (sell.int("interval_high_ts") - buy.int("interval_low_ts")).max(lo);
        conn.prepare_cached(
            "INSERT INTO offer_fill_pairs
              (item_id,buy_event_id,sell_event_id,quantity,buy_cost_gp,
               sell_proceeds_floor_gp,min_after_tax_profit_gp,
               buy_time_low_ts,buy_time_high_ts,sell_time_low_ts,sell_time_high_ts,
               roundtrip_min_s,roundtrip_max_s,sell_gross_gp,sell_tax_gp,realised_profit_gp)
             VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        )?
        .execute(params![
            item,
            buy.int("event_id"),
            sell_id,
            qty,
            cost,
            floor,
            minimum,
            buy.int("interval_low_ts"),
            buy.int("interval_high_ts"),
            sell.int("interval_low_ts"),
            sell.int("interval_high_ts"),
            lo,
            hi,
            proceeds,
            taxes,
            profit
        ])?;
        paired += qty;
    }
    Ok(())
}

fn finish_windows(
    conn: &Connection,
    now: i64,
    previous: &BTreeMap<i64, i64>,
    seen: &BTreeSet<i64>,
) -> Result<()> {
    let pending = many(
        conn,
        "SELECT * FROM offer_lifecycles
         WHERE rec_window_end_ts IS NOT NULL AND window_outcome IS NULL
           AND attribution_status IN ('EXACT','MODIFIED') AND side='BUY'",
        [],
    )?;
    for row in pending {
        let id = row.int("lifecycle_id");
        let end = row.int("rec_window_end_ts");
        let (outcome, qty) = if row.int("opened_min_ts") > end {
            ("NOT_BRACKETED", None)
        } else if !row.yes("fill_count_complete") {
            ("CENSORED", None)
        } else if row["closed_max_ts"].as_i64().is_some_and(|t| t <= end) {
            ("EXACT", Some(row.int("filled_qty")))
        } else if now < end {
            continue;
        } else if previous.get(&id).is_none_or(|&t| t > end)
            || !seen.contains(&row.int("slot_index"))
        {
            ("NOT_BRACKETED", None)
        } else if row.yes("counter_regressed")
            || exists(
                conn,
                "SELECT 1 FROM offer_fill_events WHERE lifecycle_id=? AND interval_low_ts<? AND interval_high_ts>? LIMIT 1",
                [id, end, end],
            )?
        {
            ("CENSORED", None)
        } else {
            let filled=conn.query_row(
                "SELECT coalesce(sum(qty_delta),0) FROM offer_fill_events WHERE lifecycle_id=? AND interval_high_ts<=?",
                [id,end],|r|r.get(0))?;
            ("EXACT", Some(filled))
        };
        conn.execute(
            "UPDATE offer_lifecycles SET window_outcome=?,window_filled_qty=?,window_outcome_at=?
             WHERE lifecycle_id=? AND window_outcome IS NULL",
            params![outcome, qty, now, id],
        )?;
    }
    Ok(())
}

pub fn summary(conn: &Connection) -> Result<Value> {
    let mut totals = one(
        conn,
        "SELECT count(*) AS lifecycles,
                coalesce(sum(state='OPEN'),0) AS open_lifecycles,
                coalesce(sum(attribution_status IN ('EXACT','MODIFIED')),0) AS matched,
                coalesce(sum(attribution_status='MODIFIED'),0) AS modified,
                coalesce(sum(attribution_status='AMBIGUOUS'),0) AS ambiguous,
                coalesce(sum(price_override=1),0) AS price_overrides,
                coalesce(sum(quantity_override=1),0) AS quantity_overrides,
                coalesce(sum(window_outcome='EXACT'),0) AS exact_overnight_windows
         FROM offer_lifecycles",
        [],
    )?
    .ok_or(Error::Corrupt("missing aggregate row"))?;
    let pairs=one(conn,
        "SELECT count(*) AS pairs,coalesce(sum(quantity),0) AS paired_quantity,
                coalesce(sum(realised_profit_gp),0) AS realised_profit_gp,
                coalesce(sum(realised_profit_gp IS NULL),0) AS unpriced_pairs
         FROM (SELECT quantity,CASE WHEN item_id!=? THEN realised_profit_gp END AS realised_profit_gp
               FROM offer_fill_pairs)",[TRADEABLE_BOND])?.ok_or(Error::Corrupt("missing aggregate row"))?;
    for (key, value) in pairs.as_object().unwrap() {
        totals[key] = value.clone();
    }
    Ok(totals)
}

pub fn fill_speed_samples(
    conn: &Connection,
    quality_width_s: i64,
    since_ts: Option<i64>,
) -> Result<Vec<Value>> {
    many(conn,
        "SELECT e.event_id,l.item_id,l.limit_price,l.total_quantity,
                e.qty_delta,e.interval_low_ts,e.interval_high_ts,e.censor_width_s,
                (e.interval_low_ts+e.interval_high_ts)/2.0 AS midpoint_ts,
                max(0,(e.interval_low_ts+e.interval_high_ts-l.opened_min_ts-l.opened_max_ts)/2.0) AS fill_time_s
         FROM offer_fill_events e JOIN offer_lifecycles l USING(lifecycle_id)
         JOIN screener_recommendations r ON r.rec_id=l.recommendation_id
         WHERE r.mode='flip_now' AND l.attribution_status IN ('EXACT','MODIFIED')
           AND l.open_quality='BRACKETED' AND e.censor_width_s<=?
           AND l.opened_max_ts-l.opened_min_ts<=?
           AND (? IS NULL OR l.opened_max_ts>=?)
         ORDER BY e.interval_high_ts,e.event_id",
        params![quality_width_s,quality_width_s,since_ts,since_ts])
}

/// A missing item is zero crossing volume only when the entire bucket was
/// fetched and its publication is not suspect.
fn coverage(
    conn: &Connection,
    cfg: &Config,
    ranges: impl Iterator<Item = (i64, i64)>,
) -> Result<BTreeSet<i64>> {
    let Some((lo, hi)) = ranges
        .filter(|(a, b)| b > a)
        .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))
    else {
        return Ok(BTreeSet::new());
    };
    let lo = lo.max(cfg.model_epoch);
    let suspects = ge_store::quality::suspect_buckets(conn, "5m", lo, hi, cfg.suspect_share)?;
    let mut fetched = conn
        .prepare_cached(
            "SELECT ts FROM fetch_log WHERE endpoint='5m' AND ts>=? AND ts<? AND n_items>0",
        )?
        .query_map([lo, hi], |r| r.get(0))?
        .collect::<rusqlite::Result<BTreeSet<i64>>>()?;
    fetched.retain(|t| !suspects.contains(t));
    Ok(fetched)
}

fn covered(fetched: &BTreeSet<i64>, start: i64, stop: i64) -> bool {
    stop > start
        && (start..stop)
            .step_by(PERIOD as usize)
            .all(|t| fetched.contains(&t))
}

fn band(life: &Value) -> Option<i64> {
    life["liquidity_tier"].as_i64().map(|t| t - 1)
}

pub fn overnight_capture_samples(conn: &Connection, cfg: &Config, now: i64) -> Result<Vec<Value>> {
    let since = cfg
        .model_epoch
        .max(now.saturating_sub(cfg.retention_5m_days.saturating_mul(86400)));
    let rows = many(
        conn,
        "SELECT l.*,r.item_id AS rec_item_id,r.rec_buy_price,r.rec_qty,r.mode
         FROM offer_lifecycles l JOIN screener_recommendations r ON r.rec_id=l.recommendation_id
         WHERE r.mode='overnight' AND l.side='BUY'
           AND l.attribution_status IN ('EXACT','MODIFIED')
           AND l.window_outcome='EXACT' AND l.window_filled_qty IS NOT NULL
           AND l.rec_liquidity_tier IS NOT NULL AND l.rec_window_end_ts IS NOT NULL
           AND l.open_quality='BRACKETED' AND l.counter_regressed=0
           AND l.opened_max_ts>=?
         ORDER BY l.opened_max_ts,l.lifecycle_id",
        [since],
    )?;
    let range = |life: &Value| {
        (
            life.int("opened_min_ts").div_euclid(PERIOD) * PERIOD,
            life.int("rec_window_end_ts").div_euclid(PERIOD) * PERIOD,
        )
    };
    let fetched = coverage(conn, cfg, rows.iter().map(range))?;
    let mut output = Vec::new();
    for life in rows {
        if life["rec_item_id"] != life["item_id"] {
            continue;
        }
        let (Some(limit), Some(remaining)) = (
            life["rec_buy_limit"].as_i64(),
            life["rec_remaining_limit"].as_i64(),
        ) else {
            continue;
        };
        let (start, stop) = range(&life);
        if !covered(&fetched, start, stop) {
            continue;
        }
        let shown = life["rec_shown_ts"]
            .as_i64()
            .filter(|&t| t != 0)
            .unwrap_or_else(|| life.int("opened_min_ts"));
        let last = (life.int("rec_window_end_ts") - shown - 1)
            .div_euclid(BUY_LIMIT_WINDOW_S)
            .max(0);
        let mut volumes = BTreeMap::<i64, i64>::new();
        let mut stmt=conn.prepare_cached(
            "SELECT ts,low_vol FROM bucket_5m WHERE item_id=? AND ts>=? AND ts<? AND avg_low<=? ORDER BY ts")?;
        let mut trades = stmt.query([life.int("item_id"), start, stop, life.int("limit_price")])?;
        while let Some(row) = trades.next()? {
            let segment = (row.get::<_, i64>(0)? - shown)
                .div_euclid(BUY_LIMIT_WINDOW_S)
                .clamp(0, last);
            let volume = volumes.entry(segment).or_default();
            *volume = volume.checked_add(row.get(1)?).ok_or(Error::Overflow)?;
        }
        let mut crossing = 0i64;
        for (index, volume) in volumes {
            let cap = if index == 0 {
                limit.min(remaining)
            } else {
                limit
            };
            crossing = crossing
                .checked_add(volume.min(cap))
                .ok_or(Error::Overflow)?;
        }
        let filled = life.int("window_filled_qty");
        if crossing <= 0 || filled > crossing {
            continue;
        }
        output.push(json!({"lifecycle_id":life["lifecycle_id"],"item_id":life["item_id"],"tier":band(&life),
            "filled":filled,"crossing":crossing,"match":life["attribution_status"],
            "price_override":life.yes("price_override"),"quantity_override":life.yes("quantity_override")}));
    }
    Ok(output)
}

pub fn resting_capture_samples(conn: &Connection, cfg: &Config, now: i64) -> Result<Vec<Value>> {
    let since = cfg
        .model_epoch
        .max(now.saturating_sub(cfg.retention_5m_days.saturating_mul(86400)));
    let rows = many(
        conn,
        "SELECT * FROM offer_lifecycles
         WHERE open_quality='BRACKETED' AND opened_max_ts-opened_min_ts<=?
           AND opened_max_ts>=? AND opened_max_ts<=?
         ORDER BY opened_max_ts,lifecycle_id",
        [FILL_TIME_QUALITY_S, since, now],
    )?;
    let mut windows = Vec::new();
    let mut query = conn.prepare_cached(
        "SELECT qty_delta,interval_high_ts,interval_low_ts FROM offer_fill_events WHERE lifecycle_id=?
         ORDER BY interval_high_ts,event_id",
    )?;
    for life in rows {
        let fills = query
            .query_map([life.int("lifecycle_id")], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let opened = life.int("opened_max_ts");
        let total = life.int("total_quantity");
        let mut end = life.int("last_observed_ts");
        let mut filled = 0;
        for &(qty, at, low) in &fills {
            filled += qty;
            if filled >= total {
                // Completed during an absence: the order was done at some unknown time in
                // it, so neither that fill nor the market volume of the gap counts.
                end = end.min(if at - low > FILL_TIME_QUALITY_S {
                    low
                } else {
                    at
                });
                break;
            }
        }
        // Instantly completed offers contain no information on resting fills.
        if fills
            .iter()
            .filter(|(_, t, _)| *t <= opened)
            .map(|(q, _, _)| q)
            .sum::<i64>()
            >= total
        {
            continue;
        }
        let start = life.int("opened_min_ts").div_euclid(PERIOD) * PERIOD;
        let stop = (end.div_euclid(PERIOD) + 1).min(now.div_euclid(PERIOD)) * PERIOD;
        if stop <= start {
            continue;
        }
        let filled = fills
            .iter()
            .filter(|(_, t, _)| *t <= end.min(stop))
            .map(|(q, _, _)| q)
            .sum::<i64>();
        windows.push((life, start, stop, filled));
    }
    let fetched = coverage(conn, cfg, windows.iter().map(|(_, a, b, _)| (*a, *b)))?;
    let mut output = Vec::new();
    for (life, start, stop, filled) in windows {
        if !covered(&fetched, start, stop) {
            continue;
        }
        let buy = life["side"] == "BUY";
        let sql = if buy {
            "SELECT coalesce(sum(low_vol),0) FROM bucket_5m WHERE item_id=? AND ts>=? AND ts<? AND avg_low<=?"
        } else {
            "SELECT coalesce(sum(high_vol),0) FROM bucket_5m WHERE item_id=? AND ts>=? AND ts<? AND avg_high>=?"
        };
        let crossing: i64 = conn.prepare_cached(sql)?.query_row(
            [life.int("item_id"), start, stop, life.int("limit_price")],
            |r| r.get(0),
        )?;
        output.push(json!({"lifecycle_id":life["lifecycle_id"],"item_id":life["item_id"],"side":if buy{"buy"}else{"sell"},
            "tier":band(&life),"filled":filled,"crossing":crossing,"open":life["state"]=="OPEN"}));
    }
    Ok(output)
}
