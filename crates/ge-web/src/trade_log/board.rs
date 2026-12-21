//! Occupied GE slots. Reconcile collection counters and backing lots,
//! then reserve the carried cash for bid raises in slot order.
use std::collections::{BTreeMap, BTreeSet};

use ge_core::{
    end_of_session::cancel_cash,
    features::BUCKET_5M,
    filters::resale_supported,
    overnight::execution_schedule,
    placement::HORIZON_S,
    positions::{market_ask, probable_fill},
    tax::checked_break_even_ask,
    verdict::{
        Call, SELL_PATIENCE_S, SlotInput, fund_bid_raise, is_finished, last_reach, life_ends_at,
        slot_call,
    },
};
use ge_ledger::{Fields, bridge_views, calibration, ge_bridge, ge_events, offer_ledger};
use ge_store::{db::row_value, quality, settings};
use rusqlite::{Connection, OptionalExtension};
use serde_json::{Value, json};

use super::{
    Snapshot, ceil_div, checked,
    holdings::{is_relist, quoted_ask},
    item_name,
};
use crate::{Error, Result};

fn slot_buy_offer(conn: &Connection, slot: &Value) -> Result<Option<i64>> {
    Ok(conn
        .prepare_cached(
            "SELECT offer_id FROM event_offers WHERE slot=? AND side='buy' AND item_id=?
        AND price=? AND total=? AND cleared_ts IS NULL ORDER BY offer_id DESC LIMIT 1",
        )?
        .query_row(
            [
                slot.int("slot"),
                slot.int("item_id"),
                slot.int("price"),
                slot.int("qty"),
            ],
            |r| r.get(0),
        )
        .optional()?)
}

fn test_until(conn: &Connection, offer: i64) -> Result<Option<i64>> {
    let placed = conn
        .prepare_cached(
            "SELECT o.placed_ts FROM event_offer_links l JOIN event_offers o USING (offer_id)
        WHERE l.offer_id=? AND l.bid_test=1",
        )?
        .query_row([offer], |r| r.get::<_, Option<i64>>(0))
        .optional()?
        .flatten();
    Ok(placed.map(|t| t + HORIZON_S))
}

fn window_end(snap: &Snapshot<'_>, offer: i64) -> Result<Option<i64>> {
    let row = snap
        .conn
        .prepare_cached(
            "SELECT l.shown_ts, (SELECT e.window_end_ts FROM recommendation_exposures e
        WHERE e.rec_id=l.rec_id AND e.shown_ts=l.shown_ts) FROM event_offer_links l
        WHERE l.offer_id=? AND l.status='app' AND l.mode='overnight'",
        )?
        .query_row([offer], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, Option<i64>>(1)?))
        })
        .optional()?;
    let Some((shown, until)) = row else {
        return Ok(None);
    };
    if until.is_some() {
        return Ok(until);
    }
    let params = settings::load_params("overnight");
    let schedule = execution_schedule(
        shown,
        params.horizon_h,
        params.play_start_h,
        params.play_end_h,
        &snap.cfg.display_tz,
    )?;
    Ok(Some(schedule.buy_end_at))
}

/// A missing market interval makes the crossing estimate unknown. Bound
/// the work by actual rows, even for an old offline snapshot.
fn crossing_since(
    snap: &Snapshot<'_>,
    item: i64,
    side: &str,
    price: i64,
    since: i64,
) -> Result<Option<(i64, i64)>> {
    let start = ceil_div(since, BUCKET_5M) * BUCKET_5M;
    let fetched = snap
        .conn
        .prepare_cached(
            "SELECT ts FROM fetch_log WHERE endpoint='5m' AND n_items>0
        AND ts>=? AND ts<=? ORDER BY ts",
        )?
        .query_map([start, snap.now - BUCKET_5M], |r| r.get::<_, i64>(0))?
        .collect::<rusqlite::Result<BTreeSet<_>>>()?;
    let Some(&last) = fetched.last() else {
        return Ok(None);
    };
    let stop = last + BUCKET_5M;
    if ceil_div(stop - start, BUCKET_5M) > fetched.len() as i64 {
        return Ok(None);
    }
    let suspects = quality::suspect_buckets(snap.conn, "5m", start, stop, snap.cfg.suspect_share)?;
    if (start..stop)
        .step_by(BUCKET_5M as usize)
        .any(|ts| !fetched.contains(&ts) || suspects.contains(&ts))
    {
        return Ok(None);
    }
    let mut query = snap.conn.prepare_cached(
        "SELECT avg_high,high_vol,avg_low,low_vol FROM bucket_5m
        WHERE item_id=? AND ts>=? AND ts<?",
    )?;
    let mut rows = query.query([item, start, stop])?;
    let mut volume = 0i128;
    while let Some(row) = rows.next()? {
        if side == "buy"
            && row
                .get::<_, Option<f64>>(2)?
                .is_some_and(|p| p <= price as f64)
        {
            volume += i128::from(row.get::<_, i64>(3)?);
        } else if side == "sell"
            && row
                .get::<_, Option<f64>>(0)?
                .is_some_and(|p| p >= price as f64)
        {
            volume += i128::from(row.get::<_, i64>(1)?);
        }
    }
    Ok(Some((checked(volume)?, stop)))
}

pub fn apply_holding_watch(mut row: Value, watched_ids: &BTreeSet<i64>) -> Value {
    if !watched_ids.contains(&row.int("item_id")) {
        return row;
    }
    if row["action"] == "list" {
        row["action"] = json!("collect");
        row["listing_qty"] = json!(0);
        for field in [
            "action_price",
            "action_qty",
            "unit_profit",
            "total_gp",
            "exit_price",
            "basis",
            "note",
        ] {
            row[field] = Value::Null;
        }
        row["reasons"] = json!(["Kept for later."]);
    } else if row["listing_qty"].as_i64().is_some_and(|q| q != 0) {
        row["listing_qty"] = json!(0);
    }
    row
}

fn backing_cost(split: &bridge_views::SplitLots, item: i64) -> Result<(Option<i64>, Option<i64>)> {
    let Some((lots, _, listed)) = split.get(&item) else {
        return Ok((None, None));
    };
    if *listed == 0
        || lots.iter().map(|l| l.qty).sum::<i64>() != *listed
        || lots.iter().any(|l| l.cost_gp.is_none())
    {
        return Ok((None, None));
    }
    let cost: i128 = lots.iter().filter_map(|l| l.cost_gp).map(i128::from).sum();
    let unit = checked((cost + i128::from(*listed) - 1) / i128::from(*listed))?;
    Ok((Some(unit), lots.iter().map(|l| l.bought_ts).min()))
}

pub fn slot_board(snap: &Snapshot<'_>, ge: Option<&Value>) -> Result<Vec<Value>> {
    let Some(ge) = ge else { return Ok(vec![]) };
    let (conn, now) = (snap.conn, snap.now);
    let lifecycles = conn
        .prepare_cached("SELECT * FROM offer_lifecycles WHERE state='OPEN'")?
        .query_map([], |r| {
            let life = row_value(r)?;
            Ok((life.int("slot_index"), life))
        })?
        .collect::<rusqlite::Result<BTreeMap<_, _>>>()?;
    let slots = ge.list("slots");
    let split = bridge_views::split_listed(&bridge_views::open_lots(conn)?, slots);
    let live = ge.yes("fresh");
    let unconfirmed = ge_events::unconfirmed_buys(conn, Some(ge), now)?;
    let mut cash = if ge.yes("cash_known") && !unconfirmed.waiting {
        ge.int("inventory_cash")
    } else {
        0
    };
    let mut captures = None;
    let saved = ge.int("saved_at");
    let older = ge_events::legacy_collections(conn, slots, saved)?;
    let watched = snap.holding_watches.keys().copied().collect();
    let mut occupied = slots
        .iter()
        .filter(|s| s["state"] != "EMPTY")
        .collect::<Vec<_>>();
    occupied.sort_by_key(|s| s.int("slot"));
    let mut board = vec![];
    for slot in occupied {
        let index = slot.int("slot");
        let (item, state) = (slot.int("item_id"), slot.text("state"));
        let buy = offer_ledger::BUY_STATES.contains(&state);
        let side = if buy { "buy" } else { "sell" };
        let life = lifecycles.get(&index).filter(|life| {
            life["item_id"] == item
                && life["limit_price"] == slot["price"]
                && life["total_quantity"] == slot["qty"]
                && life["side"] == if buy { "BUY" } else { "SELL" }
        });
        let lifecycle = life.map(|l| l.int("lifecycle_id"));
        let exempt = snap.exempt.contains(&item);
        let resale = resale_supported(item).is_none();
        let (price, qty, filled, spent) = (
            slot.int("price"),
            slot.int("qty"),
            slot.int("filled"),
            slot.int("spent"),
        );
        let counters = if slot.get("collected_gp").is_some() {
            slot["collected_qty"]
                .as_i64()
                .zip(slot["collected_gp"].as_i64())
        } else {
            older.get(&index).copied()
        };
        let (collected_qty, collected_gp) = counters
            .filter(|&(q, gp)| {
                ge_bridge::plausible_collections(state, price, qty, filled, spent, q, gp)
            })
            .unzip();
        let remaining = qty - filled;
        let placed = life.map_or(saved, |l| l.int("opened_max_ts"));
        let finished = is_finished(state, qty, filled);
        let paid_buy = (buy
            && filled > 0
            && spent > 0
            && i128::from(spent) <= i128::from(price) * i128::from(filled))
        .then(|| ceil_div(spent, filled));
        let (unit_cost, held_since) = if price > 0 && resale && buy && finished {
            (paid_buy, None)
        } else if price > 0 && resale && !buy && !finished {
            backing_cost(&split, item)?
        } else {
            (None, None)
        };
        let last_fill = if let Some(id) = lifecycle {
            // A fill first seen after an absence may be hours old: date it at the last
            // sighting before, so it is neither "just now" nor a new start for patience.
            conn.prepare_cached(
                "SELECT max(CASE WHEN interval_high_ts - interval_low_ts <= ?
                    THEN interval_high_ts ELSE interval_low_ts END)
                 FROM offer_fill_events WHERE lifecycle_id=?",
            )?
            .query_row([offer_ledger::FILL_TIME_QUALITY_S, id], |r| {
                r.get::<_, Option<i64>>(0)
            })?
            // Nothing dates a fill before the offer itself: one first seen part-filled has none.
            .filter(|&t| t >= placed)
        } else {
            None
        };
        let open_buy = buy && !finished;
        let offer = if buy {
            slot_buy_offer(conn, slot)?
        } else {
            None
        };
        let (test, window) = if let Some(id) = offer.filter(|_| open_buy) {
            (test_until(conn, id)?, window_end(snap, id)?)
        } else {
            (None, None)
        };
        let watched_from = placed.max(now - SELL_PATIENCE_S);
        let evidence = SlotInput {
            item_id: Some(item),
            side: side.to_owned(),
            state: state.to_owned(),
            price,
            qty,
            filled,
            spent,
            collected_qty,
            collected_gp,
            placed_at: placed,
            last_fill_at: last_fill,
            now,
            buckets: snap.recent_buckets(item)?,
            latest: snap.latest(item)?,
            stale: snap.recent_ts.is_empty(),
            unit_cost,
            held_since,
            exempt,
            params: snap.params.clone(),
            history: if buy {
                vec![]
            } else {
                snap.buckets_since(item, watched_from - BUCKET_5M)?
            },
            placed_known: life.is_some(),
            quoted_ask: quoted_ask(conn, item, offer.as_slice())?,
            test_until: test,
            window_end: window,
            relist: if snap.params.bank_relist
                && !buy
                && let Some(id) = lifecycle
            {
                is_relist(conn, item, id, price)?
            } else {
                false
            },
        };
        let mut call = slot_call(&evidence)?;
        if open_buy && unconfirmed.changed.contains(&index) {
            call = Call {
                verdict: "stale".into(),
                reasons: vec!["A newer buy event is waiting for the GE slot update.".into()],
                ..Call::default()
            };
        }
        let refund = if open_buy {
            cancel_cash(price, qty, filled, spent, collected_gp)?
        } else {
            0
        };
        let mut raise_cash = 0;
        if live && open_buy && call.action.as_deref() == Some("reprice") {
            (call, raise_cash) = fund_bid_raise(&call, price, refund, cash)?;
            cash -= raise_cash;
        }
        let watch = (!buy && !finished && life.is_some()).then_some(watched_from);
        let ask_paid_at = if watch.is_some() {
            let bars = evidence
                .buckets
                .iter()
                .chain(&evidence.history)
                .copied()
                .collect::<Vec<_>>();
            last_reach(price, placed, now, &bars, evidence.latest).max(last_fill)
        } else {
            None
        };
        let realised = if let Some(id) = lifecycle.filter(|_| !buy && resale) {
            conn.prepare_cached(
                "SELECT sum(p.realised_profit_gp) FROM offer_fill_pairs p
                JOIN offer_fill_events e ON e.event_id=p.sell_event_id WHERE e.lifecycle_id=?",
            )?
            .query_row([id], |r| r.get::<_, Option<i64>>(0))?
        } else {
            None
        };
        let (owned, paid) = if buy {
            (filled - collected_qty.unwrap_or(0), paid_buy)
        } else {
            (if finished { 0 } else { remaining }, unit_cost)
        };
        let estimate = if !live && !finished && price > 0 {
            if captures.is_none() {
                captures = Some(calibration::capture_estimates(
                    conn,
                    now,
                    snap.cfg,
                    snap.params,
                )?);
            }
            let (tiers, summaries) = captures.as_ref().unwrap();
            let capture = tiers
                .get(&item)
                .and_then(|&band| summaries[band]["sides"][side]["estimate"].as_f64())
                .unwrap_or(snap.params.capture);
            let (crossing, through) = crossing_since(snap, item, side, price, saved)?.unzip();
            json!({"estimate":probable_fill(crossing,remaining,capture),"crossing":crossing,"remaining":remaining,
                "capture":capture,"since_ts":saved,"through_ts":through})
        } else {
            Value::Null
        };
        let name = item_name(conn, item)?;
        let listing = if (buy && resale) || (!buy && finished) {
            ((if buy { filled } else { remaining }) - collected_qty.unwrap_or_default()).max(0)
        } else {
            0
        };
        let ends = if open_buy && resale {
            life_ends_at(placed, snap.params, life.is_some(), test, window)
        } else {
            None
        };
        let break_even = paid
            .filter(|_| resale)
            .map(|p| checked_break_even_ask(p, exempt).ok_or(Error::Overflow))
            .transpose()?;
        let market = if owned > 0 && (!buy || resale) {
            market_ask(&evidence.buckets, now)
        } else {
            None
        };
        let mut row = json!({
            "slot":index,"seen":slot["seen"],"side":side,"bond_purchase":buy && !resale,"state":state,
            "item_id":item,"name":name.as_deref().filter(|s|!s.is_empty()).map(str::to_owned).unwrap_or_else(||format!("Item {item}")),
            "catalogued":name.is_some(),"price":price,"qty":qty,"filled":filled,"remaining":remaining,"spent":spent,
            "collected_gp":collected_gp,"listing_qty":listing,"cancel_cash":refund,"raise_cash":raise_cash,
            "avg_price":(filled>0).then(||offer_ledger::average_price(spent,filled)),
            "lifecycle_id":lifecycle,"opened_min_ts":life.map(|l|&l["opened_min_ts"]),
            "opened_max_ts":life.map(|l|&l["opened_max_ts"]),"age_s":life.map(|_|now-placed),
            "snapshot_ts":saved,"snapshot_age_s":now-saved,"live":live,"unit_cost":unit_cost,
            "last_fill_ts":last_fill,"verdict":call.verdict,"ask_watch_from":watch,
            "ask_window_s":watch.map(|t|now-t),"ask_paid_at":ask_paid_at,"life_ends_at":ends,
        });
        let advice = json!({
            "action":call.action,"action_price":call.price,"action_qty":call.qty,"unit_profit":call.unit_profit,
            "total_gp":call.total_gp,"break_even":call.break_even,"collect_gp":call.collect_gp,
            "collect_minimum":call.collect_minimum,"collect_qty":call.collect_qty,"market":call.market,
            "market_age_s":call.market_age_s,"exit_price":call.exit_price,"idle_s":call.idle_s,
            "reasons":call.reasons,"note":call.note,"basis":call.basis,"realised_profit_gp":realised,
            "probable_fill":estimate,"owned":owned>0,"owned_break_even":break_even,"market_15m":market
        });
        row.as_object_mut()
            .unwrap()
            .extend(advice.as_object().unwrap().clone());
        board.push(apply_holding_watch(row, &watched));
    }
    Ok(board)
}
