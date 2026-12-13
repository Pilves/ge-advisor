//! Snapshot fallback for the compact summary, plus the Profit page's
//! event-only view. Keep database access separate from the pure GP arithmetic.
use std::collections::{BTreeMap, BTreeSet};

use ge_core::{filters::TRADEABLE_BOND, tax::tax};
use ge_store::reference_data;
use indexmap::IndexMap;
use jiff::Timestamp;
use rusqlite::{Connection, OptionalExtension};
use serde_json::{Value, json};

use super::{PROFIT_PERIOD_S, name, names};
use crate::{
    Error, Result, ge_events,
    offer_ledger::average_price,
    profit::{
        self, BUCKET_S, DirectPrices, Families, Flow, MARK_MAX_AGE_S, Market, Marks, Positions,
        Stock, TwoSided, checked, ratio,
    },
    wire::{Fields, many},
};

fn local_midnight(ts: i64, zone: &str) -> Result<i64> {
    Ok(Timestamp::from_second(ts)?
        .in_tz(zone)?
        .start_of_day()?
        .timestamp()
        .as_second())
}

fn flip_window(pairs: &[Value], start: i64) -> Result<Value> {
    let mut trips = BTreeSet::new();
    let mut time = vec![];
    let (mut gp, mut units, mut unpriced) = (0i128, 0i128, 0i128);
    for p in pairs.iter().filter(|p| p.int("sold_ts") > start) {
        let qty = i128::from(p.int("quantity"));
        let Some(profit) = p["realised_profit_gp"].as_i64() else {
            unpriced += qty;
            continue;
        };
        units += qty;
        gp += i128::from(profit);
        trips.insert(p["buy_lifecycle"].as_i64());
        time.push((start.max(p.int("buy_opened_ts")), p.int("sold_ts")));
    }
    time.sort();
    let (mut elapsed, mut previous) = (0, start);
    for (a, b) in time {
        elapsed += (b - previous.max(a)).max(0);
        previous = previous.max(b);
    }
    Ok(
        json!({"start_ts":start,"profit_gp":checked(gp)?,"units":checked(units)?,
        "round_trips":trips.len(),"unpriced_units":checked(unpriced)?,"elapsed_s":elapsed,
        "gp_per_hour":(elapsed!=0).then(||ratio(gp*3600,elapsed.into()))}),
    )
}

/// Profit from paired units after tax. Units with no known basis or
/// proceeds remain visible as unpriced and never count towards profit.
pub fn flip_profit(conn: &Connection, now: i64, tz: &str) -> Result<Value> {
    let today = local_midnight(now, tz)?;
    let week = now - PROFIT_PERIOD_S;
    let first = week.min(today);
    let exact = ge_events::active(conn)?;
    let pairs = if exact {
        ge_events::trip_rows(conn, first, now)?
    } else {
        many(
            conn,
            "SELECT p.item_id, p.quantity, p.buy_cost_gp, p.sell_gross_gp, p.sell_tax_gp,
               CASE WHEN p.item_id != ? THEN p.realised_profit_gp END AS realised_profit_gp,
               se.interval_high_ts AS sold_ts,
               se.lifecycle_id AS sell_lifecycle, be.lifecycle_id AS buy_lifecycle,
               bl.opened_max_ts AS buy_opened_ts
        FROM offer_fill_pairs p
        JOIN offer_fill_events se ON se.event_id = p.sell_event_id
        JOIN offer_fill_events be ON be.event_id = p.buy_event_id
        JOIN offer_lifecycles bl ON bl.lifecycle_id = be.lifecycle_id
        WHERE se.interval_high_ts > ? AND se.interval_high_ts <= ?",
            [TRADEABLE_BOND, first, now],
        )?
    };
    #[derive(Default)]
    struct Item {
        gp: i128,
        units: i128,
        gross: i128,
        tax: i128,
        cost: i128,
        trips: BTreeSet<(Option<i64>, Option<i64>)>,
    }
    // Profit ties retain first-sale order.
    let mut items = IndexMap::<i64, Item>::new();
    for p in pairs.iter().filter(|p| p.int("sold_ts") > week) {
        let Some(gp) = p["realised_profit_gp"].as_i64() else {
            continue;
        };
        let item = items.entry(p.int("item_id")).or_default();
        item.gp += i128::from(gp);
        item.units += i128::from(p.int("quantity"));
        item.gross += i128::from(p.int("sell_gross_gp"));
        item.tax += i128::from(p.int("sell_tax_gp"));
        item.cost += i128::from(p.int("buy_cost_gp"));
        item.trips
            .insert((p["buy_lifecycle"].as_i64(), p["sell_lifecycle"].as_i64()));
    }
    let names = names(conn)?;
    let mut by_item = Vec::new();
    for (id, item) in items {
        by_item.push(json!({"item_id":id,"name":name(&names,id),"profit_gp":checked(item.gp)?,
            "units":checked(item.units)?,"gross_gp":checked(item.gross)?,"tax_gp":checked(item.tax)?,
            "cost_gp":checked(item.cost)?,"round_trips":item.trips.len()}));
    }
    by_item.sort_by_key(|r| std::cmp::Reverse(r.int("profit_gp")));
    let liquidations = if exact {
        ge_events::liquidations(conn, week, now)?
    } else {
        liquidations(conn, week, now)?
    };
    Ok(
        json!({"as_of":now,"today":flip_window(&pairs,today)?,"last_7_days":flip_window(&pairs,week)?,
        "per_item":by_item,"liquidations":liquidations}),
    )
}

fn liquidations(conn: &Connection, start: i64, now: i64) -> Result<Value> {
    let exempt = reference_data::load_tax_exempt();
    let (mut units, mut unknown, mut net) = (0i128, 0i128, 0i128);
    for row in many(
        conn,
        "SELECT l.item_id, e.qty_delta, e.spent_delta, e.spend_known,
               coalesce(sum(p.quantity), 0) AS paired,
               coalesce(sum(p.sell_gross_gp), 0) AS paired_gross
        FROM offer_fill_events e
        JOIN offer_lifecycles l USING (lifecycle_id)
        LEFT JOIN offer_fill_pairs p ON p.sell_event_id = e.event_id
        WHERE l.side = 'SELL' AND e.interval_high_ts > ? AND e.interval_high_ts <= ?
        GROUP BY e.event_id",
        [start, now],
    )? {
        let left = i128::from(row.int("qty_delta") - row.int("paired"));
        if left <= 0 {
            continue;
        }
        units += left;
        if !row.yes("spend_known") {
            unknown += left;
            continue;
        }
        let gross = row.int("spent_delta") - row.int("paired_gross");
        let unit = tax(
            average_price(row.int("spent_delta"), row.int("qty_delta")),
            exempt.contains(&row.int("item_id")),
        );
        net += i128::from(gross) - i128::from(unit) * left;
    }
    Ok(
        json!({"units":checked(units)?,"net_proceeds_gp":checked(net)?,"unknown_units":checked(unknown)?}),
    )
}

/// Cost attached to units as they enter and leave held stock. Forgetting
/// removes the basis from the curve without booking an artificial loss.
const COST_FLOWS: &str = "
    SELECT ts, item_id, qty, gp AS cost FROM event_fills WHERE side = 'buy' AND gp_known = 1
    UNION ALL
    SELECT sold_ts, item_id, -qty, -cost_gp FROM event_trips WHERE cost_gp IS NOT NULL
    UNION ALL
    SELECT ts, item_id, CASE kind WHEN 'created' THEN qty ELSE -qty END,
           CASE kind WHEN 'created' THEN cost_gp ELSE -cost_gp END
    FROM event_decant_lots WHERE cost_gp IS NOT NULL
    UNION ALL
    SELECT (f.value ->> 't') / 1000, f.value ->> 'item_id', -(f.value ->> 'qty'),
           -(f.value ->> 'cost')
    FROM event_ledger_state s, json_each(s.state_json, '$.forgotten') f
    WHERE f.value ->> 'cost' IS NOT NULL";

fn positions(conn: &Connection, period: i64, now: i64) -> Result<(Positions, Vec<Flow>)> {
    let opening = conn
        .prepare_cached(&format!(
            "SELECT item_id,sum(qty),sum(cost) FROM ({COST_FLOWS})
        WHERE ts < ? GROUP BY item_id HAVING sum(qty)>0"
        ))?
        .query_map([period], |r| Ok((r.get(0)?, (r.get(1)?, r.get(2)?))))?
        .collect::<rusqlite::Result<_>>()?;
    let flows = conn
        .prepare_cached(&format!(
            "SELECT ts,item_id,qty,cost FROM ({COST_FLOWS})
        WHERE ts >= ? AND ts <= ? ORDER BY ts"
        ))?
        .query_map([period, now], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
        })?
        .collect::<rusqlite::Result<_>>()?;
    Ok((opening, flows))
}

fn instant_sell_marks(
    conn: &Connection,
    start: i64,
    end: i64,
    opening: &Positions,
    flows: &[Flow],
) -> Result<Marks> {
    let mut windows: BTreeMap<i64, (i64, i64, i128)> = opening
        .iter()
        .map(|(&id, &(qty, _))| (id, (start, start, i128::from(qty))))
        .collect();
    for &(ts, id, qty, _) in flows {
        let w = windows.entry(id).or_insert((ts, ts, 0));
        w.1 = ts;
        w.2 += i128::from(qty);
    }
    let mut prior = conn.prepare_cached(
        "SELECT ts,avg_low FROM bucket_5m WHERE item_id=? AND avg_low IS NOT NULL
                   AND ts <= ? AND ts > ? ORDER BY ts DESC LIMIT 1",
    )?;
    let mut during = conn.prepare_cached(
        "SELECT ts,avg_low FROM bucket_5m WHERE item_id=? AND avg_low IS NOT NULL
                   AND ts > ? AND ts <= ? ORDER BY ts",
    )?;
    let mut marks = Marks::new();
    let price = |r: &rusqlite::Row<'_>| Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)? as i64));
    for (item, (first, last, qty)) in windows {
        let begin = first - BUCKET_S;
        let stop = if qty > 0 { end } else { last };
        let mut points = vec![];
        if let Some(p) = prior
            .query_row([item, begin, begin - MARK_MAX_AGE_S], price)
            .optional()?
        {
            points.push(p);
        }
        for row in during.query_map([item, begin, stop - BUCKET_S], price)? {
            points.push(row?);
        }
        marks.insert(item, points);
    }
    Ok(marks)
}

fn family_marks(
    conn: &Connection,
    start: i64,
    end: i64,
    marks: &mut Marks,
) -> Result<(Families, TwoSided)> {
    let mut families = Families::new();
    for family in reference_data::load_item_families()
        .iter()
        .filter(|f| f.reversible)
    {
        if !family.items.iter().any(|m| marks.contains_key(&m.item_id)) {
            continue;
        }
        let doses: BTreeMap<_, _> = family.items.iter().map(|m| (m.item_id, m.doses)).collect();
        for &id in doses.keys() {
            families.insert(id, doses.clone());
        }
    }
    let mut sided = TwoSided::new();
    let mut query = conn.prepare_cached(
        "SELECT ts,avg_low,avg_high FROM bucket_5m
        WHERE item_id=? AND ts > ? AND ts <= ? ORDER BY ts",
    )?;
    for &id in families.keys() {
        let (mut prices, mut both) = (vec![], vec![]);
        let mut rows = query.query([id, start - BUCKET_S - MARK_MAX_AGE_S, end - BUCKET_S])?;
        while let Some(row) = rows.next()? {
            if let Some(low) = row.get::<_, Option<f64>>(1)? {
                let ts = row.get(0)?;
                prices.push((ts, low as i64));
                if row.get::<_, Option<f64>>(2)?.is_some() {
                    both.push(ts);
                }
            }
        }
        marks.insert(id, prices);
        sided.insert(id, both);
    }
    Ok((families, sided))
}

fn going_asks(conn: &Connection, stock: &Stock, now: i64) -> Result<DirectPrices> {
    let mut asks = DirectPrices::new();
    let mut query = conn.prepare_cached(
        "SELECT avg_high FROM bucket_5m WHERE item_id=? AND avg_high IS NOT NULL
        AND ts <= ? AND ts > ? ORDER BY ts DESC LIMIT 1",
    )?;
    for &item in stock.keys() {
        if let Some(p) = query
            .query_row(
                [item, now - BUCKET_S, now - BUCKET_S - MARK_MAX_AGE_S],
                |r| r.get::<_, f64>(0),
            )
            .optional()?
            && p as i64 > 1
        {
            asks.insert(item, p as i64 - 1);
        }
    }
    Ok(asks)
}

fn bought_here(
    conn: &Connection,
    period: i64,
    now: i64,
    complete_to: i64,
    lots: &[Value],
    values: &BTreeMap<i64, profit::Unit>,
) -> Result<Vec<Value>> {
    let mut held_by_offer = BTreeMap::<i64, Option<i128>>::new();
    for lot in lots {
        let (Some(offer), Some(cost)) = (lot["buy_offer_id"].as_i64(), lot["cost_gp"].as_i64())
        else {
            continue;
        };
        let gp = held_by_offer.entry(offer).or_insert(Some(0));
        match values.get(&lot.int("item_id")) {
            None => *gp = None,
            Some(unit) => {
                if let Some(gp) = gp {
                    *gp +=
                        i128::from(profit::market_value(unit, lot.int("qty"))?) - i128::from(cost);
                }
            }
        }
    }
    let mut buys = many(
        conn,
        "SELECT o.offer_id, o.item_id, o.total, o.placed_ts,
                   coalesce(o.cleared_ts, ?) - o.placed_ts AS slot_s,
                   coalesce(l.status, 'unknown') AS status, l.rec_bid, l.rec_ask, l.rec_qty,
                   l.expected_sold_qty, l.forecast_json IS NOT NULL AS sampled_forecast,
                   coalesce(t.qty, 0) AS qty_sold, coalesce(t.cost, 0) AS cost_gp,
                   coalesce(t.profit, 0) AS profit_gp
            FROM event_offers o
            LEFT JOIN event_offer_links l USING (offer_id)
            LEFT JOIN (
                SELECT buy_offer_id, sum(qty) AS qty, sum(cost_gp) AS cost,
                       sum(profit_gp) AS profit
                FROM event_trips WHERE profit_gp IS NOT NULL AND sold_ts > ? AND sold_ts <= ?
                GROUP BY buy_offer_id
            ) t ON t.buy_offer_id = o.offer_id
            WHERE o.side = 'buy' AND o.placed_ts > ? AND o.placed_ts <= ?
            ORDER BY o.placed_ts, o.offer_id",
        [complete_to, period, now, period, now],
    )?;
    for buy in &mut buys {
        let held = held_by_offer
            .get(&buy.int("offer_id"))
            .copied()
            .unwrap_or(Some(0));
        buy["held_gp"] = json!(held.map(checked).transpose()?);
    }
    Ok(buys)
}

fn plan(buys: &[Value], tz: &str, exempt: &BTreeSet<i64>) -> Result<Value> {
    let mut planned = vec![];
    let mut legacy = BTreeMap::<String, usize>::new();
    let mut unforecast = 0;
    for b in buys.iter().filter(|b| b["status"] == "app") {
        if b["expected_sold_qty"].is_null() {
            unforecast += 1;
            continue;
        }
        let day = Timestamp::from_second(b.int("placed_ts"))?
            .in_tz(tz)?
            .date()
            .to_string();
        if !b.yes("sampled_forecast") {
            *legacy.entry(day.clone()).or_default() += 1;
        }
        let mut row = b.clone();
        row["day"] = json!(day);
        row["exempt"] = json!(exempt.contains(&b.int("item_id")));
        planned.push(row);
    }
    let mut plan = profit::plan_outcome(&planned)?;
    plan["first_ts"] = json!(planned.first().map(|b| b.int("placed_ts")));
    plan["legacy_by_day"] = json!(legacy);
    plan["unforecast"] = json!(unforecast);
    Ok(plan)
}

/// Both time windows use the same event ledger and curve. The clock on
/// an open session extends only to the last observed login/snapshot.
pub fn profit_report(conn: &Connection, now: i64, tz: &str, ge: Option<&Value>) -> Result<Value> {
    let (first, last): (Option<i64>, Option<i64>) = conn.query_row(
        "SELECT min(t_ms),max(t_ms) FROM ge_bridge_events",
        [],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;
    let (Some(first), Some(last), Some(lots)) = (first, last, ge_events::held_lots(conn)?) else {
        return Ok(json!({"empty":true,"events":first.is_some()}));
    };
    let (log_start, last) = (first / 1000, last / 1000);
    let covered = conn
        .query_row("SELECT covered_to FROM ge_bridge_event_cursor", [], |r| {
            r.get::<_, Option<i64>>(0)
        })
        .optional()?
        .flatten()
        .unwrap_or(0);
    let complete_to = now.min(last.max(covered));
    let seen = ge
        .filter(|s| s.yes("logged_in"))
        .map_or(0, |s| s.int("saved_at"));
    let period = now.min(log_start.max(now - PROFIT_PERIOD_S));
    let today = local_midnight(now, tz)?;
    let exempt = reference_data::load_tax_exempt();
    let names = names(conn)?;
    let marks = conn
        .prepare_cached(
            "SELECT t_ms / 1000, type,
           (SELECT max(p.t_ms) / 1000 FROM ge_bridge_events p WHERE p.t_ms < e.t_ms)
         FROM ge_bridge_events e WHERE type IN ('start','login','logout')
         ORDER BY t_ms,event_id",
        )?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let sessions = profit::logged_in(marks, now.min(last.max(seen)));
    let pieces = many(
        conn,
        "SELECT item_id,qty,lot_id,buy_offer_id,cost_gp,gross_gp,profit_gp,bought_ts,
                   buy_placed_ts,sold_ts
            FROM event_trips WHERE sold_ts>? AND sold_ts<=?
            ORDER BY sold_ts,sell_fill_id,seq",
        [period, now],
    )?;
    let slots = conn
        .prepare_cached(
            "SELECT coalesce(placed_ts,first_ts), coalesce(cleared_ts,?) FROM event_offers
        WHERE cleared_ts IS NULL OR cleared_ts>?",
        )?
        .query_map([complete_to, period], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let (opening, flows) = positions(conn, period, now)?;
    let mut marks = instant_sell_marks(conn, period, now, &opening, &flows)?;
    let (families, two_sided) = family_marks(conn, period, now, &mut marks)?;
    let market = Market {
        marks: &marks,
        exempt,
        families: &families,
        two_sided: &two_sided,
    };
    let sales: Vec<_> = pieces
        .iter()
        .filter_map(|p| Some((p.int("sold_ts"), p["profit_gp"].as_i64()?)))
        .collect();
    let curve = profit::equity_curve(period, now, &opening, &flows, &sales, &market)?;
    let window = |start: i64| -> Result<Value> {
        let (mut realised, mut units, mut unpriced) = (0i128, 0i128, 0i128);
        let mut chosen = vec![];
        for p in pieces.iter().filter(|p| p.int("sold_ts") > start) {
            if let Some(gp) = p["profit_gp"].as_i64() {
                realised += i128::from(gp);
                units += i128::from(p.int("qty"));
                chosen.push(p);
            } else if !p["lot_id"].is_null() {
                unpriced += i128::from(p.int("qty"));
            }
        }
        let realised = checked(realised)?;
        let logged = profit::seconds_within(&sessions, start, now);
        let slot = profit::seconds_within(&slots, start, now);
        let part = profit::since(&curve, start)?;
        let marked = *part
            .marked
            .last()
            .ok_or(Error::Corrupt("empty profit curve"))?;
        let by_offer = profit::trips(chosen)?;
        Ok(
            json!({"start_ts":start.max(log_start),"realised_gp":realised,"units":checked(units)?,
            "unpriced_units":checked(unpriced)?,"logged_in_s":logged,"gp_per_hour":profit::per_hour(realised,logged),
            "marked_gp":marked,"gp_per_hour_marked":profit::per_hour(marked,logged),
            "slot_s":slot,"gp_per_slot_hour":profit::per_hour(realised,slot),
            "trips":profit::trip_summary(by_offer.values().map(|t|t.profit_gp))?,
            "drawdown_gp":profit::drawdown(&part.realised)?,"drawdown_marked_gp":profit::drawdown(&part.marked)?,
            "liquidations":ge_events::liquidations(conn,start,now)?}),
        )
    };
    let mut stock = Stock::new();
    let mut held = BTreeMap::<i64, i64>::new();
    let mut recent = BTreeSet::new();
    for lot in &lots {
        let id = lot.int("item_id");
        let qty = lot.int("qty");
        stock
            .entry(id)
            .or_default()
            .push((qty, lot["cost_gp"].as_i64()));
        let units = held.entry(id).or_default();
        *units = units.checked_add(qty).ok_or(Error::Overflow)?;
        if lot.int("bought_ts") > period {
            recent.insert(id);
        }
    }
    let values = stock
        .keys()
        .filter_map(|&id| Some((id, market.unit_value(id, now)?)))
        .collect();
    let asks = going_asks(conn, &stock, now)?;
    // With family marks provided, unsold() uses those unit values even
    // for items priced directly. There is no second fallback to a stale bid.
    let unsold = profit::unsold(&stock, &DirectPrices::new(), &asks, exempt, Some(&values))?;
    let buys = bought_here(conn, period, now, complete_to, &lots, &values)?;
    let mut items = profit::per_item(&pieces, &held)?;
    let sold: BTreeSet<_> = items.iter().map(|r| r.int("item_id")).collect();
    for id in recent.difference(&sold) {
        items.push(
            json!({"item_id":id,"profit_gp":0,"units":0,"cost_gp":0,"round_trips":0,
            "margin":null,"median_min":null,"held":held[id]}),
        );
    }
    items.sort_by_key(|r| (std::cmp::Reverse(r.int("profit_gp")), r.int("item_id")));
    let mut trips = profit::recent_trips(&profit::trips(&pieces)?)?;
    for r in items.iter_mut().chain(&mut trips) {
        r["name"] = json!(name(&names, r.int("item_id")));
    }
    Ok(
        json!({"empty":false,"as_of":now,"log":{"start_ts":log_start,"complete_to":complete_to,
        "current":ge_events::active(conn)?},"today":window(today)?,"period":window(period)?,
        "curve":curve,"unsold":unsold,"picks":profit::by_pick(&buys)?,"plan":plan(&buys,tz,exempt)?,
        "items":items,"trips":trips}),
    )
}

pub const SILENT_MIN_S: i64 = 5 * 60;
pub const GAP_WINDOW_S: i64 = 24 * 3600;

/// Merge silent restarts with slot changes that had no intervening event.
/// A missed offer takes priority when the stretches overlap.
pub fn log_gaps(conn: &Connection, now: i64) -> Result<Vec<Value>> {
    let since = now - GAP_WINDOW_S;
    let previous = |t_ms: i64| -> Result<Option<i64>> {
        Ok(conn
            .prepare_cached(
                "SELECT t_ms FROM ge_bridge_events WHERE t_ms<?
            ORDER BY t_ms DESC,event_id DESC LIMIT 1",
            )?
            .query_row([t_ms], |r| r.get(0))
            .optional()?)
    };
    let mut open = conn
        .query_row(
            "SELECT type FROM ge_bridge_events WHERE t_ms<? AND type IN ('start','login','logout')
        ORDER BY t_ms DESC,event_id DESC LIMIT 1",
            [since * 1000],
            |r| r.get::<_, String>(0),
        )
        .optional()?
        .is_some_and(|s| s != "logout");
    let mut found = vec![];
    let mut events = conn.prepare_cached(
        "SELECT t_ms,type FROM ge_bridge_events WHERE t_ms BETWEEN ? AND ?
        AND type IN ('start','login','logout') ORDER BY t_ms,event_id",
    )?;
    let mut rows = events.query([since * 1000, now * 1000])?;
    while let Some(row) = rows.next()? {
        let t = row.get::<_, i64>(0)?;
        if row.get::<_, String>(1)? == "logout" {
            open = false;
            continue;
        }
        if open
            && let Some(before) = previous(t)?
            && t - before >= SILENT_MIN_S * 1000
        {
            found.push((before / 1000, t / 1000, false));
        }
        open = true;
    }
    let mut changes = conn.prepare_cached(
        "SELECT slot,cleared_ts FROM event_offers
        WHERE unobserved=1 AND cleared_ts BETWEEN ? AND ?",
    )?;
    let mut rows = changes.query([since, now])?;
    while let Some(row) = rows.next()? {
        let slot = row.get::<_, i64>(0)?;
        let cleared = row.get::<_, i64>(1)?;
        let revealed = conn
            .prepare_cached(
                "SELECT t_ms FROM ge_bridge_events WHERE t_ms<? AND type IN ('start','login')
            ORDER BY t_ms DESC,event_id DESC LIMIT 1",
            )?
            .query_row([(cleared + 1) * 1000], |r| r.get::<_, i64>(0))
            .optional()?;
        let quiet = revealed.map(previous).transpose()?.flatten();
        let slot_last = conn
            .prepare_cached(
                "SELECT t_ms FROM ge_bridge_events WHERE t_ms<? AND slot=?
            ORDER BY t_ms DESC,event_id DESC LIMIT 1",
            )?
            .query_row([cleared * 1000, slot], |r| r.get::<_, i64>(0))
            .optional()?;
        found.push((
            quiet.max(slot_last).map_or(cleared, |t| t / 1000),
            cleared,
            true,
        ));
    }
    found.sort();
    let mut merged = Vec::<(i64, i64, bool)>::new();
    for (a, b, missed) in found {
        if let Some(last) = merged.last_mut()
            && a <= last.1
        {
            last.1 = last.1.max(b);
            last.2 |= missed;
        } else {
            merged.push((a, b, missed));
        }
    }
    Ok(merged
        .into_iter()
        .rev()
        .map(|(start, end, missed)| json!({"start":start,"end":end,"missed":missed}))
        .collect())
}
