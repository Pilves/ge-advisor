//! Python-generated differential goldens for the shared positions helpers.
use ge_ledger::{Fields, ge_bridge, holding_watch};
use ge_store::{config::Config, db, market::Period, pulse::Pulse, reference_data, settings};
use ge_web::{
    Result,
    freshness::{self, FRESH, LATE, NONE, STALE},
    trade_log::{self, Snapshot},
};
use serde_json::{Value, json};

fn compare(actual: &Value, expected: &Value, path: &str) {
    match (actual, expected) {
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path} length");
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                compare(a, b, &format!("{path}[{i}]"));
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            for (key, value) in b {
                assert!(a.contains_key(key), "{path} missing {key}");
                compare(&a[key], value, &format!("{path}.{key}"));
            }
            assert_eq!(a.len(), b.len(), "{path} field count");
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}

#[test]
fn plans_calls_and_holdings_match_the_python_views() -> Result<()> {
    let conn = db::connect(":memory:")?;
    db::migrate(&conn)?;
    let cfg = Config::default();
    let exempt = reference_data::load_tax_exempt();
    let pulse = Pulse::default();
    let steps: Vec<Value> = serde_json::from_str(include_str!("trade_views.json"))?;
    for (i, step) in steps.iter().enumerate() {
        if let Some(sql) = step["sql"].as_str() {
            conn.execute(sql, [])?;
        } else if let Some(board) = step.get("board") {
            ge_bridge::save(&conn, board, board.int("saved_at"), Some(&cfg))?;
        } else if let Some(id) = step["watch"].as_i64() {
            holding_watch::save(&conn, id, 1_794_916_813, &cfg)?;
        } else {
            let now = step.int("now");
            let ge = ge_bridge::load(&conn, now)?;
            let mut params = settings::load_params("session");
            params.bank_relist = step.yes("relist");
            let snap = Snapshot::new(&conn, now, &cfg, &params, exempt)?;
            let slots = trade_log::slot_board(&snap, ge.as_ref())?;
            let held = trade_log::holdings_view(&snap, ge.as_ref(), Some(1_000_000))?;
            let mut plans = vec![];
            for (mode, budget, n) in [
                ("session", None, None),
                ("overnight", None, None),
                ("session", Some(500_000), Some(2)),
            ] {
                let board = (mode == "session").then_some(slots.as_slice());
                plans.push(trade_log::plan_context(
                    &conn, now, &cfg, exempt, &params, mode, budget, n, board,
                )?);
            }
            let strip = freshness::strip(&conn, now, &cfg, &pulse, ge.as_ref(), None)?;
            let actual = json!({"slots":slots,"held":held,"plans":plans,"strip":strip,"recent":snap.recent_ts});
            compare(&actual, &step["expected"], &format!("step {i} at {now}"));
        }
    }
    Ok(())
}

#[test]
fn strip_thresholds_and_stale_latest_alerts_are_data_dependent() -> Result<()> {
    let cfg = Config::default();
    let now = 1_795_000_200;
    assert_eq!(freshness::latest_feed(None, 60).state(now as f64), NONE);
    let latest = freshness::latest_feed(Some(now), 60);
    assert_eq!(
        [70, 71, 180, 181].map(|d| latest.state((now + d) as f64)),
        [FRESH, LATE, LATE, STALE]
    );
    for period in [Period::FiveMin, Period::OneHour] {
        let at = now - now % period.seconds() - period.seconds();
        let feed = freshness::bucket_feed(period, Some(at), None, &cfg)?;
        let late = feed.late_at.unwrap();
        let stale = feed.stale_at.unwrap();
        assert_eq!(
            [late, late + 1, stale, stale + 1].map(|t| feed.state(t as f64)),
            [FRESH, LATE, LATE, STALE]
        );
    }
    let prices = [
        freshness::bucket_feed(Period::FiveMin, Some(now - 400), Some(now - 85), &cfg)?,
        freshness::latest_feed(Some(now - 190), 60),
        freshness::bucket_feed(Period::OneHour, Some(now - 4000), Some(now - 370), &cfg)?,
    ];
    let mut ge = json!({"logged_in":false,"checked_at":now,"saved_at":now-600,"slots":[]});
    let game = freshness::game_feed(Some(&ge), Some(now), 15);
    assert_eq!(game.state((now + 86_400) as f64), LATE);
    let quiet = freshness::strip_view(&prices, &game, Some(&ge), now as f64);
    assert_eq!(quiet["prices"]["label"], "Latest trades");
    assert_eq!(quiet["alerts"], json!([]));
    ge["slots"] = json!([{"state":"SELLING"}]);
    let open = freshness::strip_view(&prices, &game, Some(&ge), now as f64);
    assert_eq!(open["alerts"][0]["then"], "offer checks use older trades");
    Ok(())
}

#[test]
fn manual_budget_is_integral_and_slots_respect_membership() {
    let mut p = settings::load_params("session");
    assert_eq!(
        trade_log::what_if(Some("14m"), Some(" 4 "), &p).unwrap(),
        (Some(14_000_000), Some(4))
    );
    assert_eq!(
        trade_log::what_if(Some(""), Some(""), &p).unwrap(),
        (None, None)
    );
    assert!(trade_log::what_if(Some("1.2"), None, &p).is_err());
    p.members = false;
    assert!(trade_log::what_if(None, Some("4"), &p).is_err());
    assert_eq!(
        trade_log::what_if(None, Some("3"), &p).unwrap(),
        (None, Some(3))
    );
}

#[test]
fn extreme_fu_prices_preserve_the_snapshot_and_other_advice() -> Result<()> {
    use ge_ledger::fu_snapshot;
    let conn = db::connect(":memory:")?;
    db::migrate(&conn)?;
    let now = 1_794_916_813;
    let cfg = Config::default();
    let params = settings::load_params("session");
    let exempt = reference_data::load_tax_exempt();
    assert!(!exempt.contains(&4151));
    let payload = json!({"saved_at":now,"slots":[
        {"slot":0,"state":"BOUGHT","item_id":4151,"qty":1,"filled":1,"price":i64::MAX},
        {"slot":1,"state":"BOUGHT","item_id":4151,"qty":3,"filled":3,"price":i64::MAX/2},
        {"slot":2,"state":"BOUGHT","item_id":4151,"qty":2,"filled":2,"price":1000}
    ]});
    fu_snapshot::save(&conn, &payload, now)?;
    let fu = fu_snapshot::load(&conn)?.unwrap();
    assert_eq!(fu.list("slots").len(), 3);
    assert_eq!(fu["slots"][0]["price"], i64::MAX);
    let snap = Snapshot::new(&conn, now, &cfg, &params, exempt)?;
    let advice = trade_log::snapshot_sell_advice(&snap, Some(&fu))?;
    assert_eq!(advice.len(), 2);
    assert_eq!(advice[0]["slot"]["slot"], 1);
    assert_eq!(advice[0]["advice"]["numbers"]["capital_tied"], Value::Null);
    assert_eq!(advice[1]["slot"]["slot"], 2);
    assert_eq!(advice[1]["advice"]["numbers"]["capital_tied"], 2000);
    Ok(())
}

/// A quote follows the linked lot from its bid through collection. A
/// subsequent market change does not replace that original exit price.
#[test]
fn linked_asks_and_overnight_windows_drive_slot_and_carried_calls() -> Result<()> {
    use ge_core::model::{Candidate, Params};
    use ge_ledger::{ge_events, offer_ledger};
    let now = 1_794_906_060i64;
    let at = now - 60;
    let item = 4151;
    let cfg = Config::default();
    let params = Params::default();
    let exempt = reference_data::load_tax_exempt();
    for state in ["BUYING", "BOUGHT", "CARRIED", "OVERNIGHT"] {
        let conn = db::connect(":memory:")?;
        db::migrate(&conn)?;
        let high = if state == "BUYING" { 1021 } else { 1051 };
        conn.execute(
            "INSERT INTO items(item_id,name,members,buy_limit,updated_at) VALUES(?,'Whip',1,70,?)",
            [item, at],
        )?;
        conn.execute(
            "INSERT INTO bucket_1h VALUES (?,?,?,50,1000,50)",
            [at - 3600, item, high],
        )?;
        for i in 1..=6 {
            let ts = at - i * 300;
            conn.execute(
                "INSERT INTO bucket_5m VALUES (?,?,?,50,1000,50)",
                [ts, item, high],
            )?;
            conn.execute(
                "INSERT INTO fetch_log VALUES ('5m',?,?,200,1500,0)",
                [ts, ts + 20],
            )?;
        }
        let card = Candidate {
            item_id: item,
            passed: true,
            selected: true,
            bid: Some(976),
            ask: Some(1100),
            qty: 40,
            numbers: serde_json::from_value(
                json!({"capture":0.05,"expected_completed_qty":12.5,"liquidity_tier":2}),
            )?,
            ..Default::default()
        };
        let mode = if state == "OVERNIGHT" {
            "overnight"
        } else {
            "session"
        };
        offer_ledger::persist_recommendations(
            &conn,
            &[card],
            at - 120,
            mode,
            None,
            None,
            Some(at - 122),
            Some((at - 120) * 1000),
        )?;
        let slots=(0..8).map(|i|json!({"state":"EMPTY","slot":i,"item_id":0,"price":0,"qty":0,"filled":0,"spent":0,"seen":true})).collect::<Vec<_>>();
        let mut board = json!({"saved_at":at-10,"logged_in":true,"bank_seen":at-10,"bank_loaded":true,
            "inventory_loaded":true,"ge_loaded":true,"bank_cash":0,"inventory_cash":0,
            "inventory":[],"slots":slots});
        ge_bridge::save(&conn, &board, at - 10, None)?;
        board["saved_at"] = json!(at + 50);
        let done = matches!(state, "CARRIED" | "BOUGHT");
        let qty = if done { 40 } else { 0 };
        if state == "CARRIED" {
            board["inventory"] = json!([{"item_id":item,"qty":40}]);
        } else {
            board["slots"][3] = json!({"state":if done{"BOUGHT"}else{"BUYING"},
                "slot":3,"item_id":item,"price":976,"qty":40,"filled":qty,"spent":qty*976,"seen":true});
        }
        ge_bridge::save(&conn, &board, at + 50, None)?;
        let mut events = vec![
            json!({"t":at*1000,"type":"placed","side":"buy","state":"BUYING",
            "slot":3,"itemId":item,"price":976,"total":40,"done":0,"spent":0}),
        ];
        if done {
            events.push(json!({"t":(at+5)*1000,"type":"fill","side":"buy","state":"BUYING",
                "slot":3,"itemId":item,"price":976,"total":40,"done":40,"spent":39040,"qty":40,"gp":39040}));
            events.push(
                json!({"t":(at+5)*1000,"type":"completed","side":"buy","state":"BOUGHT",
                "slot":3,"itemId":item,"price":976,"total":40,"done":40,"spent":39040}),
            );
        }
        if state == "CARRIED" {
            events.push(
                json!({"t":(at+6)*1000,"type":"cleared","side":"buy","state":"BOUGHT",
                "slot":3,"itemId":item,"price":976,"total":40,"done":40,"spent":39040}),
            );
        }
        let packet = json!({"from":0,"to":100*events.len(),"anchor":"ab".repeat(32),"eof":true,
            "read_at":(now-5)*1000,"skipped":0,"events":events});
        ge_events::save(&conn, &packet, now, None)?;
        let ge = ge_bridge::load(&conn, now)?;
        let snap = Snapshot::new(&conn, now, &cfg, &params, exempt)?;
        let row = || -> Result<Value> {
            if state == "CARRIED" {
                Ok(trade_log::holdings_view(&snap, ge.as_ref(), None)?["rows"][0].clone())
            } else {
                Ok(trade_log::slot_board(&snap, ge.as_ref())?.remove(0))
            }
        };
        let call = row()?;
        match state {
            "BUYING" => {
                assert_eq!(call["verdict"], "behind");
                assert_eq!(call["action_price"], 1001);
                assert_eq!(call["exit_price"], 1100);
            }
            "BOUGHT" => {
                assert_eq!(call["verdict"], "buy_complete");
                assert_eq!(call["action"], "list");
                assert_eq!(call["action_price"], 1099);
                assert_eq!(call["basis"], "planned");
            }
            "CARRIED" => {
                assert_eq!(call["buy_offer_ids"], json!([1]));
                assert_eq!(call["suggested_ask"], 1099);
                assert_eq!(call["basis"], "planned");
                assert_eq!(call["market_ask"], 1049);
            }
            _ => {
                assert_eq!(call["verdict"], "hold");
                assert_eq!(call["action"], Value::Null);
                assert!(call.text("note").starts_with("overnight pick, buy window"));
                conn.execute("UPDATE recommendation_exposures SET window_end_ts=?", [at])?;
                let expired = row()?;
                assert_eq!(expired["verdict"], "window_over");
                assert_eq!(expired["action"], "cancel");
                assert_eq!(expired["collect_gp"], 39040);
                conn.execute("UPDATE event_offer_links SET mode='flip_now'", [])?;
                assert_eq!(row()?["action_price"], 1001);
            }
        }
        conn.execute(
            "UPDATE event_offer_links SET status='none',rec_id=NULL,mode=NULL,shown_ts=NULL,
            rec_bid=NULL,rec_ask=NULL,rec_qty=NULL,expected_sold_qty=NULL,liquidity_tier=NULL",
            [],
        )?;
        let unlinked = row()?;
        if state == "BUYING" {
            assert_eq!(unlinked["verdict"], "no_margin");
            assert_eq!(unlinked["action"], "cancel");
            assert_eq!(unlinked["exit_price"], 1020);
        } else if done {
            assert_eq!(unlinked["basis"], "market");
            let key = if state == "CARRIED" {
                "suggested_ask"
            } else {
                "action_price"
            };
            assert_eq!(unlinked[key], 1049);
        }
    }
    Ok(())
}

/// The board row `later` seconds after an offer, seen empty, then open and unfilled, is first
/// seen 40% filled `gap` seconds on.
fn part_filled_after(side: &str, price: i64, gap: i64, later: i64, watched: bool) -> Result<Value> {
    use ge_core::model::Params;
    let now = 1_794_906_000i64;
    let last = now - gap;
    let item = 4151;
    let cfg = Config::default();
    let params = Params::default();
    let conn = db::connect(":memory:")?;
    db::migrate(&conn)?;
    conn.execute(
        "INSERT INTO items(item_id,name,members,buy_limit,updated_at) VALUES(?,'Whip',1,70,?)",
        [item, now],
    )?;
    for i in 1..=(9 * 12) {
        let ts = now + later - i * 300;
        conn.execute(
            "INSERT INTO bucket_5m VALUES (?,?,1051,50,1000,50)",
            [ts, item],
        )?;
        conn.execute(
            "INSERT INTO fetch_log VALUES ('5m',?,?,200,1500,0)",
            [ts, ts + 20],
        )?;
    }
    let buy = side == "buy";
    let state = if buy { "BUYING" } else { "SELLING" };
    let see = |at: i64, filled: Option<i64>| -> Result<Value> {
        let mut slots = (0..8)
            .map(|i| json!({"state":"EMPTY","slot":i,"item_id":0,"price":0,"qty":0,"filled":0,"spent":0,"seen":true}))
            .collect::<Vec<_>>();
        if let Some(filled) = filled {
            slots[0] = json!({"state":state,"slot":0,"item_id":item,"price":price,"qty":1000,
                "filled":filled,"spent":filled * price,"seen":true});
        }
        let board = json!({"saved_at":at,"logged_in":true,"bank_seen":at,"bank_loaded":true,
            "inventory_loaded":true,"ge_loaded":true,"bank_cash":0,"inventory_cash":0,
            "inventory":[],"slots":slots});
        ge_bridge::save(&conn, &board, at, None)?;
        Ok(board)
    };
    see(last - 120, None)?;
    if watched {
        see(last - 60, Some(0))?;
        see(last, Some(0))?;
    }
    see(now, Some(400))?;
    let now = now + later;
    see(now, Some(400))?;
    let ge = ge_bridge::load(&conn, now)?;
    let exempt = reference_data::load_tax_exempt();
    let snap = Snapshot::new(&conn, now, &cfg, &params, exempt)?;
    Ok(trade_log::slot_board(&snap, ge.as_ref())?.remove(0))
}

/// A fill first seen at login happened at some unknown time during the absence.
#[test]
fn a_fill_made_while_away_is_not_a_fill_just_now() -> Result<()> {
    let now = 1_794_906_000i64;
    let bid = part_filled_after("buy", 976, 7 * 3600, 30, true)?;
    assert_eq!(bid["verdict"], "behind", "{bid}");
    assert_eq!(bid["last_fill_ts"], now - 7 * 3600);
    // The bars never reach this ask: the two hours run from placement, also after the first ten minutes.
    for later in [30, 700] {
        let ask = part_filled_after("sell", 1200, 7 * 3600, later, true)?;
        assert_eq!(ask["verdict"], "behind", "{later}: {ask}");
    }
    // Seen filling within a few minutes: still a fresh fill.
    let bid = part_filled_after("buy", 976, 300, 30, true)?;
    assert_eq!(bid["verdict"], "filling", "{bid}");
    assert_eq!(bid["last_fill_ts"], now);
    // First seen at login: nothing is known about a time before the offer was seen.
    let bid = part_filled_after("buy", 976, 7 * 3600, 30, false)?;
    assert_eq!(bid["last_fill_ts"], Value::Null, "{bid}");
    Ok(())
}

/// An offer that finished during an absence finished at an unknown time in it.
#[test]
fn a_completion_first_seen_after_an_absence_adds_nothing_to_the_fill_share() -> Result<()> {
    // Sellers trade at 1,000 in every bar, 50 units in five minutes.
    let watched = fill_share_sample(300)?;
    assert_eq!(watched["filled"], 1000, "{watched}");
    let away = fill_share_sample(7 * 3600)?;
    assert_eq!(away["filled"], 0, "{away}");
    assert!(away.int("crossing") <= watched.int("crossing"), "{away}");
    Ok(())
}

/// The resting sample of a bid seen empty, open and unfilled, then complete `gap` seconds on.
fn fill_share_sample(gap: i64) -> Result<Value> {
    use ge_ledger::offer_ledger;
    let now = 1_794_906_000i64;
    let last = now - gap;
    let item = 4151;
    let conn = db::connect(":memory:")?;
    db::migrate(&conn)?;
    conn.execute(
        "INSERT INTO items(item_id,name,members,buy_limit,updated_at) VALUES(?,'Whip',1,70,?)",
        [item, now],
    )?;
    for i in 1..=(9 * 12) {
        let ts = now - i * 300;
        conn.execute(
            "INSERT INTO bucket_5m VALUES (?,?,1051,50,1000,50)",
            [ts, item],
        )?;
        conn.execute(
            "INSERT INTO fetch_log VALUES ('5m',?,?,200,1500,0)",
            [ts, ts + 20],
        )?;
    }
    for (at, filled) in [
        (last - 120, None),
        (last - 60, Some(0)),
        (last, Some(0)),
        (now, Some(1000)),
    ] {
        let mut slots = (0..8)
            .map(|i| json!({"state":"EMPTY","slot":i,"item_id":0,"price":0,"qty":0,"filled":0,"spent":0,"seen":true}))
            .collect::<Vec<_>>();
        if let Some(filled) = filled {
            let state = if filled == 1000 { "BOUGHT" } else { "BUYING" };
            slots[0] = json!({"state":state,"slot":0,"item_id":item,"price":1000,"qty":1000,
                "filled":filled,"spent":filled * 1000,"seen":true});
        }
        let board = json!({"saved_at":at,"logged_in":true,"bank_seen":at,"bank_loaded":true,
            "inventory_loaded":true,"ge_loaded":true,"bank_cash":0,"inventory_cash":0,
            "inventory":[],"slots":slots});
        ge_bridge::save(&conn, &board, at, None)?;
    }
    let mut samples = offer_ledger::resting_capture_samples(&conn, &Config::default(), now)?;
    Ok(samples.pop().unwrap_or(Value::Null))
}
