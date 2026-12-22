//! Replay synthetic bridge and logged-out trades. The checked-in examples
//! are from the Python implementation, without opening any real account.
use super::*;
use ge_ledger::{ge_events, offer_ledger};
use ge_store::db;

fn compare(actual: &Value, expected: &Value, path: &str) {
    match (actual, expected) {
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path} length");
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                compare(a, b, &format!("{path}[{i}]"))
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            for (k, v) in b {
                assert!(a.contains_key(k), "{path} missing {k}");
                compare(&a[k], v, &format!("{path}.{k}"));
            }
            assert_eq!(a.len(), b.len(), "{path} field count");
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}

fn plan(c: &Cockpit<'_>, panel: &str, inventory_stale: bool) -> Result<Value> {
    let (data, key) = if panel == "night" {
        (c.end_of_session()?, "open_buys")
    } else {
        (c.start_of_day()?, "bids")
    };
    let mut out = data.clone();
    if data["money"].is_null() {
        return Ok(out);
    }
    for field in ["collect", "sells", "today", key, "rows"] {
        if let Some(rows) = out.get_mut(field).and_then(Value::as_array_mut) {
            for row in rows {
                row.as_object_mut().unwrap().retain(|k, _| {
                    matches!(
                        k.as_str(),
                        "slot"
                            | "item_id"
                            | "listing_qty"
                            | "call"
                            | "pick"
                            | "shared_units"
                            | "list_price"
                            | "cost"
                    )
                });
            }
        }
    }
    out["fits"] = c.cached_checklist_fits(data, key)?.into();
    out["sell_calls"] = Value::Array(actions::checklist_sell_calls(data, panel, inventory_stale));
    Ok(out)
}

fn view(c: &Cockpit<'_>) -> Result<Value> {
    let inventory_stale = c.ge.yes("logged_in") && !c.ge.yes("fresh");
    let rows = c.actions()?;
    let bank = c.bank()?;
    let actions=rows.iter().map(|r|json!({
        "key":r["key"],"needs":r["needs"],"rank":r["rank"],"relative":r["relative"],"day":r["day"]
    })).collect::<Vec<_>>();
    Ok(json!({
        "actions":actions,"action_count":c.action_count()?,"near_high":c.near_high()?,
        "holds":c.holds()?,"morning_due":c.morning_due()?,
        "night":plan(c,"night",inventory_stale)?,"morning":plan(c,"morning",inventory_stale)?,
        "bank":bank,"bank_calls":actions::bank_sell_calls(&bank,c.stale()),
        "sell_calls":actions::sell_calls(&rows,c.stale(),inventory_stale)
    }))
}

#[test]
fn action_priorities_and_checklists_match_the_reference() -> Result<()> {
    let conn = db::connect(":memory:")?;
    db::migrate(&conn)?;
    let cfg = Config::default();
    let params = settings::load_params("session");
    let steps: Vec<Value> = serde_json::from_str(include_str!("../../../tests/checklists.json"))?;
    let mut previous = None;
    for (i, step) in steps.iter().enumerate() {
        if let Some(sql) = step["sql"].as_str() {
            conn.execute(sql, [])?;
        } else if let Some(shown) = step["shown"].as_i64() {
            let bids: Vec<Candidate> = serde_json::from_value(step["bids"].clone())?;
            offer_ledger::persist_recommendations(
                &conn,
                &bids,
                shown,
                "overnight",
                step["until"].as_i64(),
                None,
                None,
                None,
            )?;
        } else if let Some(packet) = step.get("events") {
            ge_events::save(&conn, packet, step.int("now"), None)?;
        } else if let Some(board) = step.get("board") {
            ge_bridge::save(&conn, board, board.int("saved_at"), Some(&cfg))?;
        } else if let Some(id) = step["watch"].as_i64() {
            holding_watch::save(&conn, id, step.int("now"), &cfg)?;
        } else {
            let at = step.int("now");
            let query = serde_json::from_value(step["query"].clone())?;
            let c = Cockpit::new(&conn, &cfg, at, &query, &params, None)?;
            compare(&view(&c)?, &step["expected"], &format!("step {i} at {at}"));
            if previous.is_none() && !c.board.is_empty() {
                let old = json!({"ge":c.ge,"params":params,"market":c.market,"actions":c.actions()?,
                    "holdings":c.holdings()?,"fu_sells":[]});
                let steady = actions::verified_sell(&conn, &old, at, &c.watched, true, &cfg)?;
                assert!(steady.yes("sell_verified"));
                assert!(!steady.yes("pending_changed"));
                let stale = actions::verified_sell(&conn, &old, at + 5000, &c.watched, true, &cfg)?;
                assert!(stale.yes("sell_pending"));
                assert!(stale.list("actions").is_empty());
                let inline =
                    actions::verified_sell(&conn, &old, at + 5000, &c.watched, false, &cfg)?;
                assert!(!inline.list("actions").is_empty());
                assert!(
                    inline
                        .list("actions")
                        .iter()
                        .all(|r| r["side"] != "buy" || r["action"] != "reprice")
                );
                previous = Some(old);
            }
            if let Some(old) = &previous
                && !c.watched.is_empty()
            {
                let updated = actions::verified_sell(&conn, old, at, &c.watched, false, &cfg)?;
                assert!(updated.yes("sell_verified") && updated.yes("pending_changed"));
                assert!(
                    updated
                        .list("actions")
                        .iter()
                        .all(|r| r["kind"] != "held" || !c.watched.contains(&r.int("item_id")))
                );
                if c.board.is_empty() {
                    assert!(
                        updated.list("actions").is_empty(),
                        "cleared slots disappear immediately"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn only_whole_positive_displayed_instructions_are_recorded() {
    let rows = json!([{"item_id":1,"qty":2,"ask":100},{"item_id":2,"qty":2,"ask":100.0},
        {"item_id":3,"qty":true,"ask":100},{"item_id":4,"qty":0,"ask":100},{"item_id":5,"qty":1,"ask":-1}]);
    let bank = json!({"rows":rows});
    assert_eq!(
        actions::bank_sell_calls(&bank, false),
        vec![json!({
            "panel":"bank","slot":null,"item_id":1,"price":100,"qty":2,
            "verdict":null,"action":"list","record":{}
        })]
    );
    assert!(actions::bank_sell_calls(&bank, true).is_empty());
}

#[test]
fn hold_deadline_cannot_overrule_an_intraday_cut() {
    let mut held =
        json!({"item_id":139,"name":"Prayer","qty":10,"suggested_ask":1100,"verdict":"cut"});
    let night = json!({"ask":1200,"verdict":"hold","depth":-0.125});
    let cut = night_hold_row(&held, Some(&night), 500);
    assert_eq!(cut["price"], 1100);
    assert_eq!(cut["verb"], "Cut");
    assert_eq!(cut["deadline"], Value::Null);
    held["verdict"] = "hold".into();
    let hold = night_hold_row(&held, Some(&night), 500);
    assert_eq!(hold["price"], 1200);
    assert_eq!(hold["why"], "12.5% under its 24 h price");
    assert_eq!(hold["deadline"], 500);
}

/// Done for today, opened again three hours after an overnight bid was placed.
fn reopened_night_call(later: i64) -> Result<Value> {
    let at = 1_794_920_400i64;
    let item = 4151;
    let cfg = Config::default();
    let params = settings::load_params("session");
    let conn = db::connect(":memory:")?;
    db::migrate(&conn)?;
    conn.execute(
        "INSERT INTO items(item_id,name,members,buy_limit,updated_at) VALUES(?,'Whip',1,70,?)",
        [item, at],
    )?;
    let card = Candidate {
        item_id: item,
        passed: true,
        selected: true,
        bid: Some(976),
        ask: Some(1100),
        qty: 40,
        numbers: serde_json::from_value(json!({"capture":0.05,"expected_completed_qty":12.5}))?,
        ..Default::default()
    };
    offer_ledger::persist_recommendations(
        &conn,
        &[card],
        at - 120,
        "overnight",
        Some(at + 8 * 3600),
        None,
        Some(at - 122),
        Some((at - 120) * 1000),
    )?;
    let mut slots = (0..8)
        .map(|i| json!({"state":"EMPTY","slot":i,"item_id":0,"price":0,"qty":0,"filled":0,"spent":0,"seen":true}))
        .collect::<Vec<_>>();
    let mut board = json!({"saved_at":at-10,"logged_in":true,"bank_seen":at-10,"bank_loaded":true,
        "inventory_loaded":true,"ge_loaded":true,"bank_cash":0,"inventory_cash":0,
        "inventory":[],"slots":slots});
    ge_bridge::save(&conn, &board, at - 10, None)?;
    slots[0] = json!({"state":"BUYING","slot":0,"item_id":item,"price":976,"qty":40,
        "filled":0,"spent":0,"seen":true});
    board["slots"] = json!(slots);
    board["saved_at"] = json!(at + 5);
    ge_bridge::save(&conn, &board, at + 5, None)?;
    let events = json!([{"t":at*1000,"type":"placed","side":"buy","state":"BUYING",
        "slot":0,"itemId":item,"price":976,"total":40,"done":0,"spent":0}]);
    let packet = json!({"from":0,"to":100,"anchor":"ab".repeat(32),"eof":true,
        "read_at":(at+5)*1000,"skipped":0,"events":events});
    ge_events::save(&conn, &packet, at + 5, None)?;
    let now = at + later;
    board["saved_at"] = json!(now);
    board["bank_seen"] = json!(now);
    ge_bridge::save(&conn, &board, now, None)?;
    let query = serde_json::from_value(json!({}))?;
    let c = Cockpit::new(&conn, &cfg, now, &query, &params, None)?;
    Ok(c.end_of_session()?["open_buys"][0]["call"].clone())
}

#[test]
fn reopening_the_night_plan_keeps_a_bid_while_its_own_window_runs() -> Result<()> {
    let call = reopened_night_call(3 * 3600)?;
    assert_eq!(call["action"], "leave", "{call}");
    // Once its window has ended the current rule judges it: no market here, so no bid.
    let call = reopened_night_call(9 * 3600)?;
    assert_eq!(call["action"], "cancel", "{call}");
    Ok(())
}
