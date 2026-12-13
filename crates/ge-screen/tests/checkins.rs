#[path = "checkins/common.rs"]
mod common;
#[path = "checkins/trial.rs"]
mod trial;
use common::*;
use ge_core::{
    checkins::{HISTORY, HOUR},
    filters::TRADEABLE_BOND,
};
use ge_ledger::{ge_bridge, membership};
use ge_screen::{
    checkin_account::{self as wallet, Policy, Sale},
    checkin_market::{self, Charts},
};
use ge_store::{db, ignore_list, market};
use serde_json::json;
use std::sync::Arc;

fn rule() -> Policy<'static> {
    Policy {
        method: "rule",
        model: None,
        preview: None,
        sizing: "single",
        seconds: 12 * HOUR,
        skip_cheap: false,
    }
}

#[test]
fn no_late_publications_and_bounded_cache_refresh() {
    let (_temp, cfg) = market(false);
    let charts = Charts::default();
    let get = |now| charts.get(&cfg, now, 12, 12, &["quartile"]);
    let first = get(NOW).unwrap();
    assert_eq!((first.menus.len(), first.count), (1, HISTORY));
    assert!(Arc::ptr_eq(&first, &get(NOW).unwrap()));
    let conn = db::market_connection(&cfg, false).unwrap();
    market::record_fetch(&conn, "1h", AT - HOUR, NOW + 10, 200, 1, 0).unwrap();
    let earlier = get(NOW).unwrap();
    assert_eq!((earlier.count, earlier.last), (407, AT - 2 * HOUR));
    assert_eq!(get(NOW + 11).unwrap().count, 408);
    for hour in 1..=4 {
        charts.get(&cfg, NOW + 11, hour, 12, &["quartile"]).unwrap();
    }
    assert!(!Arc::ptr_eq(&earlier, &get(NOW).unwrap()));
    conn.execute(
        "DELETE FROM fetch_log WHERE endpoint='1h' AND ts>=?",
        [AT - 6 * HOUR],
    )
    .unwrap();
    assert!(get(NOW + 11).is_err());
    assert!(checkin_market::receipts(&conn, cfg.model_epoch, NOW, &cfg).is_err());
    assert!(checkin_market::catalogue(&conn, NOW - HOUR).is_err());
}

#[test]
fn suspect_and_early_hourly_publications_do_not_reach_fills() {
    let (_temp, cfg) = market(false);
    let conn = db::market_connection(&cfg, false).unwrap();
    conn.execute("UPDATE fetch_log SET n_items=100 WHERE endpoint='1h'", [])
        .unwrap();
    market::record_fetch(&conn, "1h", AT - HOUR, NOW - 10, 200, 1, 0).unwrap();
    market::record_fetch(&conn, "1h", AT - 3 * HOUR, AT - 3 * HOUR + 1, 200, 100, 0).unwrap();
    let known = checkin_market::receipts(&conn, AT, NOW, &cfg).unwrap();
    assert_eq!(known.len(), 406);
    assert!(!known.contains_key(&(AT - HOUR)));
    assert!(!known.contains_key(&(AT - 3 * HOUR)));
}

#[test]
fn account_snapshot_blocks_stale_or_existing_orders_without_blocking_paper() {
    let (_temp, cfg) = market(false);
    let chart = Charts::default()
        .get(&cfg, NOW, 12, 12, &["quartile"])
        .unwrap();
    let conn = db::account_connection(&cfg).unwrap();
    assert!(
        wallet::account(&conn, NOW, None, "quartile", None)
            .unwrap()
            .reason
            .is_some()
    );
    let account = |now| wallet::account(&conn, now, Some(&chart), "quartile", None).unwrap();
    let mut snapshot = empty();
    ge_bridge::save(&conn, &snapshot, NOW, None).unwrap();
    let live = account(NOW);
    assert_eq!((live.cash, live.free, live.capital), (52_000, 8, 52_000));
    assert_eq!(wallet::buy_plan(&chart, &live, rule()).unwrap().len(), 1);
    ignore_list::add(&conn, ITEM, NOW).unwrap();
    assert!(
        wallet::buy_plan(&chart, &account(NOW), rule())
            .unwrap()
            .is_empty()
    );
    ignore_list::remove(&conn, ITEM).unwrap();
    snapshot["slots"][0] = json!({"state":"BUYING","slot":0,"item_id":ITEM,"price":90,"qty":22,
        "filled":0,"spent":0,"seen":true});
    snapshot["saved_at"] = json!(NOW);
    snapshot["bank_seen"] = json!(NOW - 3601);
    snapshot["inventory_cash"] = json!(1200);
    ge_bridge::save(&conn, &snapshot, NOW, None).unwrap();
    let busy = account(NOW);
    assert_eq!(
        (busy.cash, busy.free, busy.bank, busy.capital),
        (1200, 7, None, 3180)
    );
    assert_eq!(busy.tasks[0].action, "Leave bid");
    assert!(busy.excluded.contains(&ITEM));
    assert!(wallet::buy_plan(&chart, &busy, rule()).unwrap().is_empty());
    let stale = account(NOW + 181);
    assert!(stale.reason.is_some() && stale.tasks.is_empty());
    assert!(wallet::buy_plan(&chart, &stale, rule()).unwrap().is_empty());
    let paper = Policy {
        preview: Some(1200),
        ..rule()
    };
    assert_eq!(wallet::buy_plan(&chart, &stale, paper).unwrap().len(), 1);
}

#[test]
fn only_the_current_offer_sets_age_and_scheduled_cancel_time() {
    let (_temp, cfg) = market(false);
    let chart = Charts::default()
        .get(&cfg, NOW, 12, 12, &["quartile"])
        .unwrap();
    let conn = db::account_connection(&cfg).unwrap();
    let mut snapshot = empty();
    snapshot["slots"][0] = json!({"state":"BUYING","slot":0,"item_id":ITEM,"price":90,"qty":310,
        "filled":0,"spent":0,"seen":true});
    for stamp in [NOW - 5 * HOUR, NOW] {
        snapshot["saved_at"] = json!(stamp);
        snapshot["bank_seen"] = json!(stamp);
        ge_bridge::save(&conn, &snapshot, stamp, None).unwrap();
    }
    for (wait, expected) in [(12, "Leave bid"), (4, "Cancel rest and collect")] {
        let deadline = |start| Ok(start + wait * HOUR);
        let account =
            wallet::account(&conn, NOW, Some(&chart), "quartile", Some(&deadline)).unwrap();
        assert_eq!(account.tasks[0].action, expected);
    }
    let life = conn
        .query_row(
            "SELECT * FROM offer_lifecycles WHERE state='OPEN'",
            [],
            db::row_value,
        )
        .unwrap();
    for (field, new) in [("price", json!(91)), ("state", json!("SELLING"))] {
        let mut slot = snapshot["slots"][0].clone();
        slot[field] = new;
        assert_eq!(wallet::slot_age(Some(&life), &slot, NOW), None);
    }
}

#[test]
fn no_collection_proceeds_until_a_new_snapshot() {
    let (_temp, cfg) = market(false);
    let chart = Charts::default()
        .get(&cfg, NOW, 12, 12, &["quartile"])
        .unwrap();
    let conn = db::account_connection(&cfg).unwrap();
    let mut snapshot = empty();
    for (i, state, qty, price) in [(0, "BOUGHT", 4, 90), (1, "SOLD", 100, 500)] {
        snapshot["slots"][i] = json!({"state":state,"slot":i,"item_id":ITEM+i as i64,"price":price,
            "qty":qty,"filled":qty,"spent":price*qty,"seen":true});
    }
    ge_bridge::save(&conn, &snapshot, NOW, None).unwrap();
    let account = wallet::account(&conn, NOW, Some(&chart), "quartile", None).unwrap();
    assert_eq!(
        (account.cash, account.capital, account.free),
        (52_000, 52_000, 6)
    );
    assert_eq!(account.tasks.len(), 2);
    assert!(
        account
            .tasks
            .iter()
            .all(|task| task.action == "Collect and refresh")
    );
    assert!(
        wallet::buy_plan(&chart, &account, rule())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn sale_floor_unknown_cost_and_bond_target() {
    let (_temp, cfg) = market(false);
    let chart = Charts::default()
        .get(&cfg, NOW, 12, 12, &["quartile"])
        .unwrap();
    assert_eq!(
        wallet::sale(&chart, "quartile", ITEM, 3, Some(389)).unwrap(),
        Sale {
            ask: Some(110),
            floor: Some(132),
            profit: Some(-65)
        }
    );
    assert_eq!(
        wallet::sale(&chart, "quartile", ITEM, 3, None)
            .unwrap()
            .profit,
        None
    );
    assert_eq!(
        wallet::sale(&chart, "quartile", TRADEABLE_BOND, 1, Some(1))
            .unwrap()
            .ask,
        None
    );
    let conn = db::account_connection(&cfg).unwrap();
    let a = wallet::benchmark(&conn, NOW, 2).unwrap();
    assert_eq!(a["days"], 14);
    assert_eq!(a["daily"], 881834);
    assert!(a["net"].is_null());
    let plan = membership::configure(
        &conn,
        None,
        NOW,
        &cfg.display_tz,
        jiff::civil::date(2027, 1, 1),
        3,
        2,
        None,
    )
    .unwrap();
    membership::save(&conn, &plan).unwrap();
    let b = wallet::benchmark(&conn, NOW, 3).unwrap();
    assert_eq!(b["days"], 45);
    assert_eq!(b["per_visit"], (12_345_671 + 44) / 45);
    assert_eq!(b["renewal"]["missing"], 1);
    assert!(wallet::benchmark(&conn, NOW + 901, 3).unwrap()["daily"].is_null());
}

#[test]
fn pinned_model_digest_and_training_cutoff() {
    let (_temp, cfg) = market(true);
    let digest = model(&cfg);
    let path = cfg.checkin_dir.as_deref();
    assert!(checkin_market::weights(path, &digest, NOW).is_some());
    assert!(checkin_market::weights(path, &digest, 19).is_none());
    std::fs::write(path.unwrap().join(format!("{digest}.json")), b"{}").unwrap();
    assert!(checkin_market::weights(path, &digest, NOW).is_none());
    assert!(checkin_market::weights(path, "../config", NOW).is_none());
}

#[test]
fn higher_prices_refill_the_last_slot_without_hiding_sale_quote() {
    let (_temp, cfg) = market(true);
    let chart = Charts::default()
        .get(&cfg, NOW, 12, 12, &["quartile"])
        .unwrap();
    let conn = db::account_connection(&cfg).unwrap();
    let mut snapshot = empty();
    for i in 0..7 {
        snapshot["slots"][i] = json!({"state":"BUYING","slot":i,"item_id":ITEM+20+i as i64,"price":10,
            "qty":10,"filled":0,"spent":0,"seen":true});
    }
    ge_bridge::save(&conn, &snapshot, NOW, None).unwrap();
    let account = wallet::account(&conn, NOW, Some(&chart), "quartile", None).unwrap();
    assert_eq!(account.free, 1);
    let picks = wallet::buy_plan(
        &chart,
        &account,
        Policy {
            skip_cheap: true,
            ..rule()
        },
    )
    .unwrap();
    assert_eq!(picks.len(), 1);
    assert_eq!(picks[0].ticket().bid, 50);
    assert_eq!(
        wallet::sale(&chart, "quartile", ITEM, 100, Some(400))
            .unwrap()
            .ask,
        Some(5)
    );
}

#[test]
fn oversized_placements_include_cancelled_and_linked_resales() {
    let (_temp, cfg) = market(false);
    let conn = db::account_connection(&cfg).unwrap();
    let mut events = order(0, ITEM, 976, 4334, 40, 40);
    for event in &mut events {
        if event["side"] == "sell" {
            event["price"] = json!(1100);
            event["spent"] = json!(event["done"].as_i64().unwrap() * 1100);
            if event["type"] == "fill" {
                event["gp"] = event["spent"].clone();
            }
        }
    }
    events.extend(order(40, ITEM, 923, 500, 0, 0));
    observe(&conn, &events, NOW + 100);
    let rows = wallet::standing_history(&conn, NOW + 100).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["done"], 0);
    assert_eq!(rows[0]["ended"], "cancelled");
    assert!(rows[0]["profit"].is_null());
    assert_eq!(rows[1]["sold"], 40);
    assert_eq!(rows[1]["profit"], 4080);
    assert!(
        wallet::standing_history(&conn, NOW + 14 * 86400 + 100)
            .unwrap()
            .is_empty()
    );
}
