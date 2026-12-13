//! Synthetic market and GE Bridge input for the native check-in and route tests.
use ge_core::model::{Gp, Ts};
use ge_core::{
    checkins::{FEATURES, HISTORY, HOUR},
    filters::TRADEABLE_BOND,
    visit_rank,
};
use ge_ledger::ge_events;
use ge_store::{
    config::Config,
    db,
    market::{self, BucketRow, ItemRow, LatestRow},
};
use rusqlite::Connection;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;

pub const AT: i64 = 1_794_988_800;
pub const NOW: i64 = AT + 120;
pub const ITEM: i64 = 90_113;

pub fn market(trial: bool) -> (TempDir, Config) {
    let temp = tempfile::tempdir().unwrap();
    let cfg = Config {
        db_path: temp.path().join("market.db"),
        checkin_dir: Some(temp.path().join("models")),
        ..Config::default()
    };
    std::fs::create_dir(cfg.checkin_dir.as_ref().unwrap()).unwrap();
    db::initialize_storage(&cfg).unwrap();
    let conn = db::market_connection(&cfg, false).unwrap();
    let mut items = vec![];
    let mut rows = vec![];
    let prices = if trial {
        vec![
            (ITEM, 100, 4., 5., 2000, 2000),
            (ITEM + 1, 50, 50., 52., 200, 200),
        ]
    } else {
        vec![(ITEM, 400, 90., 110., 100, 150)]
    };
    for (item_id, limit, low, high, low_vol, high_vol) in prices {
        items.push(ItemRow {
            item_id,
            name: format!("Example item {item_id}"),
            members: true,
            buy_limit: Some(limit),
            lowalch: None,
            highalch: None,
            value: None,
            icon: None,
        });
        rows.push(BucketRow {
            item_id,
            avg_high: Some(high),
            high_vol,
            avg_low: Some(low),
            low_vol,
        });
    }
    market::upsert_items(&conn, &items, NOW - HOUR).unwrap();
    for i in 1..=HISTORY as i64 {
        let t = AT - i * HOUR;
        market::upsert_buckets(&conn, "1h", t, &rows, Some(t + HOUR + 30), false).unwrap();
    }
    market::upsert_buckets(&conn, "5m", AT - 300, &rows, Some(AT + 15), false).unwrap();
    market::upsert_latest(
        &conn,
        &[LatestRow {
            item_id: TRADEABLE_BOND,
            high: Some(Gp::try_from(12_345_671).unwrap()),
            high_time: Some(Ts(NOW - 10)),
            low: Some(Gp::try_from(12_345_670).unwrap()),
            low_time: Some(Ts(NOW - 20)),
        }],
        Ts(NOW),
    )
    .unwrap();
    market::set_poll_state(&conn, "latest", Some(NOW), None, None).unwrap();
    (temp, cfg)
}

pub fn empty() -> Value {
    let slots:Vec<_>=(0..8).map(|i|json!({"slot":i,"state":"EMPTY","item_id":0,"price":0,"qty":0,"filled":0,"spent":0,"seen":true})).collect();
    json!({"saved_at":NOW-1,"logged_in":true,"bank_seen":NOW-1,"bank_loaded":true,"inventory_loaded":true,
        "ge_loaded":true,"bank_cash":2000,"inventory_cash":50000,"slots":slots,"inventory":[]})
}

pub fn model(cfg: &Config) -> String {
    let mut heads = json!({});
    for key in visit_rank::HEADS {
        let base = if key == "upside" { 0.8 } else { 0.0 };
        heads[key] = json!({"base":base,"trees":vec![json!([[0]]);96]});
    }
    let bytes=serde_json::to_vec(&json!({"schema":visit_rank::SCHEMA,"features":FEATURES.as_slice(),"heads":heads,"fit":{"cutoff":20,"last_target":19}})).unwrap();
    let digest = format!("{:x}", Sha256::digest(&bytes));
    std::fs::write(
        cfg.checkin_dir
            .as_ref()
            .unwrap()
            .join(format!("{digest}.json")),
        bytes,
    )
    .unwrap();
    digest
}

pub fn observe(conn: &Connection, events: &[Value], at: i64) {
    let from = ge_events::cursor(conn, None).unwrap()["offset"]
        .as_i64()
        .unwrap();
    let payload = json!({"from":from,"to":from+100*events.len() as i64,"anchor":"ab".repeat(32),"eof":true,
        "read_at":at*1000,"skipped":0,"events":events});
    let result = ge_events::save(conn, &payload, at, None).unwrap();
    assert_eq!(result["dropped"], 0);
}

pub fn initial(conn: &Connection) {
    observe(conn, &[json!({"t":(NOW-30)*1000,"type":"login"})], NOW);
    assert!(ge_events::active(conn).unwrap());
}

pub fn order(start: i64, item: i64, bid: i64, qty: i64, bought: i64, sold: i64) -> Vec<Value> {
    let event = |kind: &str, time: i64, side: &str, done: i64| {
        let price = if side == "buy" { bid } else { bid + 1 };
        let total = if side == "buy" { qty } else { sold };
        let state = match (side, kind) {
            ("buy", "cancelled") => "CANCELLED_BUY",
            ("buy", "completed") => "BOUGHT",
            ("sell", "completed") => "SOLD",
            ("buy", _) => "BUYING",
            _ => "SELLING",
        };
        let mut row = json!({"t":(NOW+time)*1000,"type":kind,"slot":1,"itemId":item,"side":side,"state":state,
            "price":price,"total":total,"done":done,"spent":done*price});
        if kind == "fill" {
            row["qty"] = json!(done);
            row["gp"] = json!(done * price);
        }
        row
    };
    let mut rows = vec![event("placed", start, "buy", 0)];
    if bought > 0 {
        rows.push(event("fill", start + 1, "buy", bought));
    }
    rows.push(event(
        if bought == qty {
            "completed"
        } else {
            "cancelled"
        },
        start + 2,
        "buy",
        bought,
    ));
    rows.push(event("cleared", start + 3, "buy", bought));
    if sold > 0 {
        rows.extend([
            event("placed", start + 4, "sell", 0),
            event("fill", start + 5, "sell", sold),
            event("completed", start + 5, "sell", sold),
            event("cleared", start + 6, "sell", sold),
        ]);
    }
    rows
}
