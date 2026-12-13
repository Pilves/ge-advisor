use super::common::*;
use ge_ledger::allowance_events;
use ge_screen::checkin_trial::{self as trial, Term};
use ge_store::{db, ignore_list};
use rusqlite::Connection;
use serde_json::{Value, json};

const DUE: i64 = NOW + 1000;
const READ: i64 = DUE + 300;
const TERMS: Term = (ITEM, 4, 100);

fn account() -> Connection {
    let conn = Connection::open_in_memory().unwrap();
    db::migrate(&conn).unwrap();
    initial(&conn);
    conn
}

fn register(conn: &Connection, at: i64, term: Term) {
    let state = trial::view(conn, at).unwrap();
    assert!(trial::save(conn, at, at + 170, DUE, &[term], &state.version).unwrap());
}

fn offline(events: &mut [Value], sale: i64, since: Option<i64>) {
    for event in events {
        if event["side"] == "sell" && event["type"] != "placed" {
            let offset = i64::from(event["type"] == "cleared");
            event["t"] = json!((sale + offset) * 1000);
            if event["type"] == "fill"
                && let Some(since) = since
            {
                event["offline"] = json!(true);
                event["since"] = json!(since * 1000);
            }
        }
    }
}

#[test]
fn match_exact_later_placement_once() {
    let conn = account();
    register(&conn, NOW, TERMS);
    register(&conn, NOW + 1, TERMS);
    assert_eq!(trial::view(&conn, NOW + 1).unwrap().plans, 1);
    let mut events = vec![];
    for (start, item, bid, qty, bought, sold) in [
        (0, ITEM, 4, 100, 0, 0),
        (10, ITEM, 4, 99, 0, 0),
        (20, ITEM, 5, 100, 0, 0),
        (30, ITEM + 1, 4, 100, 0, 0),
        (40, ITEM, 4, 100, 23, 19),
        (80, ITEM, 4, 100, 0, 0),
        (170, ITEM, 4, 100, 0, 0),
    ] {
        events.extend(order(start, item, bid, qty, bought, sold));
    }
    events.push(json!({"type":"login","t":(DUE+1)*1000}));
    observe(&conn, &events, READ);
    let state = trial::view(&conn, READ).unwrap();
    assert_eq!((state.count, state.rows.len()), (1, 1));
    let row = &state.rows[0];
    assert_eq!(
        (
            row.placed,
            row.status,
            row.bought,
            row.sold,
            row.rate.as_deref()
        ),
        (NOW + 40, "Cancelled", 23, Some(19), Some("19.0%"))
    );
    assert!(!state.decided && !state.step_down);
}

#[test]
fn deadline_inclusive_and_offline_placement_bounds() {
    for (sale, since, placed, expected) in [
        (0, None, Some(-900), Some(18)),
        (1, None, Some(-900), Some(0)),
        (90, Some(1), Some(-900), Some(0)),
        (90, Some(-1), Some(-900), None),
        (0, Some(-10), Some(-900), Some(18)),
        (90, Some(-1), Some(1), Some(0)),
        (90, Some(-1), Some(0), None),
        (90, Some(-1), Some(-1), None),
        (90, Some(-1), None, None),
    ] {
        let conn = account();
        register(&conn, NOW, TERMS);
        let mut events = order(10, ITEM, 4, 100, 20, 18);
        offline(&mut events, DUE + sale, since.map(|v| DUE + v));
        if let Some(placed) = placed {
            events[4]["t"] = json!((DUE + placed) * 1000);
        } else {
            events.remove(4);
        }
        observe(&conn, &events, READ);
        assert_eq!(trial::view(&conn, DUE - 1).unwrap().count, 0);
        let state = trial::view(&conn, READ).unwrap();
        assert_eq!(state.rows[0].sold, expected);
        assert_eq!(state.count, usize::from(expected.is_some()));
        assert_eq!(state.unclear, usize::from(expected.is_none()));
        assert_eq!(state.rows[0].profit, expected);
        assert_eq!(
            state.rows[0].status,
            if expected.is_some() {
                "Cancelled"
            } else {
                "Sale time unclear"
            }
        );
    }
}

#[test]
fn measured_profit_after_tax_and_unknown_costs() {
    for (price, net) in [(52, 1), (50, -1), (51, 0)] {
        let conn = account();
        register(&conn, NOW, (ITEM, 50, 100));
        let mut events = order(10, ITEM, 50, 100, 50, 16);
        for event in &mut events {
            if event["side"] == "sell" {
                event["price"] = json!(price);
                event["spent"] = json!(event["done"].as_i64().unwrap() * price);
                if event["type"] == "fill" {
                    event["gp"] = event["spent"].clone();
                }
            }
        }
        let mut late = order(1000, ITEM, 4, 100, 0, 34);
        offline(&mut late, DUE + 90, Some(DUE - 1));
        events.extend(late.into_iter().filter(|e| e["side"] == "sell"));
        observe(&conn, &events, READ);
        let state = trial::view(&conn, READ).unwrap();
        assert_eq!(
            (state.count, state.sold, state.profit),
            (1, 16, Some(16 * net))
        );
        conn.execute(
            "UPDATE event_trips SET profit_gp=NULL WHERE sold_ts<=?",
            [DUE],
        )
        .unwrap();
        let state = trial::view(&conn, READ).unwrap();
        assert_eq!((state.count, state.sold, state.profit), (1, 16, None));
        assert_eq!(state.rows[0].profit, None);
    }
}

#[test]
fn first_ten_measured_orders_weight_by_quantity_and_include_zeroes() {
    for (fill, step_down) in [(379, true), (380, false), (900, false)] {
        let conn = account();
        for i in 0..11 {
            let qty = if i == 0 { 1000 } else { 100 };
            let item = ITEM + i;
            register(&conn, NOW + i, (item, 4, qty));
            let done = match i {
                0 => fill,
                10 => 100,
                _ => 0,
            };
            observe(&conn, &order(20 + i * 10, item, 4, qty, done, done), READ);
        }
        let state = trial::view(&conn, READ).unwrap();
        assert_eq!(
            (state.requested, state.count, state.sold, state.step_down),
            (1900, 10, fill, step_down)
        );
        assert!(state.decided && !state.can_save);
        assert_eq!(state.rows[1].rate.as_deref(), Some("0.0%"));
    }
}

#[test]
fn uncertain_history_does_not_count_as_a_failed_order() {
    let conn = account();
    register(&conn, NOW, TERMS);
    observe(&conn, &order(10, ITEM, 4, 100, 70, 18), READ);
    for change in [
        "UPDATE ge_bridge_event_cursor SET skipped_lines=1",
        "UPDATE event_offers SET unobserved=1 WHERE side='buy'",
        "UPDATE event_offers SET done_before=1",
        "UPDATE event_offers SET opening=1",
        "UPDATE event_offers SET done=42 WHERE side='buy'",
        "UPDATE event_fills SET basis='gap' WHERE side='buy'",
        "UPDATE event_fills SET basis='gap' WHERE side='sell'",
        "UPDATE event_offers SET unobserved=1 WHERE side='sell'",
        "UPDATE ge_bridge_event_cursor SET covered_to=1",
        "UPDATE event_ledger_state SET version=0",
    ] {
        let tx = conn.unchecked_transaction().unwrap();
        tx.execute(change, []).unwrap();
        let state = trial::view(&tx, READ).unwrap();
        assert_eq!(state.rows[0].sold, None, "{change}");
        assert_eq!((state.count, state.requested, state.rate), (0, 0, None));
    }
}

#[test]
fn quiet_log_requires_login_and_continuous_history() {
    let conn = account();
    register(&conn, NOW, TERMS);
    observe(&conn, &order(10, ITEM, 4, 100, 55, 0), READ);
    let quiet = trial::view(&conn, READ).unwrap();
    assert_eq!((quiet.count, quiet.rows[0].status), (0, "Waiting for sync"));
    observe(&conn, &[json!({"t":(DUE+210)*1000,"type":"login"})], READ);
    let later = trial::view(&conn, READ).unwrap();
    assert_eq!((later.count, later.sold), (1, 0));
    conn.execute(
        "UPDATE settings SET value_json=json_set(value_json,'$.floor',?) WHERE key=?",
        rusqlite::params![NOW + 3, allowance_events::CURSOR_KEY],
    )
    .unwrap();
    assert_eq!(trial::view(&conn, READ).unwrap().count, 0);
}

#[test]
fn stale_versions_and_invalid_records_cannot_change_other_settings() {
    let conn = account();
    let original = trial::view(&conn, NOW).unwrap().version;
    register(&conn, NOW, TERMS);
    assert!(!trial::save(&conn, NOW, NOW + 120, DUE, &[TERMS], &original).unwrap());
    assert!(!trial::clear(&conn, &original).unwrap());
    observe(&conn, &order(20, ITEM, 4, 100, 0, 0), READ);
    ignore_list::add(&conn, ITEM, NOW).unwrap();
    assert!(trial::clear(&conn, &trial::view(&conn, READ).unwrap().version).unwrap());
    assert_eq!(trial::view(&conn, READ).unwrap().plans, 0);
    for raw in [
        "[false]",
        "[[1,2,3,true,[[1,1,1]]]]",
        "[[1,2,3,0,[[1,0,1]]]]",
        "[[1,2,3,0,[]]]",
    ] {
        conn.execute("INSERT INTO settings VALUES(?,?)", [trial::KEY, raw])
            .unwrap();
        let invalid = trial::view(&conn, READ).unwrap();
        assert!(invalid.invalid && !invalid.can_save && !invalid.step_down);
        assert!(trial::clear(&conn, &invalid.version).unwrap());
    }
    assert!(ignore_list::ids(&conn).unwrap().contains(&ITEM));
    assert_eq!(
        conn.query_row("SELECT count(*) FROM event_offers", [], |row| row
            .get::<_, i64>(0))
            .unwrap(),
        1
    );
}
