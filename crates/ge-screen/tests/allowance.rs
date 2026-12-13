//! Synthetic bridge observations entering through both collectors. A complete
//! event history can replace the snapshot count only when all evidence agrees.
use ge_ledger::{Fields, ge_bridge, ge_events, observed_buys::WINDOW};
use ge_screen::{
    Result,
    screener::{BuyLimitRow, active_buy_items, buy_limit_report, load_limit_used},
};
use ge_store::db;
use rusqlite::Connection;
use serde_json::{Value, json};
use std::sync::Barrier;

const T: i64 = 1_800_000_000;
const ITEM: i64 = 800_001;
const PRICE: i64 = 73;
const FAMILY: [i64; 4] = [139, 141, 143, 2434];

fn account() -> Result<Connection> {
    let c = db::connect(":memory:")?;
    db::migrate(&c)?;
    for item in [ITEM].into_iter().chain(FAMILY) {
        c.execute(
            "INSERT INTO items(item_id,name,members,buy_limit,updated_at) VALUES(?,?,1,20,?)",
            (item, format!("Fixture {item}"), T),
        )?;
    }
    Ok(c)
}

fn board(at: i64, offer: Option<(i64, i64, i64, &str)>) -> Value {
    let mut slots: Vec<_> = (0..8).map(|i|json!({
        "slot":i,"state":"EMPTY","item_id":0,"price":0,"qty":0,"filled":0,"spent":0,"seen":true
    })).collect();
    if let Some((id, qty, filled, state)) = offer {
        slots[0] = json!({"slot":0,"state":state,"item_id":id,"price":PRICE,"qty":qty,
            "filled":filled,"spent":filled*PRICE,"seen":true});
    }
    json!({"saved_at":at,"logged_in":true,"bank_seen":at,"bank_loaded":true,
        "inventory_loaded":true,"ge_loaded":true,"bank_cash":0,"inventory_cash":0,
        "slots":slots,"inventory":[]})
}

fn view(c: &Connection, at: i64, slot: Option<(i64, i64, i64, &str)>) -> Result<()> {
    Ok(ge_bridge::save(c, &board(at, slot), at, None)?)
}

fn event(at: i64, kind: &str, item: i64, qty: i64, done: i64, state: &str) -> Value {
    json!({"t":at*1000,"type":kind,"slot":0,"itemId":item,"side":"buy","state":state,
        "price":PRICE,"total":qty,"done":done,"spent":done*PRICE})
}

fn bought(at: i64, item: i64, qty: i64) -> Vec<Value> {
    let mut fill = event(at, "fill", item, qty, qty, "BOUGHT");
    fill["qty"] = qty.into();
    fill["gp"] = (qty * PRICE).into();
    vec![
        event(at - 1, "placed", item, qty, 0, "BUYING"),
        fill,
        event(at, "completed", item, qty, qty, "BOUGHT"),
        event(at + 1, "cleared", item, qty, qty, "BOUGHT"),
    ]
}

fn packet(c: &Connection, at: i64, events: &[Value]) -> Result<Value> {
    let start = ge_events::cursor(c, None)?.int("offset");
    let end = start
        + events
            .iter()
            .map(|e| e.to_string().len() as i64 + 1)
            .sum::<i64>();
    // The reader owns this opaque token. Give each simulated log offset a stable one.
    let anchor = if end == 0 {
        String::new()
    } else {
        format!("{end:064x}")
    };
    Ok(json!({"from":start,"to":end,"anchor":anchor,"eof":true,
        "read_at":at*1000,"skipped":0,"events":events}))
}

fn post(c: &Connection, at: i64, events: &[Value]) -> Result<()> {
    let p = packet(c, at, events)?;
    let result = ge_events::save(c, &p, at, None)?;
    assert_eq!(result["offset"], p["to"]);
    assert_eq!(result["dropped"], 0);
    Ok(())
}

fn start(c: &Connection) -> Result<()> {
    let at = T - WINDOW - 60;
    post(
        c,
        at,
        &[
            json!({"t":(at-1)*1000,"type":"start"}),
            json!({"t":at*1000,"type":"login"}),
        ],
    )
}

fn both_sources(c: &Connection) -> Result<Vec<Value>> {
    start(c)?;
    view(c, T - 31, None)?;
    view(c, T - 29, Some((ITEM, 2, 2, "BOUGHT")))?;
    view(c, T - 26, None)?;
    // The board saw the same two as the file, then missed a second five.
    let mut rows = bought(T - 30, ITEM, 2);
    rows[3]["t"] = ((T - 27) * 1000).into();
    rows.extend(bought(T - 20, ITEM, 5));
    Ok(rows)
}

fn report(c: &Connection, at: i64) -> Result<BuyLimitRow> {
    let mut rows = buy_limit_report(c, at, &[])?;
    assert_eq!(rows.len(), 1);
    Ok(rows.remove(0))
}

fn used(c: &Connection, at: i64) -> Result<i64> {
    Ok(load_limit_used(c, at)?
        .get(&ITEM)
        .copied()
        .unwrap_or_default())
}

#[test]
fn exact_event_groups_expire_independently_without_counting_a_board_fill_twice() -> Result<()> {
    let c = account()?;
    post(&c, T, &both_sources(&c)?)?;
    let row = report(&c, T)?;
    assert_eq!(row.source, "events");
    assert_eq!(
        (row.observed_qty, row.used, row.remaining),
        (7, 7, Some(13))
    );
    assert_eq!(
        (row.next_release_at, row.next_release_qty),
        (Some(T - 30 + WINDOW), Some(2))
    );
    for (time, expected) in [
        (T - 31 + WINDOW, 7),
        (T - 30 + WINDOW, 5),
        (T - 20 + WINDOW, 0),
    ] {
        post(&c, time, &[])?;
        assert_eq!(used(&c, time)?, expected);
    }
    Ok(())
}

#[test]
fn only_live_eof_confirms_event_coverage() -> Result<()> {
    for (eof, skew, age) in [
        (true, 0, ge_bridge::MAX_AGE + 1),
        (false, 0, 0),
        (true, 86_400, 0),
    ] {
        let c = account()?;
        let mut p = packet(&c, T, &both_sources(&c)?)?;
        p["read_at"] = ((T + skew) * 1000).into();
        p["eof"] = eof.into();
        ge_events::save(&c, &p, T, None)?;
        assert_eq!(used(&c, T + age)?, 2);
        post(&c, T + age + 1, &[])?;
        assert_eq!(used(&c, T + age + 1)?, 7);
    }
    Ok(())
}

#[test]
fn unreadable_or_unobserved_history_defers_event_coverage_for_one_window() -> Result<()> {
    for kind in ["skipped", "dropped", "unobserved", "reset"] {
        let c = account()?;
        let mut rows = both_sources(&c)?;
        if kind == "dropped" {
            rows.push(json!({"type":"bad_type","t":T*1000}));
        }
        if kind == "unobserved" {
            rows.push(event(T - 2, "placed", ITEM + 1, 9, 0, "BUYING"));
            let mut last = event(T, "cleared", ITEM + 1, 9, 0, "CANCELLED_BUY");
            last["unobserved"] = true.into();
            rows.push(last);
        }
        let mut p = packet(&c, T, &rows)?;
        if kind == "skipped" {
            p["skipped"] = 1.into();
        }
        if kind == "reset" {
            post(&c, T - 3, &rows)?;
            p = packet(
                &c,
                T,
                &[
                    json!({"type":"start","t":T*1000}),
                    json!({"type":"login","t":T*1000}),
                ],
            )?;
            p["from"] = 0.into();
        }
        let result = ge_events::save(&c, &p, T, None)?;
        assert_eq!(result["dropped"], i64::from(kind == "dropped"));
        assert_eq!(used(&c, T)?, 2, "{kind}");
        post(&c, T + 100, &bought(T + 90, ITEM, 3))?;
        assert_eq!(used(&c, T + 100)?, 2, "{kind}");
        post(&c, T + WINDOW - 1, &[])?;
        assert_eq!(used(&c, T + WINDOW - 1)?, 0, "{kind}");
        post(&c, T + WINDOW, &[])?;
        assert_eq!(used(&c, T + WINDOW)?, 3, "{kind}");
    }
    Ok(())
}

#[test]
fn old_reader_cannot_revalidate_coverage_while_the_log_rotates() -> Result<()> {
    let c = account()?;
    post(&c, T, &both_sources(&c)?)?;
    let position = ge_events::cursor(&c, None)?;
    let mut next = json!({"base":position,"from":position["offset"],"to":0,"anchor":"",
        "eof":false,"read_at":(T+1)*1000,"skipped":0,"events":[]});
    ge_events::save(&c, &next, T + 1, None)?;
    assert_eq!(report(&c, T + 1)?.source, "snapshot");
    next["eof"] = true.into();
    next["read_at"] = ((T + 2) * 1000).into();
    ge_events::save(&c, &next, T + 2, None)?;
    assert_eq!(used(&c, T + 2)?, 2);
    post(&c, T + 3, &[])?;
    let row = report(&c, T + 3)?;
    assert_eq!(
        (row.source.as_str(), row.source_as_of, row.used),
        ("events", Some(T + 3), 7)
    );
    Ok(())
}

#[test]
fn contradictory_counter_outlives_the_board_and_the_process() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("account.sqlite");
    {
        let c = db::connect(&path)?;
        db::migrate(&c)?;
        start(&c)?;
        let mut hidden = bought(T - 50, ITEM, 3);
        for row in &mut hidden {
            row["slot"] = 1.into();
        }
        view(&c, T - 20, None)?;
        view(&c, T - 6, Some((ITEM, 9, 2, "CANCELLED_BUY")))?;
        view(&c, T - 3, None)?;
        post(&c, T, &hidden)?;
    }
    let c = db::connect(path)?;
    assert_eq!(used(&c, T)?, 2);
    post(
        &c,
        T + 1,
        &[
            event(T - 10, "placed", ITEM, 9, 0, "BUYING"),
            event(T - 7, "cancelled", ITEM, 9, 2, "CANCELLED_BUY"),
            event(T - 4, "cleared", ITEM, 9, 2, "CANCELLED_BUY"),
        ],
    )?;
    assert_eq!(used(&c, T + 1)?, 5);
    Ok(())
}

#[test]
fn legacy_missing_witness_and_a_raw_batch_without_its_fold_use_the_board() -> Result<()> {
    let c = account()?;
    let rows = both_sources(&c)?;
    c.execute_batch(
        "CREATE TRIGGER interrupt BEFORE INSERT ON event_fills
        BEGIN SELECT RAISE(ABORT,'interrupted'); END;",
    )?;
    let failed = ge_events::save(&c, &packet(&c, T, &rows)?, T, None);
    assert!(failed.unwrap_err().to_string().contains("interrupted"));
    assert!(!ge_events::active(&c)?);
    assert_eq!(used(&c, T)?, 2);
    c.execute_batch("DROP TRIGGER interrupt")?;
    post(&c, T + 1, &[])?;
    assert_eq!(used(&c, T + 1)?, 7);
    c.execute(
        "DELETE FROM settings WHERE key GLOB 'ge_allowance.observation.*'",
        [],
    )?;
    let row = report(&c, T + 1)?;
    assert_eq!(
        (row.source.as_str(), row.source_as_of, row.used),
        ("snapshot", Some(T - 26), 2)
    );
    Ok(())
}

#[test]
fn shared_pending_order_blocks_siblings_until_cancel_then_only_fills_have_cooldown() -> Result<()> {
    let c = account()?;
    start(&c)?;
    let id = FAMILY[0];
    let mut partial = event(T - 20, "fill", id, 9, 2, "BUYING");
    partial["qty"] = 2.into();
    partial["gp"] = (PRICE * 2).into();
    post(
        &c,
        T,
        &[event(T - 22, "placed", id, 9, 0, "BUYING"), partial],
    )?;
    view(&c, T, Some((id, 9, 2, "BUYING")))?;
    let pending = report(&c, T)?;
    assert_eq!(
        (pending.remaining, pending.next_release_at),
        (Some(0), None)
    );
    assert_eq!(active_buy_items(&c, T)?, FAMILY.into_iter().collect());
    let mut collected = board(T + 5, None);
    collected["inventory"] = json!([{"item_id":id,"qty":2}]);
    ge_bridge::save(&c, &collected, T + 5, None)?;
    post(
        &c,
        T + 6,
        &[
            event(T + 1, "cancelled", id, 9, 2, "CANCELLED_BUY"),
            event(T + 3, "cleared", id, 9, 2, "CANCELLED_BUY"),
        ],
    )?;
    let row = report(&c, T + 6)?;
    assert_eq!(
        (
            row.used,
            row.remaining,
            row.next_release_at,
            row.next_release_qty
        ),
        (2, Some(18), Some(T - 20 + WINDOW), Some(2))
    );
    assert!(active_buy_items(&c, T + 6)?.is_empty());
    assert_eq!(
        load_limit_used(&c, T + 6)?,
        FAMILY.into_iter().map(|id| (id, 2)).collect()
    );
    Ok(())
}

#[test]
fn offline_and_inferred_units_expire_at_the_later_bound() -> Result<()> {
    let c = account()?;
    start(&c)?;
    let (low, high) = (T - 600, T - 10);
    let mut fill = event(high, "fill", ITEM, 11, 6, "BUYING");
    fill["qty"] = 4.into();
    fill["gp"] = (PRICE * 4).into();
    fill["offline"] = true.into();
    fill["since"] = (low * 1000).into();
    post(
        &c,
        T,
        &[
            event(low - 10, "placed", ITEM, 11, 0, "BUYING"),
            fill,
            event(high + 1, "cancelled", ITEM, 11, 6, "CANCELLED_BUY"),
            event(high + 2, "cleared", ITEM, 11, 6, "CANCELLED_BUY"),
        ],
    )?;
    let basis = c
        .prepare("SELECT basis,qty FROM event_fills ORDER BY fill_id")?
        .query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    assert_eq!(basis, [("gap".into(), 2), ("offline".into(), 4)]);
    let row = report(&c, T)?;
    assert_eq!(
        (row.used, row.next_release_at, row.next_release_qty),
        (6, Some(high + WINDOW), Some(6))
    );
    post(&c, high + WINDOW, &[])?;
    assert_eq!(used(&c, high + WINDOW)?, 0);
    Ok(())
}

#[test]
fn skewed_source_clock_uses_the_later_of_detection_and_observation_for_expiry() -> Result<()> {
    let c = account()?;
    ge_bridge::save(&c, &board(T, Some((ITEM, 10, 2, "BUYING"))), T + 500, None)?;
    assert!(ge_bridge::buy_observations(&c, T + 499)?.is_empty());
    let future = board(T + 560, Some((ITEM, 10, 5, "BUYING")));
    ge_bridge::save(&c, &future, T + 500, None)?;
    let rows = ge_bridge::buy_observations(&c, T + 500)?;
    assert_eq!(
        (rows[0].int("qty"), rows[0].int("expires_at")),
        (2, T + 500 + WINDOW)
    );
    assert_eq!(
        (rows[1].int("qty"), rows[1].int("expires_at")),
        (5, T + 560 + WINDOW)
    );
    assert_eq!(rows[1]["basis"], "uncertain_baseline");
    assert!(report(&c, T + 500)?.overlap_possible);
    assert!(ge_bridge::save(&c, &board(T + 561, None), T + 500, None).is_err());
    assert_eq!(ge_bridge::buy_observations(&c, T + 500)?, rows);
    assert_eq!(ge_bridge::load(&c, T + 500)?.unwrap()["saved_at"], T + 560);
    Ok(())
}

#[test]
fn concurrent_identical_first_snapshots_record_one_purchase() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("concurrent.sqlite");
    let c = db::connect(&path)?;
    db::migrate(&c)?;
    let senders = [db::connect(&path)?, db::connect(&path)?];
    let barrier = &Barrier::new(senders.len());
    std::thread::scope(|scope| {
        for sender in senders {
            scope.spawn(move || {
                barrier.wait();
                view(&sender, T, Some((ITEM, 10, 10, "BOUGHT"))).unwrap();
            });
        }
    });
    let count: i64 = c.query_row("SELECT count(*) FROM ge_bridge_buy_slots", [], |row| {
        row.get(0)
    })?;
    assert_eq!(count, 8);
    assert_eq!(ge_bridge::buy_observations(&c, T)?.len(), 1);
    assert_eq!(used(&c, T + WINDOW - 1)?, 10);
    assert_eq!(used(&c, T + WINDOW)?, 0);
    Ok(())
}
