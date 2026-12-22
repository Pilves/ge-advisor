//! One player with GE Bridge on two PCs: what each PC reports at its login is about orders the
//! other may already have followed. All orders here are made up.
use std::collections::{BTreeMap, BTreeSet};

use ge_ledger::{
    Result,
    event_ledger::{self, Changes, Context, RULES, State},
    ge_events,
};
use ge_store::db;
use serde_json::{Value, json};

/// A buy of 100 at 100 in slot 0, as one event line at second `t`.
fn line(kind: &str, t: i64, done: i64) -> Value {
    json!({"type":kind,"t":t*1000,"slot":0,"side":"buy","itemId":1000,"price":100,"total":100,
           "done":done,"spent":done*100})
}

fn fill(t: i64, done: i64, qty: i64) -> Value {
    let mut event = line("fill", t, done);
    event["qty"] = qty.into();
    event["gp"] = (qty * 100).into();
    event
}

/// As a PC writes it for the time it was logged out, since second `since`.
fn offline(mut event: Value, since: i64) -> Value {
    event["offline"] = true.into();
    event["since"] = (since * 1000).into();
    event
}

fn stale_clear(t: i64, done: i64, since: i64) -> Value {
    let mut event = offline(line("cleared", t, done), since);
    event["unobserved"] = true.into();
    event
}

fn fold(events: &[Value]) -> Result<(State, Changes)> {
    let exempt = BTreeSet::new();
    let ctx = Context {
        exempt: &exempt,
        names: BTreeMap::from([(1000, "x".to_owned())]),
    };
    let mut state = State::default();
    let changes = event_ledger::fold(&mut state, (1..).map(Some).zip(events), &ctx)?;
    Ok((state, changes))
}

fn bought(changes: &Changes) -> i64 {
    changes.fills.iter().map(|f| f.qty).sum()
}

/// Forty units seen by PC A, the other sixty by PC B.
fn two_pcs() -> Vec<Value> {
    vec![
        line("placed", 1_000, 0),
        fill(2_000, 40, 40),
        offline(line("placed", 9_000, 40), 500),
        offline(fill(9_000, 40, 40), 500),
        fill(9_500, 100, 60),
        line("completed", 9_500, 100),
        line("cleared", 9_600, 100),
        stale_clear(20_000, 40, 2_100),
    ]
}

#[test]
fn an_order_seen_by_two_pcs_is_bought_once() -> Result<()> {
    let (state, changes) = fold(&two_pcs())?;
    assert_eq!(changes.offers.len(), 1);
    assert_eq!(bought(&changes), 100);
    assert_eq!(state.lots[&1000].iter().map(|l| l.qty).sum::<i64>(), 100);
    Ok(())
}

#[test]
fn an_order_another_pc_forgot_is_open_again_when_sighted_next() -> Result<()> {
    // PC B's memory of the slot is older than the order: it clears, then reports it.
    let (state, changes) = fold(&[
        line("placed", 1_000, 0),
        fill(2_000, 40, 40),
        stale_clear(9_000, 0, 500),
        offline(line("placed", 9_000, 40), 500),
        fill(9_500, 100, 60),
    ])?;
    assert_eq!(changes.offers.len(), 1);
    assert_eq!(bought(&changes), 100);
    assert!(!state.slots[&0].unobserved);
    assert!(state.stale.is_empty());
    Ok(())
}

#[test]
fn an_order_ended_on_the_phone_stays_closed() -> Result<()> {
    let gone = [
        line("placed", 1_000, 0),
        fill(2_000, 40, 40),
        stale_clear(9_000, 0, 500),
    ];
    // Nothing more about the slot.
    let (state, changes) = fold(&gone)?;
    assert!(state.slots.is_empty());
    assert!(changes.offers[&1].unobserved);
    assert_eq!(changes.offers[&1].cleared_t, Some(9_000_000));

    // The same order placed again while logged in is a new order.
    let mut again = gone.to_vec();
    again.push(line("placed", 10_000, 0));
    let (state, changes) = fold(&again)?;
    assert_eq!(changes.offers.len(), 2);
    assert_eq!(changes.offers[&1].cleared_t, Some(9_000_000));
    assert_ne!(state.slots[&0].id, 1);

    // So is one found at a login with fewer units than the old one had.
    let mut fewer = gone.to_vec();
    fewer.push(offline(line("placed", 10_000, 0), 9_100));
    let (state, changes) = fold(&fewer)?;
    assert_eq!(changes.offers.len(), 2);
    assert_ne!(state.slots[&0].id, 1);
    Ok(())
}

#[test]
fn one_pc_reads_as_before() -> Result<()> {
    // It logs out with an order open and finds more of it filled, then a new order.
    let mut second = offline(line("placed", 9_100, 0), 5_000);
    second["price"] = 90.into();
    let (_, changes) = fold(&[
        line("placed", 1_000, 0),
        fill(2_000, 40, 40),
        offline(fill(9_000, 100, 60), 5_000),
        offline(line("cleared", 9_000, 100), 5_000),
        second,
    ])?;
    assert_eq!(changes.offers.len(), 2);
    assert_eq!(bought(&changes), 100);
    assert_eq!(changes.fills[1].low_ts, Some(5_000));
    assert_eq!(changes.fills[1].basis, "offline");
    Ok(())
}

#[test]
fn a_fill_is_not_dated_before_another_pc_saw_the_order() -> Result<()> {
    let (_, changes) = fold(&[
        line("placed", 1_000, 0),
        fill(8_000, 40, 40),
        offline(fill(9_000, 100, 60), 500),
    ])?;
    assert_eq!(changes.fills[1].low_ts, Some(8_000));
    Ok(())
}

#[test]
fn what_filled_overnight_counts_from_the_other_pcs_last_report() -> Result<()> {
    // Left open on PC A at second 2000; PC B logs in the next morning.
    let (_, changes) = fold(&[
        line("placed", 1_000, 0),
        fill(2_000, 40, 40),
        offline(line("placed", 90_000, 70), 500),
    ])?;
    assert_eq!(changes.offers.len(), 1);
    let found = &changes.fills[1];
    assert_eq!(
        (found.qty, found.low_ts, found.basis),
        (30, Some(2_000), "offline")
    );
    Ok(())
}

#[test]
fn what_another_pc_reports_does_not_move_a_known_end() -> Result<()> {
    // Completed on PC A and left uncollected; PC B reports it at its login hours later.
    let (_, changes) = fold(&[
        line("placed", 1_000, 0),
        fill(2_000, 100, 100),
        line("completed", 2_000, 100),
        offline(line("placed", 30_000, 100), 500),
        offline(line("completed", 30_000, 100), 500),
    ])?;
    assert_eq!(changes.offers[&1].ended_t, Some(2_000_000));
    Ok(())
}

#[test]
fn a_merged_sighting_does_not_leave_a_finished_buy_waiting() -> Result<()> {
    const T: i64 = 1_797_000_000;
    let c = db::connect(":memory:")?;
    db::migrate(&c)?;
    c.execute(
        "INSERT INTO items(item_id,name,members,updated_at) VALUES (1000,'x',1,0)",
        [],
    )?;
    for event in [
        line("placed", T, 0),
        offline(line("placed", T + 9_000, 40), 0),
        fill(T + 9_100, 100, 60),
        line("completed", T + 9_100, 100),
        line("cleared", T + 9_110, 100),
    ] {
        c.execute(
            "INSERT INTO ge_bridge_events(t_ms,type,slot,body,received_at) VALUES (?,?,0,?,?)",
            rusqlite::params![
                event["t"].as_i64(),
                event["type"].as_str(),
                event.to_string(),
                event["t"].as_i64().unwrap() / 1000
            ],
        )?;
    }
    for slot in 0..8 {
        c.execute(
            "INSERT INTO ge_bridge_buy_slots(slot,episode,state,item_id,price,qty,filled,spent,
             source_at,detected_at) VALUES (?,1,'EMPTY',0,0,0,0,0,?,?)",
            [slot, T + 8_000, T + 8_000],
        )?;
    }
    ge_events::rebuild(&c)?;
    let snapshot = json!({"saved_at":T + 9_500,"inventory_loaded":true,"logged_in":true,
        "ge_loaded":false,"slots":[]});
    let waiting = ge_events::unconfirmed_buys(&c, Some(&snapshot), T + 9_600)?;
    assert!(waiting.items.is_empty(), "{:?}", waiting.items);
    assert!(waiting.changed.contains(&0));
    Ok(())
}

#[test]
fn a_state_without_the_rules_is_folded_again_once() -> Result<()> {
    let c = db::connect(":memory:")?;
    db::migrate(&c)?;
    c.execute(
        "INSERT INTO items(item_id,name,members,updated_at) VALUES (1000,'x',1,0)",
        [],
    )?;
    for event in two_pcs() {
        c.execute(
            "INSERT INTO ge_bridge_events(t_ms,type,slot,body,received_at) VALUES (?,?,0,?,0)",
            rusqlite::params![
                event["t"].as_i64(),
                event["type"].as_str(),
                event.to_string()
            ],
        )?;
    }
    assert!(ge_events::refresh(&c, None)?);
    assert!(!ge_events::refresh(&c, None)?);
    let count = || {
        c.query_row("SELECT count(*) FROM event_offers", [], |r| {
            r.get::<_, i64>(0)
        })
    };
    assert_eq!(count()?, 1);
    // What the release before this one stored: the same version, none of the new fields.
    c.execute(
        "UPDATE event_ledger_state SET state_json=json_remove(state_json,'$.rules','$.stale')",
        [],
    )?;
    assert!(ge_events::refresh(&c, None)?);
    assert!(!ge_events::refresh(&c, None)?);
    assert_eq!(count()?, 1);
    Ok(())
}

#[test]
fn folding_a_store_twice_gives_the_same_rows() -> Result<()> {
    let c = db::connect(":memory:")?;
    db::migrate(&c)?;
    c.execute(
        "INSERT INTO items(item_id,name,members,updated_at) VALUES (1000,'x',1,0)",
        [],
    )?;
    for event in two_pcs() {
        c.execute(
            "INSERT INTO ge_bridge_events(t_ms,type,slot,body,received_at) VALUES (?,?,0,?,0)",
            rusqlite::params![
                event["t"].as_i64(),
                event["type"].as_str(),
                event.to_string()
            ],
        )?;
    }
    let dump = || -> Result<Vec<String>> {
        let mut out = Vec::new();
        for table in [
            "event_offers",
            "event_fills",
            "event_trips",
            "event_ledger_state",
        ] {
            let mut stmt = c.prepare(&format!("SELECT * FROM {table} ORDER BY rowid"))?;
            let columns = stmt.column_count();
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                let values = (0..columns)
                    .map(|i| row.get_ref(i).map(|v| format!("{v:?}")))
                    .collect::<rusqlite::Result<Vec<_>>>()?;
                out.push(format!("{table} {values:?}"));
            }
        }
        Ok(out)
    };
    ge_events::rebuild(&c)?;
    let first = dump()?;
    ge_events::rebuild(&c)?;
    assert_eq!(dump()?, first);
    Ok(())
}

#[test]
fn states_with_and_without_the_new_fields_load() -> Result<()> {
    let (state, _) = fold(&two_pcs()[..2])?;
    let mut json = serde_json::to_value(&state)?;
    assert_eq!(serde_json::from_value::<State>(json.clone())?, state);
    let object = json.as_object_mut().unwrap();
    object.remove("rules");
    object.remove("stale");
    json["slots"]["0"].as_object_mut().unwrap().remove("seen_t");
    let old = serde_json::from_value::<State>(json)?;
    assert_eq!((old.rules, old.stale.len()), (0, 0));
    assert_eq!(state.rules, RULES);
    Ok(())
}
