//! Differential replay of the Python fold recorded in replay.json. Its generator,
//! tests/reference.py, is kept at the archive/python-app tag. SHA-256 covers
//! ordered raw SQLite rows, including JSON text, IDs, money, and nullable columns.
use std::collections::BTreeMap;

use ge_ledger::{
    Error, Result, bank_snapshot, bid_test, bridge_views, calibration, fill_record, fu_snapshot,
    ge_bridge, ge_events, holding_watch, lead, membership, offer_ledger, shadow_scores,
    shown_sells,
};
use ge_store::{config::Config, db};
use rusqlite::{Connection, types::ValueRef};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct Replay {
    steps: Vec<Step>,
    hashes: BTreeMap<String, String>,
    batches: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct Step {
    kind: String,
    now: i64,
    payload: Value,
    reader: Option<String>,
    result: Value,
}

fn fixture() -> Replay {
    serde_json::from_str(include_str!("replay.json")).unwrap()
}

fn connection() -> Result<Connection> {
    let c = db::connect(":memory:")?;
    db::migrate(&c)?;
    Ok(c)
}

fn apply(conn: &Connection, step: &Step) -> Result<Value> {
    let p = &step.payload;
    let now = step.now;
    match step.kind.as_str() {
        "sql" => {
            conn.execute(p.as_str().unwrap(), [])?;
        }
        "bank" => bank_snapshot::save(conn, p, now)?,
        "fu" => fu_snapshot::save(conn, p, now)?,
        "board" => ge_bridge::save(conn, p, now, Some(&Config::default()))?,
        "summary" => return bridge_views::flip_profit(conn, now, p.as_str().unwrap()),
        "report" => {
            return bridge_views::profit_report(
                conn,
                now,
                p.as_str().unwrap(),
                ge_bridge::load(conn, now)?.as_ref(),
            );
        }
        "gaps" => return Ok(json!(bridge_views::log_gaps(conn, now)?)),
        "show" => {
            let tx = conn.unchecked_transaction()?;
            offer_ledger::mark_shown_started(&tx, now)?;
            let cards: Vec<ge_core::model::Candidate> = serde_json::from_value(p["cards"].clone())?;
            let scores = serde_json::from_value(p["scores"].clone())?;
            let inserted = offer_ledger::persist_recommendations(
                &tx,
                &cards,
                now,
                p["mode"].as_str().unwrap(),
                p["end"].as_i64(),
                Some(&scores),
                Some(now - 1),
                p["sent"].as_i64(),
            )?;
            tx.commit()?;
            return Ok(json!(inserted));
        }
        "bootstrap" => {
            let start = now - 25_200;
            let mut buys = vec![];
            for i in 0..90i64 {
                let item_id = 1 + (i / 3) % 5;
                let arm = ge_core::placement::ARMS[(i % 3) as usize].into();
                let placed = start + i;
                let qty = 3 + i % 11;
                let unit = if i < 45 { 99 } else { 1014 };
                let filled = i % 7 != 2;
                let wait = i * 41 % 1300;
                let profit = qty * 31 - i * 3;
                buys.push(bid_test::Buy {
                    offer_id: i,
                    item_id,
                    arm,
                    reference: unit as f64 + 0.9,
                    total: 100,
                    placed,
                    stop: placed + 800.max(wait + 200),
                    fills: if filled {
                        vec![(placed + wait, qty, Some(qty * unit))]
                    } else {
                        vec![]
                    },
                    priced: if filled { (qty, qty * unit) } else { (0, 0) },
                    sold: if filled { (qty, profit) } else { (0, 0) },
                    exempt: i % 4 == 0,
                    realised_6h: Some(if filled { profit } else { 0 }),
                });
            }
            let prices = (1..=5)
                .map(|item| {
                    (
                        item,
                        (0..20)
                            .map(|k| ge_core::model::Bucket {
                                ts: start + k * 300,
                                avg_high: Some((103 + item + k) as f64),
                                high_vol: 11.,
                                avg_low: Some((101 + item) as f64),
                                low_vol: 8.,
                            })
                            .collect(),
                    )
                })
                .collect();
            return bid_test::outcomes(&buys, &prices, now, bid_test::SEED, None);
        }
        "watch" => {
            let cfg = Config::default();
            holding_watch::save(conn, p.as_i64().unwrap(), now, &cfg)?;
            return Ok(json!(holding_watch::plans(conn, now, &cfg)?));
        }
        "sell" => {
            return Ok(json!(shown_sells::record_quietly(
                conn,
                p.as_array().unwrap(),
                now
            )));
        }
        "panels" => {
            let cfg = Config::default();
            let params = ge_core::model::Params::default();
            bid_test::mark_started(conn, now - 30)?;
            let outcomes = bid_test::load(conn, now, &cfg)?;
            return Ok(json!({
                "status":bid_test::status(conn,now,true)?,
                "outcomes":outcomes,
                "conclusions":bid_test::conclusions(&outcomes),
                "shadow":shadow_scores::panel(conn,now)?,
                "capture":calibration::capture_estimates(conn,now,&cfg,&params)?,
                "summary":offer_ledger::summary(conn)?,
                "fills":offer_ledger::fill_speed_samples(conn,offer_ledger::FILL_TIME_QUALITY_S,None)?,
                "fill_record":fill_record::load(conn,now,&cfg)?,
                "lead":lead::load(conn,now,&cfg,&params)?,
                "lead_pairs":lead::outcomes(conn,now)?,
                "watches":holding_watch::plans(conn,now,&cfg)?,
                "holdings":bridge_views::holdings(conn,ge_bridge::load(conn,now)?.as_ref(),now,&Default::default())?,
            }));
        }
        "membership" => {
            let zone = p.as_str().unwrap();
            let date = jiff::Timestamp::from_second(now)?
                .in_tz(zone)?
                .date()
                .checked_add(jiff::Span::new().days(6))?;
            let mut plan = membership::configure(conn, None, now, zone, date, 3, 3, None)?;
            let initial = membership::view(conn, &plan, now)?;
            membership::redeem(conn, &mut plan, now, Some(29_202_001))?;
            membership::save(conn, &plan)?;
            let mut report =
                bridge_views::profit_report(conn, now, zone, ge_bridge::load(conn, now)?.as_ref())?;
            membership::apply_to_report(&mut report, &plan, now)?;
            return Ok(json!({"initial":initial,"plan":membership::load(conn)?,"report":report}));
        }
        "events" => return ge_events::save(conn, p, now, step.reader.as_deref()),
        "forget" => ge_events::forget(conn, &serde_json::from_value(p.clone())?)?,
        "unforget" => {
            return Ok(
                ge_events::unforget(conn, p[0].as_i64().unwrap(), p[1].as_i64().unwrap())?.into(),
            );
        }
        "rebuild" => ge_events::rebuild(conn)?,
        other => panic!("unknown fixture operation {other}"),
    }
    Ok(Value::Null)
}

/// What the fold's state gained after the fixture was recorded (`RULES`). Without it the state
/// text must still be the Python fold's, byte for byte.
fn as_recorded(state: &str) -> String {
    let mut parts = state
        .strip_suffix(r#", "stale": {}, "rules": 1}"#)
        .map(|s| format!("{s}}}"))
        .unwrap_or_else(|| state.to_owned())
        .split(r#", "seen_t": "#)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    for part in parts.iter_mut().skip(1) {
        *part = part
            .trim_start_matches(|c: char| c.is_ascii_digit())
            .to_owned();
    }
    parts.concat()
}

fn dump(conn: &Connection, table: &str) -> Result<Vec<Vec<Value>>> {
    let mut stmt = conn.prepare(&format!("SELECT * FROM {table} ORDER BY rowid"))?;
    let count = stmt.column_count();
    let mut rows = stmt.query([])?;
    let mut out = vec![];
    while let Some(row) = rows.next()? {
        let mut values = vec![];
        for i in 0..count {
            values.push(match row.get_ref(i)? {
                ValueRef::Null => Value::Null,
                ValueRef::Integer(x) => Value::from(x),
                ValueRef::Real(x) => Value::from(x),
                ValueRef::Text(s) if table == "event_ledger_state" => {
                    Value::from(as_recorded(std::str::from_utf8(s).unwrap()))
                }
                ValueRef::Text(s) => Value::from(std::str::from_utf8(s).unwrap()),
                ValueRef::Blob(_) => panic!("unexpected blob in fixture"),
            });
        }
        out.push(values);
    }
    Ok(out)
}

#[test]
fn raw_tables_match_the_python_fold() -> Result<()> {
    let replay = fixture();
    let conn = connection()?;
    for (idx, step) in replay.steps.iter().enumerate() {
        let actual = apply(&conn, step)?;
        if let Some(fields) = step.result.as_object() {
            for (key, value) in fields {
                assert_eq!(
                    &actual[key], value,
                    "step {idx} ({}) field {key}",
                    step.kind
                );
            }
        }
        assert_eq!(actual, step.result, "step {idx} ({})", step.kind);
        assert!(conn.is_autocommit());
    }
    for (table, expected) in replay.hashes {
        let rows = dump(&conn, &table)?;
        assert!(!rows.is_empty());
        let hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&rows)?));
        assert_eq!(hash, expected, "{table}: {rows:?}");
    }
    assert!(ge_events::active(&conn)?);
    let snap = ge_bridge::load(&conn, 1_794_906_042)?;
    let held = bridge_views::holdings(&conn, snap.as_ref(), 1_794_906_042, &Default::default())?;
    assert_eq!(held["rows"][0]["qty"], 2);
    assert_eq!(held["rows"][0]["cost_gp"], 118);
    assert_eq!(held["rows"][0]["cost_status"], "partial");
    assert_eq!(held["forgotten"][0]["item_id"], 12627);
    assert_eq!(offer_ledger::summary(&conn)?["realised_profit_gp"], 240);
    Ok(())
}

#[test]
fn raw_cursor_survives_a_failed_derivation_and_retries() -> Result<()> {
    let conn = connection()?;
    let step = fixture()
        .steps
        .into_iter()
        .find(|s| s.kind == "events")
        .unwrap();
    conn.execute_batch(
        "CREATE TRIGGER reject_fill BEFORE INSERT ON event_fills
        BEGIN SELECT RAISE(ABORT,'test rollback'); END;",
    )?;
    assert!(matches!(apply(&conn, &step), Err(Error::Sqlite(_))));
    assert_eq!(ge_events::cursor(&conn, None)?["offset"], 900);
    assert_eq!(dump(&conn, "ge_bridge_events")?.len(), 8);
    assert!(dump(&conn, "event_offers")?.is_empty());
    assert!(!ge_events::active(&conn)?);
    conn.execute_batch("DROP TRIGGER reject_fill")?;
    assert_eq!(apply(&conn, &step)?["inserted"], 0);
    assert!(ge_events::active(&conn)?);
    assert_eq!(dump(&conn, "event_fills")?.len(), 4);
    Ok(())
}

#[test]
fn a_snapshot_is_one_write_boundary_and_the_bank_is_independent() -> Result<()> {
    let conn = connection()?;
    let mut steps = fixture().steps.into_iter().filter(|s| s.kind == "board");
    let empty = steps.next().unwrap();
    let mut buy = steps.next().unwrap();
    apply(&conn, &empty)?;
    let before = ge_bridge::load(&conn, empty.now)?;
    conn.execute_batch(
        "CREATE TRIGGER reject_count BEFORE INSERT ON ge_bridge_buy_observations
        BEGIN SELECT RAISE(ABORT,'test rollback'); END;",
    )?;
    assert!(matches!(apply(&conn, &buy), Err(Error::Sqlite(_))));
    assert_eq!(before, ge_bridge::load(&conn, empty.now)?);
    assert!(dump(&conn, "offer_fill_events")?.is_empty());
    assert!(dump(&conn, "offer_lifecycles")?.is_empty());
    conn.execute_batch("DROP TRIGGER reject_count")?;
    buy.payload["bank"] = json!([{"item_id":1,"qty":false}]);
    apply(&conn, &buy)?;
    assert!(bank_snapshot::load(&conn)?.is_none());
    assert_eq!(dump(&conn, "offer_fill_events")?.len(), 1);
    buy.payload["inventory_cash"] = json!(33);
    assert!(matches!(apply(&conn, &buy), Err(Error::Invalid(_))));
    assert_eq!(
        ge_bridge::load(&conn, buy.now)?.unwrap()["inventory_cash"],
        100000
    );
    Ok(())
}

#[test]
fn concurrent_reader_positions_do_not_rewind_other_readers() -> Result<()> {
    let c = connection()?;
    let mut packet = json!({"from":0,"to":100,"anchor":"a".repeat(64),"eof":true,
                "read_at":1_794_906_010_000i64,"skipped":0,"events":[]});
    let now = 1_794_906_010;
    ge_events::save(&c, &packet, now, None)?;
    let first = ge_events::cursor(&c, None)?;
    let browser = "1".repeat(32);
    packet["base"] = first.clone();
    packet["to"] = 200.into();
    packet["anchor"] = "b".repeat(64).into();
    ge_events::save(&c, &packet, now, Some(&browser))?;
    assert_eq!(ge_events::cursor(&c, None)?, first);
    packet["to"] = 300.into();
    assert_eq!(
        ge_events::save(&c, &packet, now, Some(&browser))?["offset"],
        200
    );
    packet["base"] = ge_events::cursor(&c, Some(&browser))?;
    packet["to"] = 0.into();
    packet["anchor"] = "".into();
    assert_eq!(
        ge_events::save(&c, &packet, now, Some(&browser))?["offset"],
        200
    );
    assert!(ge_events::check_reader(Some(&"A".repeat(32))).is_err());
    Ok(())
}

#[test]
fn fractional_gp_and_non_whitelisted_data_never_enter_a_snapshot() -> Result<()> {
    let c = connection()?;
    let snapshot = fixture()
        .steps
        .into_iter()
        .find(|s| s.kind == "board")
        .unwrap();
    for x in [
        json!(-1),
        json!(false),
        json!(1.0),
        json!("5"),
        json!(1u64 << 63),
    ] {
        let mut invalid = snapshot.payload.clone();
        invalid["inventory_cash"] = x;
        assert!(matches!(
            ge_bridge::save(&c, &invalid, snapshot.now, None),
            Err(Error::Invalid(_))
        ));
    }
    let mut invalid = snapshot.payload.clone();
    invalid["name"] = json!("extra");
    assert!(ge_bridge::save(&c, &invalid, snapshot.now, None).is_err());
    assert!(ge_bridge::load(&c, snapshot.now)?.is_none());
    Ok(())
}

/// A full-log upload and a replay at the same cursor. The first event
/// offsets each 256-row boundary so an offer can span two fold batches.
#[test]
fn batches_replay_and_late_events_match_python_at_large_gp() -> Result<()> {
    let conn = connection()?;
    let start = 1_794_906_000i64;
    let mut events = vec![json!({"type":"login","t":start*1000})];
    for i in 0..137i64 {
        let item = 4151 + i % 3;
        let qty = if i % 4 == 0 { 12_345_679 } else { 17 + i };
        for direction in 0..2 {
            let at = start + i * 10 + direction * 5 + 1;
            let price = 2_000_000_000 + direction * 10_000_000 + i;
            let spent = price * qty + if direction == 0 { -1 } else { 1 };
            let (side, active, finished) = if direction == 0 {
                ("buy", "BUYING", "BOUGHT")
            } else {
                ("sell", "SELLING", "SOLD")
            };
            for (kind, offset) in [("placed", 0), ("fill", 1), ("completed", 1), ("cleared", 2)] {
                let mut event = json!({"type":kind,"t":(at+offset)*1000,"side":side,"slot":i%8,
                    "state":if kind=="completed"{finished}else{active},"itemId":item,"price":price,
                    "total":qty,"done":if offset==0{0}else{qty},"spent":if offset==0{0}else{spent}});
                if kind == "fill" {
                    event["qty"] = qty.into();
                    event["gp"] = spent.into();
                }
                events.push(event);
            }
        }
    }
    let now = start + 1400;
    let mut packet = json!({"from":0,"to":45000,"anchor":"ac".repeat(32),"eof":true,
        "read_at":now*1000,"skipped":0,"events":events});
    assert_eq!(
        ge_events::save(&conn, &packet, now, None)?["inserted"],
        1097
    );
    assert_eq!(ge_events::save(&conn, &packet, now, None)?["inserted"], 0);
    packet["from"] = 45000.into();
    packet["to"] = 45100.into();
    packet["events"] = json!([{"type":"logout","t":start*1000+500}]);
    assert_eq!(ge_events::save(&conn, &packet, now, None)?["inserted"], 1);
    let expected = fixture().batches;
    for _ in 0..2 {
        for (table, digest) in &expected {
            let rows = dump(&conn, table)?;
            let hash = format!("{:x}", Sha256::digest(serde_json::to_vec(&rows)?));
            assert_eq!(&hash, digest, "{table}, {} rows", rows.len());
        }
        ge_events::rebuild(&conn)?;
    }
    Ok(())
}

#[test]
fn oversized_derived_totals_do_not_wrap_or_unwind() -> Result<()> {
    use ge_ledger::profit::per_hour;
    assert_eq!(per_hour(7, 7200), Some(4));
    assert_eq!(per_hour(5, 7200), Some(2));
    assert_eq!(per_hour(1i64 << 62, 1), None);
    assert_eq!(per_hour(i64::MIN, 3600), Some(i64::MIN));
    let conn = connection()?;
    conn.execute_batch(
        "INSERT INTO items(item_id,name,members,buy_limit,updated_at)
        VALUES(139,'Prayer(3)',1,70,0),(141,'Prayer(2)',1,70,0),(143,'Prayer(1)',1,70,0)",
    )?;
    let now = 1_794_906_010i64;
    let events = (1..=2)
        .map(|i| {
            json!({
                "type":"decant","t":now*1000-i,"doses":1i64<<62,
                "from":[{"id":141,"quantity":1i64<<61}],"to":[{"id":143,"quantity":1i64<<62}]
            })
        })
        .collect::<Vec<_>>();
    let packet = json!({"from":0,"to":100,"anchor":"aa".repeat(32),"eof":true,
        "read_at":now*1000,"skipped":0,"events":events});
    ge_events::save(&conn, &packet, now, None)?;
    let ge = json!({"saved_at":now,"inventory_loaded":true,"slots":[],"inventory":[]});
    assert!(matches!(
        bridge_views::holdings(&conn, Some(&ge), now, &Default::default()),
        Err(Error::Overflow)
    ));
    Ok(())
}

/// Convert a populated combined database with all original SQLite migrations,
/// then reopen the attached pair twice. All 22 private tables must retain the
/// Python digests, including old event state, links and serialized samples.
#[test]
fn populated_combined_ledger_survives_the_storage_split() -> Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let cfg = Config {
        db_path: dir.path().join("market.db"),
        ..Config::default()
    };
    let replay = fixture();
    {
        let c = db::connect(&cfg.db_path)?;
        db::migrate(&c)?;
        for step in &replay.steps {
            apply(&c, step)?;
        }
    }
    for _ in 0..2 {
        db::initialize_storage(&cfg)?;
        let c = db::account_connection(&cfg)?;
        assert_eq!(db::version(&c)?, 8);
        assert!(db::pending_migrations(&c)?.is_empty());
        assert!(!c.prepare("PRAGMA foreign_key_check")?.exists([])?);
        assert!(ge_events::active(&c)?);
        assert!(!ge_events::refresh(&c, None)?);
        for (table, expected) in &replay.hashes {
            let rows = dump(&c, table)?;
            let digest = format!("{:x}", Sha256::digest(serde_json::to_vec(&rows)?));
            assert_eq!(&digest, expected, "migrated {table}");
            assert!(
                !c.prepare("SELECT 1 FROM market.sqlite_schema WHERE name=?")?
                    .exists([table])?
            );
        }
        let snapshot = ge_bridge::load(&c, 1_794_906_042)?;
        let held =
            bridge_views::holdings(&c, snapshot.as_ref(), 1_794_906_042, &Default::default())?;
        assert_eq!(held["rows"][0]["cost_gp"], 118);
        assert_eq!(held["rows"][0]["cost_status"], "partial");
    }
    Ok(())
}

/// An account may pre-date both allowance accounting (v20) and removal of
/// guessed slot costs (v23). Apply the shipped SQL up to its original version.
fn migrate_legacy(c: &Connection, last: usize) -> Result<()> {
    let source =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../src/ge_advisor/migrations");
    let mut files = std::fs::read_dir(source)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|file| file.extension().is_some_and(|ext| ext == "sql"))
        .collect::<Vec<_>>();
    files.sort();
    let applied = db::version(c)? as usize;
    for (n, file) in files.iter().enumerate().take(last).skip(applied) {
        let tx = c.unchecked_transaction()?;
        tx.execute_batch(&std::fs::read_to_string(file).unwrap())?;
        tx.pragma_update(None, "user_version", n as i64 + 1)?;
        tx.commit()?;
    }
    assert_eq!(db::version(c)?, last as i64);
    Ok(())
}

#[test]
fn old_board_is_seeded_once_only_for_visible_slots() -> Result<()> {
    for trusted in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config {
            db_path: dir.path().join("old.db"),
            ..Config::default()
        };
        let empty = fixture()
            .steps
            .into_iter()
            .find(|step| step.kind == "board")
            .unwrap();
        let t = empty.now;
        let mut data = empty.payload.clone();
        data["slots"][0] = json!({"state":"BOUGHT","slot":0,"price":100,"qty":10,
            "filled":10,"spent":1000,"seen":trusted,"item_id":2});
        {
            let c = db::connect(&cfg.db_path)?;
            migrate_legacy(&c, 19)?;
            c.execute(
                "INSERT INTO ge_bridge_snapshot VALUES(1,?,?,?)",
                (t, t + 30, ge_ledger::json_ascii(&data)?),
            )?;
        }
        db::initialize_storage(&cfg)?;
        let c = db::account_connection(&cfg)?;
        let usage = ge_bridge::buy_observations(&c, t + 30)?;
        assert_eq!(usage.len(), usize::from(trusted));
        if trusted {
            assert_eq!(usage[0]["qty"], 10);
            assert_eq!(usage[0]["expires_at"], t + 30 + 14_400);
            assert_eq!(usage[0]["unit_cost"], 0);
        }
        ge_bridge::save(&c, &data, t + 60, None)?;
        let mut cleared = empty.payload;
        cleared["saved_at"] = (t + 90).into();
        ge_bridge::save(&c, &cleared, t + 90, None)?;
        assert_eq!(ge_bridge::buy_observations(&c, t + 90)?, usage);
        assert!(ge_bridge::buy_observations(&c, t + 30 + 14_400)?.is_empty());
        assert!(!c.prepare("PRAGMA foreign_key_check")?.exists([])?);
    }
    Ok(())
}

#[test]
fn legacy_cost_from_a_later_sell_is_cleared_without_erasing_usage() -> Result<()> {
    let c = db::connect(":memory:")?;
    migrate_legacy(&c, 20)?;
    c.execute_batch(
        "INSERT INTO ge_bridge_buy_observations
        (slot,episode,item_id,qty,source_at,detected_at,expires_at,basis)
        VALUES(0,1,811,100,100,100,14500,'fill_increase');
        INSERT INTO ge_bridge_buy_slots VALUES
        (0,1,'SELLING',25975,2817622,1,1,2817622,160,160);",
    )?;
    migrate_legacy(&c, 21)?;
    assert_eq!(
        ge_bridge::buy_observations(&c, 200)?[0]["unit_cost"],
        2_817_622
    );
    db::migrate(&c)?;
    let retained = ge_bridge::buy_observations(&c, 200)?;
    assert_eq!(retained[0]["qty"], 100);
    assert_eq!(retained[0]["unit_cost"], 0);
    Ok(())
}
