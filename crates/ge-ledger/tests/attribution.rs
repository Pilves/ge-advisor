//! Attribution depends on the exact response seen before an offer, even
//! when the client clock runs fast, the writer is delayed or a log is
//! rebuilt. Cases mirror the Python exposure, shown-row and GE event tests.
use ge_core::model::Candidate;
use ge_ledger::{Fields, Result, event_ledger, ge_bridge, ge_events, offer_ledger};
use ge_store::db::{self, row_value};
use rusqlite::Connection;
use serde_json::{Value, json};
use std::collections::BTreeSet;

const AT: i64 = 1_794_906_000;
const NOW: i64 = AT + 600;
const T: i64 = AT * 1000;
const ITEM: i64 = 4151;

fn account() -> Result<Connection> {
    let c = db::connect(":memory:")?;
    db::migrate(&c)?;
    Ok(c)
}
fn card(sold: f64) -> Candidate {
    let numbers = json!({"capture":0.05,"liquidity_tier":2,"buy_limit":70,"limit_remaining":50,
        "expected_completed_qty":sold,"shown":{"panel":"plan"}});
    Candidate {
        item_id: ITEM,
        name: "Whip".into(),
        passed: true,
        bid: Some(976),
        ask: Some(1100),
        qty: 20,
        selected: true,
        numbers: serde_json::from_value(numbers).unwrap(),
        ..Default::default()
    }
}

fn show(c: &Connection, ts: i64, sent: i64, card: Candidate) -> Result<BTreeSet<(i64, i64)>> {
    offer_ledger::persist_recommendations(
        c,
        &[card],
        ts,
        "session",
        None,
        None,
        Some(ts - 2),
        Some(sent),
    )
}
fn sample(c: &Connection, at: i64, sold: f64) -> Result<()> {
    let mut row = card(sold);
    row.numbers.insert("sell_end_at".into(), (at + 7200).into());
    show(c, at, at * 1000, row)?;
    Ok(())
}
fn placed() -> Value {
    json!({"t":T,"type":"placed","slot":3,"itemId":ITEM,"side":"buy","state":"BUYING",
        "price":976,"total":4334,"done":0,"spent":0})
}
fn post(c: &Connection, events: &[Value], at: i64) -> Result<()> {
    ge_events::save(
        c,
        &json!({"from":0,"to":100*events.len(),"anchor":"ab".repeat(32),
        "eof":true,"read_at":at*1000,"skipped":0,"events":events}),
        at,
        None,
    )?;
    Ok(())
}
fn link(c: &Connection) -> Result<Value> {
    Ok(c.query_row("SELECT * FROM event_offer_links", [], row_value)?)
}
fn count(c: &Connection) -> Result<i64> {
    Ok(
        c.query_row("SELECT count(*) FROM recommendation_exposures", [], |r| {
            r.get(0)
        })?,
    )
}
fn sample_json(v: &Value, key: &str) -> Value {
    serde_json::from_str(v.text(key)).unwrap()
}

/// A historical exposure may omit forecast JSON entirely or may have a
/// sampled expected quantity that differs from today's mutable summary.
fn seed(
    c: &Connection,
    id: i64,
    shown: i64,
    bid: i64,
    sold: Option<f64>,
    sampled: bool,
) -> Result<()> {
    c.execute(
        "INSERT INTO screener_recommendations
        (rec_id,fingerprint,mode,item_id,rec_buy_price,rec_sell_price,rec_qty,liquidity_tier,
         created_ts,last_seen_ts,assumed_capture_rate,expected_sold_qty)
        VALUES(?,?,'flip_now',?,?,1100,4334,2,?,?,0.05,?)",
        (id, format!("fp{id}"), ITEM, bid, shown, shown, sold),
    )?;
    let forecast =
        sampled.then(|| json!({"expected_sold_qty":sold,"recorded_at_ms":shown*1000}).to_string());
    c.execute(
        "INSERT INTO recommendation_exposures(rec_id,shown_ts,forecast_json) VALUES(?,?,?)",
        (id, shown, forecast),
    )?;
    Ok(())
}

#[test]
fn delayed_offer_keeps_the_first_exact_sample_even_after_pruning_and_rebuild() -> Result<()> {
    let c = account()?;
    sample(&c, AT - 650, 8.)?;
    sample(&c, AT - 200, 17.125)?;
    sample(&c, AT - 195, 19.)?;
    let mut same_second = card(20.);
    same_second
        .numbers
        .insert("limit_remaining".into(), 40.into());
    show(&c, AT - 200, T - 200_000, same_second)?;
    sample(&c, AT + 200, 54.)?;
    assert_eq!(count(&c)?, 3);
    let mut fill = placed();
    for (field, val) in [
        ("t", json!(T + 5000)),
        ("type", json!("fill")),
        ("done", json!(40)),
        ("spent", json!(39040)),
        ("qty", json!(40)),
        ("gp", json!(39040)),
    ] {
        fill[field] = val;
    }
    let sell = json!({"t":T+60_000,"type":"placed","slot":4,"itemId":ITEM,"side":"sell",
        "state":"SELLING","price":1100,"total":40,"done":0,"spent":0});
    let sold = json!({"t":T+62_000,"type":"fill","slot":4,"itemId":ITEM,"side":"sell",
        "state":"SELLING","price":1100,"total":40,"done":40,"spent":44000,"qty":40,"gp":44000});
    post(&c, &[placed(), fill, sell, sold], NOW)?;
    let frozen = link(&c)?;
    assert_eq!(frozen["status"], "app");
    assert_eq!(frozen["shown_ts"], AT - 200);
    assert_eq!(frozen["expected_sold_qty"], 17.125);
    assert_eq!(
        sample_json(&frozen, "shown_json")["sell_end_at"],
        AT - 200 + 7200
    );
    let earned = || {
        c.query_row("SELECT sum(profit_gp) FROM event_trips", [], |r| {
            r.get::<_, i64>(0)
        })
    };
    assert_eq!(earned()?, 44000 - 880 - 39040);
    c.execute_batch("DELETE FROM recommendation_exposures; DELETE FROM screener_recommendations;")?;
    ge_events::rebuild(&c)?;
    assert_eq!(ge_events::link_buys(&c, NOW + 60, true)?, 0);
    assert_eq!(link(&c)?, frozen);
    assert_eq!(earned()?, 44000 - 880 - 39040);
    Ok(())
}

#[test]
fn response_must_precede_both_placement_and_receipt() -> Result<()> {
    for (offset, delay, eligible) in [
        (199, 60, true),
        (200, 60, false),
        (201, 60, false),
        (199, 0, false),
        (-6000, -5, false),
    ] {
        let c = account()?;
        show(&c, AT - 10, T + offset, card(7.5))?;
        let mut buy = placed();
        buy["t"] = (T + 200).into();
        post(&c, &[buy], AT + delay)?;
        let got = link(&c)?;
        if eligible {
            assert_eq!(got["status"], "app");
            assert_eq!(got["shown_ts"], AT - 10);
            assert_eq!(got["expected_sold_qty"], 7.5);
            assert_eq!(
                sample_json(&got, "forecast_json")["recorded_at_ms"],
                T + offset
            );
        } else {
            assert_eq!(got["status"], "unknown");
            for k in [
                "rec_id",
                "shown_rec_id",
                "shown_json",
                "bid_arm",
                "ml_model",
                "forecast_json",
            ] {
                assert!(got[k].is_null(), "offset {offset}, delay {delay}, {k}");
            }
        }
    }
    Ok(())
}

#[test]
fn order_by_handoff_time_while_preserving_the_original_request_key() -> Result<()> {
    for (second_request, same_card) in [(-10, true), (-6, false), (-1900, true)] {
        let c = account()?;
        show(&c, AT - 6, T - 550, card(8.))?;
        let mut latest = card(19.);
        latest.numbers.insert("limit_remaining".into(), 40.into());
        if !same_card {
            latest.numbers.insert("bid_arm".into(), "join".into());
            latest.numbers.insert("bid_ref".into(), 976.into());
        }
        show(&c, AT + second_request, T - 150, latest)?;
        post(&c, &[placed()], NOW)?;
        let got = link(&c)?;
        assert_eq!(got["shown_ts"], AT + second_request);
        assert_eq!(got["expected_sold_qty"], 19.);
        assert_eq!(sample_json(&got, "shown_json")["expected_sold_qty"], 19.);
        assert_eq!(
            sample_json(&got, "forecast_json")["recorded_at_ms"],
            T - 150
        );
    }
    Ok(())
}

#[test]
fn same_second_night_tabs_retain_the_selected_window_in_either_write_order() -> Result<()> {
    for reversed in [false, true] {
        let c = account()?;
        let mut displays = [(-1800, 9), (-1100, 22), (100, 9)];
        if reversed {
            displays.swap(0, 1)
        }
        for (offset, hour) in displays {
            let sent = T + offset;
            let ts = sent / 1000;
            let mut row = card(10.);
            row.numbers.insert(
                "shown".into(),
                json!({"panel":"night","plan_sell_hour":hour}),
            );
            row.numbers
                .insert("sell_start_at".into(), (AT + hour * 3600).into());
            offer_ledger::persist_recommendations(
                &c,
                &[row],
                ts,
                "overnight",
                Some(AT + 28800),
                None,
                Some(ts),
                Some(sent),
            )?;
        }
        assert_eq!(count(&c)?, 3);
        post(&c, &[placed()], NOW)?;
        let got = link(&c)?;
        for field in ["forecast_json", "shown_json"] {
            let record = sample_json(&got, field);
            assert_eq!(record["plan_sell_hour"], 22);
            assert_eq!(record["sell_start_at"], AT + 22 * 3600);
        }
    }
    Ok(())
}

#[test]
fn a_raced_offer_recovers_only_provably_newer_forecasts() -> Result<()> {
    for prior in ["absent", "modern", "legacy", "legacy-panel"] {
        let c = account()?;
        if prior != "absent" {
            seed(&c, 1, AT - 60, 976, Some(7.), prior == "modern")?;
            if prior == "legacy-panel" {
                c.execute("UPDATE screener_recommendations SET record_only=1", [])?;
            }
        }
        let mut buy = placed();
        buy["t"] = (T + 1000).into();
        post(&c, &[buy], AT + 2)?;
        let before = link(&c)?;
        assert_eq!(
            before["status"],
            if matches!(prior, "absent" | "legacy-panel") {
                "unknown"
            } else {
                "app"
            }
        );
        let tx = c.unchecked_transaction()?;
        let inserted = show(&tx, AT, T, card(16.))?;
        let changed = ge_events::reconcile_sampled_buys(&tx, &inserted, AT, T, T + 2000)?;
        tx.commit()?;
        let after = link(&c)?;
        if prior == "legacy" {
            assert_eq!(changed, 0);
            assert_eq!(before, after);
        } else {
            assert_eq!(changed, 1);
            assert_eq!(after["status"], "app");
            assert_eq!(after["shown_ts"], AT);
            assert_eq!(after["expected_sold_qty"], 16.);
            assert_eq!(sample_json(&after, "forecast_json")["recorded_at_ms"], T);
            if prior == "legacy-panel" {
                assert_eq!(after["shown_rec_id"], 1);
                assert_eq!(after["shown_json"], before["shown_json"]);
            } else {
                assert_eq!(sample_json(&after, "shown_json")["recorded_at_ms"], T);
            }
        }
    }
    Ok(())
}

#[test]
fn relinking_repairs_bid_arm_eligibility_without_rewriting_the_forecast() -> Result<()> {
    for sold in [None, Some(12.5)] {
        let c = account()?;
        seed(&c, 1, AT - 120, 972, sold, true)?;
        seed(&c, 2, AT - 3600, 500, Some(5.), true)?;
        post(&c, &[placed()], NOW)?;
        let original = link(&c)?;
        assert_eq!(original["rec_id"], 1);
        c.execute("UPDATE screener_recommendations SET expected_sold_qty=99,rec_sell_price=1099 WHERE rec_id=1",[])?;
        assert_eq!(ge_events::link_buys(&c, NOW + 10, true)?, 0);
        assert_eq!(link(&c)?, original);
        for (id, arm, reference, test) in [(3, "plus1", 975, 1), (4, "join", 976, 0)] {
            seed(&c, id, AT - 150 + 30 * id, 976, Some(17.), true)?;
            c.execute(
                "UPDATE screener_recommendations SET bid_arm=?,bid_ref=? WHERE rec_id=?",
                (arm, reference, id),
            )?;
            assert_eq!(ge_events::link_buys(&c, NOW + 30 * id, true)?, 1);
            let got = link(&c)?;
            for k in [
                "rec_id",
                "rec_bid",
                "rec_ask",
                "rec_qty",
                "shown_ts",
                "forecast_json",
                "expected_sold_qty",
                "shown_json",
            ] {
                assert_eq!(got[k], original[k], "field {k} changed");
            }
            assert_eq!(got["bid_arm"], arm);
            assert_eq!(got["bid_ref"], reference as f64);
            assert_eq!(got["bid_test"], test);
        }
    }
    Ok(())
}

#[test]
fn failed_relink_rolls_back_the_whole_fold_then_retries() -> Result<()> {
    let c = account()?;
    seed(&c, 1, AT - 120, 972, Some(12.5), true)?;
    seed(&c, 2, AT - 3600, 500, Some(5.), true)?;
    post(&c, &[placed()], NOW)?;
    let frozen = link(&c)?;
    seed(&c, 3, AT - 30, 976, Some(99.), true)?;
    c.execute_batch(
        "UPDATE screener_recommendations SET bid_arm='plus1', bid_ref=975 WHERE rec_id=3;
        UPDATE event_ledger_state SET version=2;
        CREATE TRIGGER reject_update BEFORE UPDATE ON event_offer_links
        BEGIN SELECT RAISE(ABORT,'simulated rollback'); END;",
    )?;
    let version = || {
        c.query_row("SELECT version FROM event_ledger_state", [], |r| {
            r.get::<_, i64>(0)
        })
    };
    assert!(ge_events::refresh(&c, Some(NOW + 1)).is_err());
    assert_eq!(version()?, 2);
    assert_eq!(link(&c)?, frozen);
    c.execute_batch("DROP TRIGGER reject_update;")?;
    assert!(ge_events::refresh(&c, Some(NOW + 2))?);
    assert_eq!(version()?, event_ledger::VERSION);
    let relinked = link(&c)?;
    assert_eq!(relinked["forecast_json"], frozen["forecast_json"]);
    assert_eq!(relinked["bid_test"], 1);
    Ok(())
}

#[test]
fn a_record_only_row_is_not_the_bid_trial_and_retains_its_own_evidence() -> Result<()> {
    for canonical in [false, true] {
        let c = account()?;
        seed(&c, 1, AT - 3600, 500, Some(8.), true)?;
        if canonical {
            seed(&c, 2, AT - 300, 976, Some(10.), true)?;
            c.execute(
                "UPDATE screener_recommendations SET bid_arm='plus1',bid_ref=975 WHERE rec_id=2",
                [],
            )?;
        }
        let mut idea = card(12.5);
        idea.numbers.insert("record_only".into(), true.into());
        idea.numbers.insert("bid_arm".into(), "join".into());
        idea.numbers.insert("bid_ref".into(), 976.into());
        idea.numbers
            .insert("shown".into(), json!({"panel":"idea","rank":2}));
        let inserted = show(&c, AT - 60, T - 60_000, idea)?;
        let shown_id = inserted.first().unwrap().1;
        post(&c, &[placed()], NOW)?;
        let got = link(&c)?;
        assert_eq!(got["status"], if canonical { "app" } else { "none" });
        if canonical {
            assert_eq!(got["rec_id"], 2);
            assert_eq!(got["bid_test"], 1);
            assert_eq!(got["bid_arm"], "plus1");
        } else {
            assert!(got["rec_id"].is_null() && got["bid_test"].is_null());
        }
        assert_eq!(got["shown_rec_id"], shown_id);
        let detail = sample_json(&got, "shown_json");
        assert_eq!(detail["panel"], "idea");
        assert_eq!(detail["expected_sold_qty"], 12.5);
        for (days, n) in [(3, if canonical { 2 } else { 1 }), (31, 0)] {
            offer_ledger::persist_recommendations(
                &c,
                &[],
                AT + days * 86400,
                "session",
                None,
                None,
                None,
                None,
            )?;
            assert_eq!(count(&c)?, n);
            assert_eq!(link(&c)?, got);
        }
    }
    Ok(())
}

#[test]
fn latest_ml_or_trial_exposure_after_placement_cannot_replace_the_earlier_match() -> Result<()> {
    let c = account()?;
    seed(&c, 1, AT - 300, 976, Some(9.), true)?;
    seed(&c, 2, AT, 976, Some(99.), true)?;
    c.execute_batch(
        "UPDATE screener_recommendations SET bid_arm='join',bid_ref=976 WHERE rec_id=1;
        UPDATE screener_recommendations SET ml_model='new' WHERE rec_id=2;",
    )?;
    c.execute(
        "UPDATE recommendation_exposures SET forecast_json=json_set(forecast_json,
        '$.recorded_at_ms',?) WHERE rec_id=2",
        [T + 800],
    )?;
    post(&c, &[placed()], NOW)?;
    let got = link(&c)?;
    assert_eq!(got["rec_id"], 1);
    assert_eq!(got["shown_rec_id"], 1);
    assert!(got["ml_model"].is_null());
    assert_eq!(got["bid_test"], 1);
    assert_eq!(got["expected_sold_qty"], 9.);
    Ok(())
}

#[test]
fn coverage_starts_on_response_handoff_and_expires_at_retention() -> Result<()> {
    for (delta, now, status) in [
        (0, NOW, "none"),
        (1, NOW, "unknown"),
        (0, NOW + 3 * 86400, "unknown"),
    ] {
        let c = account()?;
        show(&c, AT - 3600, T - 1800 * 1000 + delta, card(5.))?;
        let mut e = placed();
        e["price"] = 800.into();
        post(&c, &[e], now)?;
        assert_eq!(link(&c)?["status"], status);
    }
    Ok(())
}

fn snapshot(saved: i64, occupied: bool) -> Value {
    let slots=(0..8).map(|i|{
        if occupied && i==0{
            json!({"slot":0,"state":"BUYING","price":976,"qty":20,"item_id":ITEM,"filled":0,"spent":0,"seen":true})
        }else{
            json!({"slot":i,"state":"EMPTY","price":0,"qty":0,"item_id":0,"filled":0,"spent":0,"seen":true})
        }
    }).collect::<Vec<_>>();
    json!({"saved_at":saved,"logged_in":true,"bank_seen":saved,"bank_loaded":true,
        "inventory_loaded":true,"ge_loaded":true,"bank_cash":0,"inventory_cash":0,"slots":slots})
}

#[test]
fn snapshot_matching_requires_evidence_before_the_opening_bracket() -> Result<()> {
    let c = account()?;
    sample(&c, AT - 60, 7.5)?;
    let mut later = card(19.);
    later.numbers.insert("bid_arm".into(), "join".into());
    later.numbers.insert("bid_ref".into(), 976.into());
    show(&c, AT + 10, T + 10_000, later)?;
    ge_bridge::save(&c, &snapshot(AT, false), AT, None)?;
    ge_bridge::save(&c, &snapshot(AT + 60, true), AT + 60, None)?;
    let row = c.query_row("SELECT * FROM offer_lifecycles", [], row_value)?;
    assert_eq!(row["recommendation_id"], 1);
    assert_eq!(row["attribution_status"], "EXACT");
    for retry in [false, true] {
        let c = account()?;
        ge_bridge::save(&c, &snapshot(AT + 5, false), AT, None)?;
        sample(&c, AT + 2, 10.)?;
        if retry {
            ge_bridge::save(&c, &snapshot(AT + 5, false), AT + 7, None)?;
        }
        ge_bridge::save(
            &c,
            &snapshot(AT + 10, true),
            AT + if retry { 10 } else { 5 },
            None,
        )?;
        let row = c.query_row("SELECT * FROM offer_lifecycles", [], row_value)?;
        assert!(row["recommendation_id"].is_null());
    }
    Ok(())
}

/// A, shown 45 s before the buy, and B, shown `after_ms` after it: both at the placed price, both
/// with a sampled forecast. The buy is placed at server time T; its stamp is the game PC's clock.
fn placed_on_another_clock(lead_ms: i64, delay_s: i64, after_ms: i64) -> Result<Value> {
    let c = account()?;
    seed(&c, 1, AT - 45, 976, Some(9.), true)?;
    seed(&c, 2, AT, 976, Some(99.), true)?;
    c.execute(
        "UPDATE recommendation_exposures SET forecast_json=json_set(forecast_json,
        '$.recorded_at_ms',?) WHERE rec_id=2",
        [T + after_ms],
    )?;
    let mut buy = placed();
    buy["t"] = (T + lead_ms).into();
    post(&c, &[buy], AT + delay_s)?;
    link(&c)
}

#[test]
fn a_fast_pc_clock_keeps_the_link_and_withholds_only_the_forecast() -> Result<()> {
    // (clock lead ms, upload delay s); 4.2 s is the most seen on the game PC.
    for (lead, delay) in [(1_010, 0), (4_200, 0), (4_200, 2), (30_000, 0)] {
        let got = placed_on_another_clock(lead, delay, 500)?;
        assert_eq!(got["status"], "app", "lead {lead}, delay {delay}");
        assert_eq!(got["rec_id"], 1, "lead {lead}, delay {delay}");
        assert_eq!(got["shown_rec_id"], 1);
        assert_eq!(got["shown_ts"], AT - 45);
        assert_eq!(got["rec_ask"], 1100);
        assert!(got["forecast_json"].is_null() && got["expected_sold_qty"].is_null());
        assert!(sample_json(&got, "shown_json")["expected_sold_qty"].is_null());
    }
    Ok(())
}

#[test]
fn a_pick_shown_after_the_buy_never_wins_on_a_fast_clock() -> Result<()> {
    // The lead exceeds the gap between the two exposures, so B's time is before the buy's stamp.
    for lead in [1_010, 4_200, 50_000, 3_600_000] {
        for after in [1, 500, 3_000] {
            let got = placed_on_another_clock(lead, 0, after)?;
            assert_ne!(got["rec_id"], 2, "lead {lead}, shown {after} ms after");
            assert_ne!(
                got["shown_rec_id"], 2,
                "lead {lead}, shown {after} ms after"
            );
            // Too far ahead to place the earlier pick before the buy: say unknown, never "none".
            if lead > 45_000 {
                assert_eq!(got["status"], "unknown");
            }
        }
    }
    Ok(())
}

#[test]
fn a_pick_shown_after_the_buy_loses_although_it_precedes_the_late_receipt() -> Result<()> {
    // The upload took 2 s on a clock 4.2 s ahead: only the lead shuts the later pick out.
    let got = placed_on_another_clock(4_200, 2, 500)?;
    assert_eq!(
        (&got["rec_id"], &got["shown_rec_id"]),
        (&1.into(), &1.into())
    );
    Ok(())
}

#[test]
fn a_stamp_within_the_receipt_second_loses_no_pick() -> Result<()> {
    // Receipt is stored in whole seconds, so this stamp does not show a fast clock.
    let c = account()?;
    seed(&c, 1, AT - 1, 976, Some(9.), true)?;
    c.execute(
        "UPDATE recommendation_exposures SET forecast_json=json_set(forecast_json,
        '$.recorded_at_ms',?)",
        [T - 500],
    )?;
    let mut buy = placed();
    buy["t"] = (T + 800).into();
    post(&c, &[buy], AT)?;
    assert_eq!(link(&c)?["expected_sold_qty"], 9.);
    Ok(())
}

#[test]
fn a_slow_pc_clock_keeps_the_earlier_pick_and_its_forecast() -> Result<()> {
    for lead in [-1_000, -5_000, -30_000] {
        let got = placed_on_another_clock(lead, 0, 500)?;
        assert_eq!(got["rec_id"], 1, "lead {lead}");
        assert_eq!(got["expected_sold_qty"], 9., "lead {lead}");
    }
    Ok(())
}
