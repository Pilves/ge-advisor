use super::*;
use ge_store::db;

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/support/market.rs"
));

fn session() -> Params {
    Params {
        bid_experiment: false,
        ..settings::load_params("session")
    }
}

#[test]
fn full_board_suggests_one_slot_sized_from_the_smallest_offer_or_cash() -> Result<()> {
    for (cash, source, quantity) in [(30_000, "offer", 40), (50_050, "free", 50)] {
        let (_dir, cfg, conn) = market()?;
        save_board(&conn, &cfg, 8, cash)?;
        let p = session();
        let q = PlanQuery::default();
        let c = Cockpit::new(&conn, &cfg, NOW, &q, &p, None)?;
        assert!(c.plan_rows()?.is_empty());
        let buy = c.buy_context()?;
        let row = &buy["rows"][0];
        assert_eq!(buy["reason"], Value::Null);
        assert_eq!(
            buy["next_up"],
            json!({"source":source,"amount":quantity*1001})
        );
        assert_eq!(
            (
                row.int("item_id"),
                row.int("bid"),
                row.int("ask"),
                row.int("qty")
            ),
            (WHIP, 1001, 1099, quantity)
        );
        assert_eq!(row["chart"]["low"], 1000);
        assert_eq!(row["chart"]["high"], 1100);
        assert_eq!(row["exit_until"], T + 601);
        assert!(row["fills"]["buy"]["estimate_h"].is_number());
        assert!(buy.list("ideas").is_empty());
        assert_eq!(c.daylow()?["rows"], json!([]));
        assert!(c.idle()?.is_null());
    }
    Ok(())
}

#[test]
fn funded_live_slot_idle_line_and_published_model_share_the_same_plan() -> Result<()> {
    let (_dir, mut cfg, conn) = market()?;
    cfg.ml_live_dir =
        Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/ml_slot"));
    save_board(&conn, &cfg, 7, 30_000)?;
    conn.execute(
        "INSERT INTO ge_bridge_events (event_id,t_ms,type,slot,body,received_at)
        VALUES (1,?1,'start',NULL,'{}',?2)",
        ((NOW - 1800) * 1000, NOW - 1800),
    )?;
    let p = session();
    let q = PlanQuery::default();
    let c = Cockpit::new(&conn, &cfg, NOW, &q, &p, None)?;
    assert_eq!(c.idle()?, json!({"slots":1,"cash":30000,"empty_s":1800}));
    let buy = c.buy_context()?;
    let row = &buy["rows"][0];
    assert!(buy["next_up"].is_null());
    assert_eq!(row["qty"], 29);
    assert_eq!(row["numbers"]["ml_ranked"], "warm-20261120-6b4032099fb7");
    assert!(buy["meta"]["ml_scores"]["4151"].is_number());
    assert_eq!(
        positions(c.candidates()?, &c.plan_rows()?),
        BTreeMap::from([(WHIP, 1)])
    );
    let p = Params {
        bid_life_min: 15.0,
        ..p
    };
    let other = Cockpit::new(&conn, &cfg, NOW, &q, &p, None)?;
    assert!(other.model().is_none());
    assert!(other.screen_meta()?["ml_scores"].is_null());
    Ok(())
}

#[test]
fn quote_clock_expires_when_the_remaining_two_sales_lose_money() -> Result<()> {
    let (_dir, cfg, conn) = market()?;
    db::market_connection(&cfg, false)?.execute(
        "UPDATE bucket_5m SET avg_high=800 WHERE ts=? AND item_id=4151",
        [T - 600],
    )?;
    let p = session();
    let snap =
        trade_log::Snapshot::new(&conn, T + 299, &cfg, &p, reference_data::load_tax_exempt())?;
    let tickets = [
        json!({"item_id": WHIP, "bid":1001, "ask":1099, "quote_join":0}),
        json!({"item_id": WHIP, "bid":1, "ask":1099, "quote_join":1}),
        json!({"item_id": BOND, "bid":1, "ask":1099, "quote_join":0}),
    ];
    let deadlines = buy_quote_deadlines(&snap, &tickets)?;
    assert_eq!(deadlines[&(WHIP, 1001, 1099)], T + 301);
    assert_eq!(deadlines[&(WHIP, 1, 1099)], T + 601);
    assert_eq!(deadlines[&(BOND, 1, 1099)], T + 299);
    Ok(())
}

#[test]
fn stale_prices_never_display_buy_tickets_or_conversion_alerts() -> Result<()> {
    let (_dir, cfg, conn) = market()?;
    let q = PlanQuery::default();
    let p = session();
    let c = Cockpit::new(&conn, &cfg, NOW + 86400, &q, &p, None)?;
    let buy = c.buy_context()?;
    assert_eq!(buy["reason"]["code"], "stale");
    assert_eq!(buy["buy_required_gp"], 0);
    assert_eq!(buy["conversions"], json!({"rows":[],"hidden":[]}));
    for key in ["rows", "volume_flips", "ideas"] {
        assert!(buy.list(key).is_empty());
    }
    assert!(c.night()?.list("rows").is_empty());
    Ok(())
}

#[test]
fn update_window_and_majority_warnings_move_to_the_panel() {
    for flag in SHARED_FLAGS {
        let mut rows = vec![
            json!({"flags":[flag, "weekly update window (11:30)", "market moved"]}),
            json!({"flags":[]}),
        ];
        assert!(row_tags(&mut rows));
        assert_eq!(rows[0]["tags"], json!(["market moved"]));
        rows.push(json!({"flags":[]}));
        assert!(row_tags(&mut rows));
        assert_eq!(rows[0]["tags"], json!([flag, "market moved"]));
    }
}

#[test]
fn chart_skips_empty_hours_and_separates_close_labels() {
    let series = [
        (Some(1100.0), Some(1000.0)),
        (None, None),
        (Some(1090.0), None),
        (None, Some(1010.0)),
    ];
    assert_eq!(range_chart(&series[..2], 1049, 1051), json!({}));
    assert_eq!(
        range_chart(&series, 1049, 1051),
        json!({
            "top":"0.0,5.5 120.0,12.4 240.0,67.6", "bottom":"0.0,74.5 120.0,12.4 240.0,67.6",
            "band":"0.0,5.5 120.0,12.4 240.0,67.6 240.0,67.6 120.0,12.4 0.0,74.5",
            "buy_y":40.7,"sell_y":39.3,"buy_pct":65.1,"sell_pct":34.9,"low":1000,"high":1100,
        })
    );
}

#[test]
fn day_low_sizes_by_cash_and_enlarges_only_when_sells_support_it() -> Result<()> {
    let mut row = screener::DipRow {
        item_id: WHIP,
        name: "Whip".into(),
        buy_limit: 900,
        limit_used: 400,
        limit_reset_at: None,
        buy_limit_group: Some(12),
        dip: overnight_signals::Dip {
            bid: 960,
            ask: 1080,
            day_low: Some(958),
            day_high: Some(1091),
            at_ask_units: 2400,
            depth_wk: Some(0.45),
            ..Default::default()
        },
    };
    let day = dip_view(&row, 2_500_000, false, None)?;
    assert_eq!(day["high_unit"], 1090 - 21 - 960);
    assert_eq!(day["qty"], 500);
    assert_eq!(day["key"], json!(["group", 12]));
    assert_eq!(day["bound"], "buy limit");
    assert!(day.yes("far_under_week"));
    let overnight = dip_view(&row, 2_500_000, true, Some(2300))?;
    assert_eq!(overnight["qty"], 600);
    assert_eq!(overnight["high_gp"], 600 * (1090 - 960));
    assert_eq!(overnight["bound"], "sell volume");
    row.dip.at_ask_units = 800;
    assert_eq!(dip_view(&row, 2_500_000, true, Some(2300))?["qty"], 500);
    assert_eq!(dip_view(&row, 9600, false, None)?["bound"], "cash share");
    Ok(())
}

#[test]
fn observed_leg_displaces_curve_estimate_and_low_bid_carries_own_record() {
    let bids: Vec<_> = [0.1, 1.0, 9.0]
        .into_iter()
        .flat_map(|pace_h| {
            (0..fill_record::MIN_OFFERS).map(move |i| fill_record::Offer {
                side: "buy".into(),
                placed: 0,
                first: (i % 2 == 0).then_some(30),
                stop: 900,
                pace_h,
                dip: pace_h > 8.0,
            })
        })
        .collect();
    let record = fill_record::summary(&bids);
    let mut numbers = json!({"K":12,"touch_buy":300.0,"touch_sell":600.0,
        "hourly_buy_vol":1200.0, "buy_time_h":3.6,"sell_time_h":0.5,
        "expected_bought_qty":0.8});
    let view = fill_view(numbers.as_object().unwrap(), 4, &record).unwrap();
    assert_eq!(view["buy"]["group"], "fastest");
    assert!((view["buy"]["p"].as_f64().unwrap() - 0.5).abs() < 1e-14);
    assert_eq!(view["sell"], json!({"estimate_h":0.5}));
    assert!(view["dip"].is_null());
    numbers["touch_buy"] = json!(30.0);
    let low = fill_view(numbers.as_object().unwrap(), 4, &record).unwrap();
    assert_eq!(low["dip"]["expected_bought"], 0.8);
    assert_eq!(low["dip"]["filled"], 10);
    assert_eq!(low["dip"]["median_open_s"], 900.0);
    assert!(record["buy"]["dip"].get("expected_bought").is_none());
    numbers["K"] = json!(0);
    assert!(fill_view(numbers.as_object().unwrap(), 4, &record).is_none());
}

#[test]
fn only_known_open_offers_in_the_account_slots_size_the_next_pick() -> Result<()> {
    let ge = json!({"ge_loaded":true, "fresh":false,"slots":[
        {"seen":true,"state":"EMPTY","slot":0,"price":1,"qty":2},
        {"seen":true,"state":"BUYING","slot":1,"price":15,"qty":2},
        {"seen":false,"state":"SELLING","slot":2,"price":2,"qty":1},
        {"seen":true,"state":"SELLING","slot":3,"price":3,"qty":4},
    ]});
    assert_eq!(
        next_up_budget(10, &ge, 3)?,
        json!({"amount":30,"source":"offer"})
    );
    assert_eq!(
        next_up_budget(12, &ge, 8)?,
        json!({"amount":12,"source":"free"})
    );
    assert_eq!(
        next_up_budget(-1, &Value::Null, 8)?,
        json!({"amount":0,"source":"free"})
    );
    Ok(())
}

#[test]
fn an_hourly_test_arm_changes_quotes_without_mutating_the_control_or_its_rank() -> Result<()> {
    let (_dir, cfg, conn) = market()?;
    save_board(&conn, &cfg, 7, 30_000)?;
    let p = Params {
        bid_experiment: true,
        ..session()
    };
    let q = PlanQuery::default();
    let c = Cockpit::new(&conn, &cfg, NOW, &q, &p, None)?;
    let control = c.plan_rows()?.remove(0);
    let buy = c.buy_context()?;
    let view = &buy["rows"][0];
    let arm = placement::arm_for(WHIP, NOW);
    assert_eq!(view["bid_arm"], arm);
    assert_eq!(view["bid"], placement::arm_bids(1000.).unwrap()[arm]);
    assert_eq!(view["control_bid"], 1001);
    assert_eq!(
        view["order"],
        c.views(std::slice::from_ref(&control), false)?[0]["lead"]
    );
    assert_eq!(control, c.plan_rows()?.remove(0));
    for f in buy.list("volume_flips") {
        assert_eq!(f["bid"], view["bid"]);
        assert_eq!(f["bid_arm"], view["bid_arm"]);
    }
    Ok(())
}

#[test]
fn unconfirmed_bank_plans_the_night_from_carried_coins_and_says_so() -> Result<()> {
    let (_dir, cfg, conn) = market()?;
    save_board(&conn, &cfg, 0, 500_000)?;
    conn.execute(
        "UPDATE ge_bridge_snapshot SET data_json=json_set(data_json,'$.bank_loaded',json('false'),'$.bank_seen',0)",
        [],
    )?;
    let p = session();
    let q = PlanQuery::default();
    let c = Cockpit::new(&conn, &cfg, NOW, &q, &p, None)?;
    let night = c.night()?;
    assert!(night.yes("bank_unknown"));
    assert_eq!(night["ctx"]["liquid"], 500_000, "{night}");
    assert_eq!(night["ctx"]["bankroll"], 500_000);
    assert_eq!(night["schedule"]["buy_end_at"], NOW + 8 * 3600);
    assert!(night["until"].as_i64().unwrap() > night["schedule"]["sell_end_at"].as_i64().unwrap());
    assert!(!c.plan_rows()?.is_empty());
    Ok(())
}
