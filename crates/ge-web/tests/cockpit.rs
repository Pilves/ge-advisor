//! Exercise the real router, template environment, cache, database and body stream.
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
    response::Response,
};
use ge_ledger::{bid_test, ge_bridge, ge_events};
use ge_store::{config::Config, db, reference_data, settings};
use ge_web::{AppState, Result};
use rusqlite::Connection;
use serde_json::json;
use std::{
    sync::{
        Arc,
        atomic::{AtomicI64, Ordering},
    },
    time::Duration,
};
use tokio::time::timeout;
use tower::ServiceExt;
include!("support/market.rs");

fn setup() -> Result<(tempfile::TempDir, AppState, Connection)> {
    let (dir, mut cfg, conn) = market()?;
    cfg.ml_live_dir =
        Some(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/ml_slot"));
    save_board(&conn, &cfg, 7, 30_000)?;
    let state = AppState::private(cfg, Arc::new(|| NOW as f64), Default::default(), None)?;
    Ok((dir, state, conn))
}

async fn send(app: &Router, uri: &str, form: Option<&str>, origin: &str) -> Response {
    let mut req = Request::builder()
        .uri(uri)
        .header("host", "testserver")
        .header("origin", origin);
    if form.is_some() {
        req = req
            .method("POST")
            .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
            .header("hx-request", "true");
    }
    app.clone()
        .oneshot(
            req.body(Body::from(form.unwrap_or_default().to_owned()))
                .unwrap(),
        )
        .await
        .unwrap()
}
async fn get(app: &Router, uri: &str) -> Response {
    send(app, uri, None, "http://testserver").await
}
async fn ok(app: &Router, uri: &str) -> String {
    let res = get(app, uri).await;
    let (headers, body) = res.into_parts();
    let text = String::from_utf8(to_bytes(body, 8 * 1024 * 1024).await.unwrap().to_vec()).unwrap();
    assert_eq!(headers.status, StatusCode::OK, "{uri} {text}");
    text
}
fn count(conn: &Connection) -> i64 {
    conn.query_row("SELECT count(*) FROM recommendation_exposures", [], |row| {
        row.get(0)
    })
    .unwrap()
}

#[tokio::test]
async fn page_sections_and_checklist_forms_render_with_live_and_unknown_cash() -> Result<()> {
    let (_dir, state, conn) = setup()?;
    for _ in 0..2 {
        let app = state.router();
        for name in [
            "strip",
            "sell",
            "daylow",
            "bank",
            "buy",
            "overnight",
            "night",
            "morning",
        ] {
            let html = ok(&app, &format!("/flip/section/{name}")).await;
            assert!(html.contains(&format!("id=\"{name}\"")), "{name}");
        }
        for uri in [
            "/",
            "/flip?open=overnight",
            "/flip?mode=night&started=1794916813&sell_hour=0",
            "/flip?mode=morning",
            "/flip?budget=1m&slots=2",
        ] {
            let html = ok(&app, uri).await;
            assert!(html.contains("id=\"strip\""));
            assert!(!html.contains("data-updating="));
            if uri == "/" {
                assert!(html.contains("href=\"/flip?mode=night\""));
            }
            if uri == "/flip?budget=1m&slots=2" {
                assert!(html.contains("href=\"/flip?budget=1m&amp;slots=2&amp;mode=night\""));
            }
        }
        conn.execute("DELETE FROM ge_bridge_snapshot", [])?;
    }
    state.stop().await;
    Ok(())
}

#[tokio::test]
async fn dashboard_store_change_stays_json_for_a_browser_and_records_nothing() -> Result<()> {
    for market in [false, true] {
        let (_dir, state, conn) = setup()?;
        state.prime();
        let app = state.router();
        let path = if market {
            state.cfg.db_path.clone()
        } else {
            db::account_path(&state.cfg)
        };
        // Let the cache fill, then abandon the response before the body is delivered.
        assert_eq!(get(&app, "/flip").await.status(), StatusCode::OK);
        let moved = path.with_extension("moved");
        std::fs::rename(&path, &moved)?;
        for (replaced, detail) in [
            (false, "Account or market storage became unavailable"),
            (
                true,
                "Account or market storage was replaced; restart the app",
            ),
        ] {
            if replaced {
                std::fs::copy(&moved, &path)?;
            }
            let request = Request::builder()
                .uri("/flip")
                .header(header::ACCEPT, "text/html")
                .body(Body::empty())
                .unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
            let body = to_bytes(response.into_body(), 1024).await.unwrap();
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&body)?,
                json!({"detail":detail})
            );
        }
        state.stop().await;
        assert_eq!(count(&conn), 0);
    }
    Ok(())
}

#[tokio::test]
async fn no_writes_on_preload_what_if_aborted_body_or_expired_plan() -> Result<()> {
    let (_dir, state, conn) = setup()?;
    state.prime();
    let app = state.router();
    let preload = get(&app, "/flip/preload/overnight").await;
    assert_eq!(preload.status(), 204);
    assert_eq!(preload.headers()["cache-control"], "no-store");
    let quote = get(&app, "/flip/section/buy").await;
    assert_eq!(quote.status(), 200);
    drop(quote);
    ok(&app, "/flip?budget=50m&slots=2").await;
    ok(
        &app,
        &format!("/flip?mode=night&started={}", NOW - 12 * 3600),
    )
    .await;
    assert_eq!(count(&conn), 0);
    let html = ok(&app, "/flip").await;
    assert!(html.contains("Abyssal whip"));
    ok(&app, "/flip/section/buy?wait=1").await;
    state.stop().await;
    let rec:(i64,i64,i64,String)=conn.query_row(
        "SELECT rec_buy_price,rec_sell_price,rec_qty,json_extract(shown_json,'$.panel') FROM screener_recommendations WHERE item_id=? AND record_only IS NULL",
        [WHIP],|row|Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?)))?;
    assert_eq!(rec, (1001, 1099, 29, "plan".into()));
    assert_eq!(
        conn.query_row(
            "SELECT count(*) FROM settings WHERE key='ml_all.started'",
            [],
            |row| row.get::<_, i64>(0)
        )?,
        1
    );
    assert_eq!(count(&conn), 1);
    Ok(())
}

// Item/hour assignments at NOW are deterministic. These exercise the same cases as
// test_web_bid_test.py (archive/python-app tag) through the router, including
// writes after the response body.
async fn buy_and_drain(cfg: Config) -> Result<String> {
    let state = AppState::private(cfg, Arc::new(|| NOW as f64), Default::default(), None)?;
    let html = ok(&state.router(), "/flip/section/buy?wait=1").await;
    state.stop().await;
    Ok(html)
}

fn offer_row<'a>(html: &'a str, id: &str) -> &'a str {
    html.split_once(&format!(r#"<tbody id="{id}""#))
        .unwrap_or_else(|| panic!("missing row {id}"))
        .1
        .split_once("</tbody>")
        .unwrap()
        .0
}

fn recorded_bids(conn: &Connection) -> Result<serde_json::Value> {
    Ok(conn.query_row(
        "SELECT json_group_array(json_array(
            item_id,rec_buy_price,rec_qty,bid_arm,bid_ref,shown_json->>'panel',record_only
         ) ORDER BY rec_id) FROM screener_recommendations",
        [],
        |row| row.get(0),
    )?)
}

#[tokio::test]
async fn bid_arms_keep_control_size_and_record_displayed_prices_until_day_14() -> Result<()> {
    for (id, occupied, bid, qty, arm) in [
        (WHIP, 7, 1001, 29, Some("plus1")),
        (4152, 7, 997, 29, Some("deep")),
        (4153, 7, 1000, 29, Some("join")),
        (4153, 8, 1000, 40, Some("join")),
        (4153, 7, 1001, 29, None),
    ] {
        let (_dir, cfg, conn) = market()?;
        if id != WHIP {
            let writer = db::market_connection(&cfg, false)?;
            for table in ["items", "latest", "bucket_5m", "bucket_1h"] {
                writer.execute(
                    &format!("UPDATE {table} SET item_id=? WHERE item_id=?"),
                    [id, WHIP],
                )?;
            }
        }
        save_board(&conn, &cfg, occupied, 30_000)?;
        let started = if arm.is_none() {
            let start = NOW - 14 * 86400;
            bid_test::mark_started(&conn, start)?;
            start
        } else {
            NOW
        };
        let html = buy_and_drain(cfg).await?;
        let row = offer_row(&html, &format!("plan-{id}"));
        // 30,000 cash funds 29 at the standard bid even when a lower bid would fit 30.
        // On a full board the smallest open offer releases 40,040 instead.
        for (label, value) in [("Buy", bid), ("Sell", 1099), ("Qty", qty)] {
            assert!(
                row.contains(&format!(r#"data-copy="{value}" data-copy-label="{label}""#)),
                "{id} {label}"
            );
        }
        let chip = row
            .split_once(r#"data-bid-arm=""#)
            .map(|(_, rest)| rest.split('"').next().unwrap());
        assert_eq!(chip, arm.filter(|a| *a != "plus1"));
        assert_eq!(
            row.contains("Bid placement test: this hour the bid is"),
            chip.is_some()
        );
        assert_eq!(
            html.contains(r##"href="/calibration#bid-test""##),
            arm.is_some()
        );
        assert_eq!(html.contains("<b>Slots full</b>"), occupied == 8);
        assert!(html.contains("already in Buy now"));
        assert!(!html.contains(&format!(r#"id="vol-{id}""#)));
        if arm == Some("deep") {
            assert!(row.contains(r#"1,099 − 21 tax − 997 = <b class="pos">+81</b>"#));
            assert!(row.contains(r#"title="28,913 gp""#));
        }
        let panel = if occupied == 8 { "next_up" } else { "plan" };
        assert_eq!(
            recorded_bids(&conn)?,
            json!([[id, bid, qty, arm, arm.map(|_| 1000.0), panel, null]])
        );
        assert_eq!(bid_test::started(&conn)?, Some(started));
    }
    Ok(())
}

#[tokio::test]
async fn deep_bids_preserve_rank_and_separate_volume_flips_from_ideas() -> Result<()> {
    for occupied in [6, 7] {
        let (_dir, cfg, conn) = market()?;
        // At +1 the new item earns 75 per unit, behind the whip's 77. A deep bid
        // raises it to 79, so sorting by the price actually shown would invert them.
        db::market_connection(&cfg, false)?.execute_batch(
            "INSERT INTO items(item_id,name,members,buy_limit,updated_at)
             VALUES (4152,'Test item',1,70,1794906000);
             INSERT INTO bucket_5m SELECT ts,4152,1098.,400,1000.,400 FROM fetch_log WHERE endpoint='5m';
             INSERT INTO bucket_1h SELECT ts,4152,1098.,4800,1000.,4800 FROM fetch_log WHERE endpoint='1h';
             INSERT INTO latest VALUES (4152,1098,1794916770,1000,1794916780,1794916800);"
        )?;
        save_board(&conn, &cfg, occupied, 100_000)?;
        let html = buy_and_drain(cfg).await?;
        let volume = offer_row(&html, "vol-4152");
        assert!(volume.contains(r#"data-copy="997" data-copy-label="Buy""#));
        assert!(volume.contains(r#"data-copy="70" data-copy-label="Max buy""#));
        assert!(volume.contains(r#"data-bid-arm="deep""#));
        let expected = if occupied == 6 {
            assert!(
                html.find("id=\"plan-4151\"").unwrap() < html.find("id=\"plan-4152\"").unwrap()
            );
            for id in ["plan-4151", "plan-4152"] {
                assert!(offer_row(&html, id).contains(r#"data-copy="49" data-copy-label="Qty""#));
            }
            json!([
                [4151, 1001, 49, "plus1", 1000.0, "plan", null],
                [4152, 997, 49, "deep", 1000.0, "plan", null],
                [4151, 1001, 70, "plus1", 1000.0, "volume_flip", 1],
                [4152, 997, 70, "deep", 1000.0, "volume_flip", 1]
            ])
        } else {
            assert!(!html.contains("id=\"plan-4152\""));
            let idea = offer_row(&html, "idea-4152");
            assert!(idea.contains(r#"data-copy="1001" data-copy-label="Buy""#));
            assert!(!idea.contains("data-bid-arm"));
            json!([
                [4151, 1001, 70, "plus1", 1000.0, "plan", null],
                [4152, 997, 70, "deep", 1000.0, "volume_flip", null],
                [4152, 1001, 70, null, null, "idea", 1]
            ])
        };
        assert_eq!(recorded_bids(&conn)?, expected);
    }
    Ok(())
}

#[tokio::test]
async fn buy_now_copies_order_size_and_only_funded_items_show_a_forecast() -> Result<()> {
    for (cash, qty, bound, estimate) in [
        (0, 0, "cash", None),
        (30_000, 29, "cash", Some("15.81")),
        (20_000_000, 70, "buy limit", Some("38.15")),
    ] {
        let (_dir, cfg, conn) = market()?;
        save_board(&conn, &cfg, 7, cash)?;
        let state = AppState::private(cfg, Arc::new(|| NOW as f64), Default::default(), None)?;
        let app = state.router();
        let item = ok(&app, "/items/4151").await;
        let buy = ok(&app, "/flip/section/buy?wait=1").await;
        state.stop().await;
        assert!(item.contains("Remaining buy allowance</dt><dd>70 units"));
        assert!(item.contains(&format!("{qty} units · limited by {bound}")));
        if let Some(sold) = estimate {
            assert!(item.contains(&format!(
                "Estimated units bought and sold</dt><dd>{sold} of {qty}"
            )));
            let row = offer_row(&buy, "plan-4151");
            assert!(row.contains(&format!(r#"data-copy="{qty}" data-copy-label="Qty""#)));
            assert!(row.contains(&format!("<dt>Sized by</dt><dd>{bound}")));
        } else {
            assert!(item.contains("Maximum quantity from cash and allowance"));
            assert!(item.contains("not a recommended offer"));
            assert!(!item.contains("Estimated units bought and sold"));
            assert!(!buy.contains("id=\"plan-4151\""));
            assert_eq!(count(&conn), 0);
        }
    }
    Ok(())
}

#[tokio::test]
async fn night_refreshes_rescore_each_sell_window_with_one_buy_deadline() -> Result<()> {
    // Match test_end_of_session.py with the real screen. Over 15 days, prices dip
    // at 00:00 UTC and thin morning demand makes the 09:00 sale less profitable.
    const START: i64 = 1_795_035_900; // Wed 2026-11-18 23:05 in Tallinn
    const END: i64 = START + 8 * 3600;
    let dir = tempfile::tempdir()?;
    let cfg = Config {
        db_path: dir.path().join("market.db"),
        ..Default::default()
    };
    db::initialize_storage(&cfg)?;
    db::market_connection(&cfg, false)?.execute_batch(
        "INSERT INTO items(item_id,name,members,buy_limit,updated_at)
         VALUES (4151,'Abyssal whip',1,100000,1795035600);
         WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<24)
         INSERT INTO fetch_log SELECT '5m',1795035900-i*300,1795035920-i*300,200,1500,0 FROM n;
         INSERT INTO bucket_5m SELECT ts,4151,1100.,400,1000.,400 FROM fetch_log WHERE endpoint='5m';
         INSERT INTO latest VALUES (4151,1100,1795035870,1000,1795035880,1795035890);
         WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<360)
         INSERT INTO fetch_log SELECT '1h',1795035600-i*3600,1795035640-i*3600,200,3000,0 FROM n;
         INSERT INTO bucket_1h SELECT ts,4151,1100.,
            CASE WHEN ts/3600%24 BETWEEN 7 AND 11 THEN 10 ELSE 5000 END,
            CASE WHEN ts/3600%24=0 THEN 940. ELSE 1000. END,5000 FROM fetch_log WHERE endpoint='1h';"
    )?;
    let conn = db::account_connection(&cfg)?;
    let slots: Vec<_> = (0..8)
        .map(|i| {
            json!({"slot":i,"seen":true,"state":"EMPTY",
                "item_id":0,"price":0,"qty":0,"filled":0,"spent":0})
        })
        .collect();
    let board = json!({"saved_at":START-30,"logged_in":true,"bank_seen":START-30,"bank_loaded":true,
        "inventory_loaded":true,"ge_loaded":true,"bank_cash":0,"inventory_cash":20_000_000,"slots":slots});
    ge_bridge::save(&conn, &board, START - 30, Some(&cfg))?;
    let now = Arc::new(AtomicI64::new(START * 1000));
    let clock = now.clone();
    let state = AppState::private(
        cfg,
        Arc::new(move || clock.load(Ordering::SeqCst) as f64 / 1000.),
        Default::default(),
        None,
    )?;
    let app = state.router();
    let base = format!("/flip/section/night?mode=night&started={START}&wait=1");
    // Milliseconds after opening, chosen hour, expected score, sell window start.
    let cases = [
        (100, None, 128_000., 1_795_104_000),
        (200, Some(9), 30_980., 1_795_071_600),
        (300, Some(22), 128_000., 1_795_118_400),
        (400, Some(9), 30_980., 1_795_071_600),
        (1000, None, 128_000., 1_795_104_000),
    ];
    for (i, (delay, hour, score, sell_start)) in cases.into_iter().enumerate() {
        let sent = START * 1000 + delay;
        now.store(sent, Ordering::SeqCst);
        let url = hour.map_or_else(|| base.clone(), |h| format!("{base}&sell_hour={h}"));
        let page = ok(&app, &url).await;
        assert!(page.contains(r#"id="eos-place-4151""#));
        assert!(page.contains(&format!(r#"data-buy-until="{END}""#)));
        assert!(page.contains(&format!(
            r#"<option value="{}" selected>"#,
            hour.unwrap_or(18)
        )));
        // The response dispatches the write asynchronously. Wait for this commit
        // before switching windows, just as in the Python client's sequential GETs.
        timeout(Duration::from_secs(5), async {
            while count(&conn) <= i as i64 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("missing overnight sample");
        let sample: serde_json::Value = conn.query_row(
            "SELECT forecast_json FROM recommendation_exposures WHERE forecast_json->>'$.recorded_at_ms'=?",
            [sent], |row| row.get(0)
        )?;
        assert_eq!(sample["panel"], "night");
        assert_eq!(sample["plan_sell_hour"], json!(hour));
        assert_eq!(sample["score"], score);
        assert_eq!(sample["buy_end_at"], END);
        assert_eq!(sample["sell_start_at"], sell_start);
    }
    now.store(END * 1000, Ordering::SeqCst);
    let expired = ok(&app, &format!("{base}&sell_hour=9")).await;
    assert!(expired.contains("buy window has ended"));
    assert!(!expired.contains(r#"id="night-orders""#));
    assert!(!expired.contains(r#"<select name="sell_hour""#));
    state.stop().await;
    assert_eq!(count(&conn), cases.len() as i64);
    Ok(())
}

#[tokio::test]
async fn private_shutdown_waits_for_an_exposure_after_the_response_finishes() -> Result<()> {
    let (_dir, state, conn) = setup()?;
    let response = get(&state.router(), "/flip/section/buy").await;
    assert_eq!(response.status(), 200);
    conn.execute_batch("BEGIN IMMEDIATE")?;
    timeout(
        Duration::from_secs(2),
        to_bytes(response.into_body(), 8 * 1024 * 1024),
    )
    .await
    .unwrap()
    .unwrap();
    let mut shutdown = Box::pin(state.stop());
    assert!(
        timeout(Duration::from_millis(80), &mut shutdown)
            .await
            .is_err()
    );
    assert_eq!(count(&conn), 0);
    conn.execute_batch("COMMIT")?;
    timeout(Duration::from_secs(5), shutdown).await.unwrap();
    assert_eq!(count(&conn), 1);
    Ok(())
}

#[tokio::test(flavor = "current_thread")]
async fn an_offer_arriving_before_the_exposure_commit_must_postdate_delivery() -> Result<()> {
    let sent = (NOW + 1) * 1000;
    for (placed, status) in [(sent - 1, "unknown"), (sent + 1, "app")] {
        let (_dir, cfg, conn) = market()?;
        save_board(&conn, &cfg, 7, 30_000)?;
        let now = Arc::new(AtomicI64::new(NOW));
        let clock = now.clone();
        let state = AppState::private(
            cfg,
            Arc::new(move || clock.load(Ordering::SeqCst) as f64),
            Default::default(),
            None,
        )?;
        let response = get(&state.router(), "/flip/section/buy").await;
        assert_eq!(response.status(), 200);
        now.store(NOW + 1, Ordering::SeqCst);
        to_bytes(response.into_body(), 8 * 1024 * 1024)
            .await
            .unwrap();

        // On this single-thread runtime the dispatched writer cannot run
        // until we yield. Commit the GE event in that interval.
        assert_eq!(count(&conn), 0);
        now.store(NOW + 2, Ordering::SeqCst);
        ge_events::save(
            &conn,
            &json!({
                "from":0,"to":100,"anchor":"ae".repeat(32),"read_at":(NOW+2)*1000,
                "eof":true,"skipped":0,"events":[{
                    "t":placed,"type":"placed","slot":7,"itemId":WHIP,"side":"buy",
                    "state":"BUYING","price":1001,"total":29,"done":0,"spent":0
                }]
            }),
            NOW + 2,
            None,
        )?;
        let link = || {
            conn.query_row(
                "SELECT status,forecast_json->>'$.recorded_at_ms' FROM event_offer_links",
                [],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<i64>>(1)?)),
            )
        };
        assert_eq!(link()?, ("unknown".into(), None));
        state.stop().await;
        assert_eq!(count(&conn), 1);
        assert_eq!(link()?, (status.into(), (placed > sent).then_some(sent)));
    }
    Ok(())
}

#[tokio::test]
async fn invalid_plans_fail_before_cache_and_redirects_preserve_only_supported_fields() -> Result<()>
{
    let (_dir, state, conn) = setup()?;
    let app = state.router();
    for (uri, status) in [
        ("/flip?budget=bogus", 400),
        ("/flip?slots=9", 400),
        ("/flip?mode=night&started=2300000000", 422),
        ("/flip?started=-1", 422),
        ("/flip?started=x", 422),
        ("/flip?sell_hour=24", 422),
        ("/flip/section/page", 404),
        ("/flip/section/bogus", 404),
        ("/flip/section/night?started=1999999999", 422),
    ] {
        assert_eq!(get(&app, uri).await.status(), status, "{uri}");
    }
    for (uri, redirect) in [
        (
            "/flip?mode=night&budget=1m&sell_hour=0",
            "/flip?budget=1m&mode=night&sell_hour=0&started=1794916813",
        ),
        (
            "/overnight?slots=2&budget=14m&mode=bad",
            "/flip?budget=14m&slots=2&open=overnight#overnight",
        ),
    ] {
        let res = get(&app, uri).await;
        assert_eq!(res.status(), 303);
        assert_eq!(res.headers()["location"], redirect);
    }
    assert_eq!(count(&conn), 0);
    Ok(())
}

#[tokio::test]
async fn alert_and_conversion_preferences_are_account_local_and_same_site() -> Result<()> {
    let (_dir, state, conn) = setup()?;
    let app = state.router();
    let local = "http://testserver";
    let key = &reference_data::load_conversions()[0].key;
    let form = serde_urlencoded::to_string([("key", key)]).unwrap();
    let hide = "/flip/conversions/hide";
    for (uri, data) in [(hide, form.as_str()), ("/flip/alerts", "on=true")] {
        assert_eq!(
            send(&app, uri, Some(data), "https://foreign.example")
                .await
                .status(),
            403
        );
    }
    assert!(!settings::slot_alerts(&conn)?);
    assert!(settings::hidden_conversions(&conn)?.is_empty());
    assert_eq!(
        send(&app, "/flip/alerts", Some("on=on"), local)
            .await
            .status(),
        204
    );
    assert!(settings::slot_alerts(&conn)?);
    assert_eq!(
        send(&app, "/flip/alerts", Some("on=invalid"), local)
            .await
            .status(),
        422
    );
    assert_eq!(
        send(&app, hide, Some("key=invalid"), local).await.status(),
        404
    );
    let res = send(&app, hide, Some(&form), local).await;
    assert_eq!(res.status(), 204);
    assert_eq!(res.headers()["hx-trigger"], "conversion-changed");
    assert!(settings::hidden_conversions(&conn)?.contains(key));
    assert_eq!(
        send(&app, "/flip/conversions/show", Some(&form), local)
            .await
            .status(),
        204
    );
    assert!(settings::hidden_conversions(&conn)?.is_empty());
    Ok(())
}
