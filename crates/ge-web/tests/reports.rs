//! Synchronous ledger and screen reads through the production Axum routes.
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{HeaderMap, Request, StatusCode, header},
};
use ge_ledger::{ge_events, membership};
use ge_store::{config::Config, db, ignore_list};
use ge_web::AppState;
use serde_json::Value;
use std::sync::Arc;
use tempfile::TempDir;
use tower::ServiceExt;

const NOW: i64 = 1_794_906_042;
const ORIGIN: &str = "http://testserver";

fn setup() -> (TempDir, Config, Router) {
    let dir = tempfile::tempdir().unwrap();
    let cfg = Config {
        db_path: dir.path().join("market.db"),
        ..Default::default()
    };
    db::initialize_storage(&cfg).unwrap();
    db::market_connection(&cfg, false)
        .unwrap()
        .execute_batch(
            "INSERT INTO items(item_id,name,members,buy_limit,updated_at)
         VALUES(139,'Prayer potion(3)',1,10000,1794906000),
               (141,'Prayer potion(2)',1,10000,1794906000),
               (143,'Prayer potion(1)',1,10000,1794906000),
               (2434,'Prayer potion(4)',1,10000,1794906000),
               (4151,'Whip <test>',1,70,1794906000),
               (12625,'Stamina potion(4)',1,10000,1794906000);",
        )
        .unwrap();
    let state = AppState::private(
        cfg.clone(),
        Arc::new(|| NOW as f64),
        Default::default(),
        None,
    )
    .unwrap();
    (dir, cfg, state.router())
}

async fn send(
    app: &Router,
    url: &str,
    form: Option<&str>,
    origin: &str,
    html: bool,
) -> (StatusCode, HeaderMap, String) {
    let mut request = Request::builder()
        .uri(url)
        .header("host", "testserver")
        .header("origin", origin);
    if html {
        request = request.header(header::ACCEPT, "text/html");
    }
    if form.is_some() {
        request = request
            .method("POST")
            .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded");
    }
    let response = app
        .clone()
        .oneshot(
            request
                .body(Body::from(form.unwrap_or_default().to_owned()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (parts, body) = response.into_parts();
    let body = String::from_utf8(to_bytes(body, 8 * 1024 * 1024).await.unwrap().to_vec()).unwrap();
    (parts.status, parts.headers, body)
}

async fn get(app: &Router, url: &str) -> String {
    let (status, _, page) = send(app, url, None, ORIGIN, true).await;
    assert_eq!(
        status,
        200,
        "{url} {}",
        page.chars().take(500).collect::<String>()
    );
    page
}

#[tokio::test]
async fn quality_and_calibration_render_their_live_feed_and_tier_tables() {
    let (_dir, cfg, app) = setup();
    db::market_connection(&cfg, false)
        .unwrap()
        .execute_batch(
            "INSERT INTO latest VALUES (139,1030,1794906000,1000,1794905999,1794906012);
         INSERT INTO fetch_log VALUES ('5m',1794905700,1794906012,200,1000,0),
         ('1h',1794902400,1794906015,200,2000,0);",
        )
        .unwrap();
    let health = get(&app, "/quality").await;
    for text in [
        "<h1>Data health</h1>",
        "<td>/1h</td>",
        "<td>/5m</td>",
        "Suspect (&lt; 50% of trailing median items)",
        "Duplicates can&#39;t happen",
    ] {
        assert!(health.contains(text), "{text}");
    }
    let calibration = get(&app, "/calibration").await;
    assert!(calibration.contains("<h1>Calibration</h1>"));
    assert!(calibration.contains("Bid placement test"));
    assert!(calibration.contains("Under 1,000 gp"));
    assert!(!calibration.contains("id=\"ml-slot\""));
}

#[tokio::test]
async fn item_details_handle_unknown_items_stale_feeds_ignored_items_and_both_modes() {
    let (_dir, cfg, app) = setup();
    for (url, expected) in [
        ("/items/999999", 404),
        ("/items/-1", 404),
        ("/items/a", 404),
        ("/items/139?mode=bad", 400),
    ] {
        assert_eq!(
            send(&app, url, None, ORIGIN, false).await.0,
            expected,
            "{url}"
        );
    }
    let stale = get(&app, "/items/4151").await;
    assert!(stale.contains("<h1>Whip &lt;test&gt;</h1>"));
    assert!(stale.contains("Recent market data is unavailable or stale"));
    let writer = db::market_connection(&cfg, false).unwrap();
    writer.execute_batch(
        "INSERT INTO fetch_log VALUES ('5m',1794905700,1794906015,200,2,0);
         INSERT INTO bucket_5m VALUES (1794905700,139,1100.0,100,1000.0,100),
          (1794905700,2434,1400.0,100,1350.0,100);
         WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<168)
         INSERT INTO fetch_log SELECT '1h',1794906000-i*3600,1794909600-i*3600,200,2,0 FROM n;
         INSERT INTO bucket_1h SELECT ts,139,3001.0,100,2999.0,100 FROM fetch_log WHERE endpoint='1h';
         INSERT INTO bucket_1h SELECT ts,2434,4001.0+ts%7,100,3999.0+ts%7,100 FROM fetch_log WHERE endpoint='1h';"
    ).unwrap();
    assert!(get(&app, "/items/4151").await.contains("No recent trades"));
    let account = db::account_connection(&cfg).unwrap();
    account
        .execute("INSERT INTO watchlist VALUES(139,NULL,?)", [NOW])
        .unwrap();
    ignore_list::add(&account, 139, NOW).unwrap();
    for mode in ["session", "overnight"] {
        let url = format!("/items/139?mode={mode}&back=%2Fmarket%3Fview%3Dwatchlist");
        let page = get(&app, &url).await;
        assert!(page.contains("share a buy allowance"));
        if mode == "overnight" {
            assert!(page.contains("/overnight#buy-limit-allowances"));
            assert!(!page.contains("Recent observed purchases across the listed doses"));
            assert!(!page.contains("Combined limit:"));
            assert!(!page.contains("this family is paused"));
        }
        for text in [
            "<h1>Prayer potion(3)</h1>",
            "Remove from watchlist",
            "Against its sibling",
            "price per dose",
            "Prayer potion(4)",
            "<polyline class=\"ratio\"",
            "id=\"item-data\"",
            "Filtered out:",
        ] {
            assert!(page.contains(text), "{mode} {text}");
        }
    }
}

#[tokio::test]
async fn membership_rejects_cross_site_and_stale_edits_and_rolls_back_invalid_redemptions() {
    let (_dir, cfg, app) = setup();
    let url = "/pnl/membership";
    let save = "action=save&version=0&expires=2026-11-24&held=1&bonds=1";
    assert!(get(&app, "/pnl").await.contains("Set up a renewal plan"));
    assert_eq!(
        send(&app, url, Some(save), "https://other.invalid", false)
            .await
            .0,
        403
    );
    let account = db::account_connection(&cfg).unwrap();
    assert!(membership::load(&account).unwrap().is_none());
    let (status, h, _) = send(&app, url, Some(save), ORIGIN, false).await;
    assert_eq!(status, 303);
    assert_eq!(h[header::LOCATION], "/pnl#membership");
    let page = get(&app, "/pnl?page=9").await;
    assert!(page.contains("24 November 2026"));
    assert!(page.contains("Your renewal bonds are ready"));
    assert_eq!(send(&app, "/pnl?page=0", None, ORIGIN, false).await.0, 422);
    let (status, _, body) = send(&app, url, Some(save), ORIGIN, true).await;
    assert_eq!(status, 409);
    assert!(body.contains("The plan has already changed"));
    for invalid in [
        "action=redeem&version=1",
        "action=redeem&version=1&paid_gp=bad",
        "action=redeem&version=1&paid_gp=10m&expires=invalid",
        "action=save&version=1&held=-1&bonds=1&expires=2026-11-25",
        "action=save&version=1&held=3&bonds=2&expires=2026-11-25",
        "action=save&version=1&held=3&bonds=1&expires=invalid",
    ] {
        assert_eq!(send(&app, url, Some(invalid), ORIGIN, false).await.0, 422);
        assert_eq!(membership::load(&account).unwrap().unwrap()["version"], 1);
    }
    let redeem = "action=redeem&version=1&paid_gp=10m";
    assert_eq!(send(&app, url, Some(redeem), ORIGIN, false).await.0, 303);
    assert_eq!(send(&app, url, Some(redeem), ORIGIN, false).await.0, 409);
    let plan = membership::load(&account).unwrap().unwrap();
    assert_eq!(plan["renewals"][0]["cost"], 10_000_000);
    assert_eq!(plan["version"], 2);
    assert!(get(&app, "/pnl").await.contains("8 December 2026"));
}

#[tokio::test]
async fn pnl_and_calibration_render_real_event_folds() {
    let (_dir, cfg, app) = setup();
    let account = db::account_connection(&cfg).unwrap();
    let replay: Value =
        serde_json::from_str(include_str!("../../ge-ledger/tests/replay.json")).unwrap();
    for step in replay["steps"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["kind"] == "events")
    {
        ge_events::save(
            &account,
            &step["payload"],
            step["now"].as_i64().unwrap(),
            step["reader"].as_str(),
        )
        .unwrap();
    }
    let report = get(&app, "/pnl").await;
    assert!(report.contains("id=\"curve-data\""));
    assert!(report.contains("Whip &lt;test&gt;"));
    assert!(report.contains("Realised"));
    account
        .execute(
            "INSERT INTO settings (key,value_json) VALUES ('ml_slot.started',?)",
            [(NOW - 86400).to_string()],
        )
        .unwrap();
    let historical = get(&app, "/calibration").await;
    assert!(historical.contains("id=\"ml-slot\""));
}

#[tokio::test]
async fn bad_addresses_offer_a_page_or_structured_errors_and_preserve_allowed_methods() {
    let (_dir, _cfg, app) = setup();
    for (url, field, problem) in [
        ("/pnl?page=0", "page", "greater_than_equal"),
        ("/market?page=bad", "page", "int_parsing"),
        ("/market?access=bad", "access", "literal_error"),
        ("/flip?started=-1", "started", "greater_than_equal"),
        (
            "/flip/section/night?sell_hour=24",
            "sell_hour",
            "less_than_equal",
        ),
    ] {
        let (status, _, body) = send(&app, url, None, ORIGIN, true).await;
        assert_eq!(status, 422, "{url}");
        assert!(body.contains("The address has a value this page cannot read."));
        assert!(body.contains(r#"href="/flip""#));
        let (status, _, body) = send(&app, url, None, ORIGIN, false).await;
        assert_eq!(status, 422, "{url}");
        let errors = serde_json::from_str::<Value>(&body).unwrap();
        assert_eq!(errors["detail"][0]["loc"][0], "query");
        assert_eq!(errors["detail"][0]["loc"][1], field);
        assert_eq!(errors["detail"][0]["type"], problem);
    }
    let (_, _, body) = send(&app, "/market?view=x&page=bad", None, ORIGIN, false).await;
    let errors = serde_json::from_str::<Value>(&body).unwrap();
    assert_eq!(
        errors["detail"][0]["ctx"]["expected"],
        "'all' or 'watchlist'"
    );
    assert_eq!(errors["detail"][1]["loc"][1], "page");
    for page in [true, false] {
        let (status, headers, body) = send(&app, "/holdings/1/restore", None, ORIGIN, page).await;
        assert_eq!(status, 405);
        assert_eq!(headers["allow"], "POST");
        assert!(body.contains("Method Not Allowed"));
        assert_eq!(body.contains("Cannot show this page"), page);
    }
}

#[tokio::test]
async fn canonical_links_keep_query_strings_and_last_values_without_redirecting_unknown_paths() {
    let (_dir, _cfg, app) = setup();
    for (url, destination) in [
        (
            "/market/?q=two+words&sort=name",
            "http://testserver/market?q=two+words&sort=name",
        ),
        ("/items/139/", "http://testserver/items/139"),
    ] {
        let (status, headers, _) = send(&app, url, None, ORIGIN, true).await;
        assert_eq!(status, 307);
        assert_eq!(headers["location"], destination);
    }
    assert_eq!(send(&app, "/nope/", None, ORIGIN, true).await.0, 404);
    assert_eq!(
        send(&app, "/market?page=bad&page=1.00", None, ORIGIN, true)
            .await
            .0,
        200
    );
    let (status, headers, _) = send(&app, "/overnight?slots=2&slots=4", None, ORIGIN, true).await;
    assert_eq!(status, 303);
    assert_eq!(
        headers["location"],
        "/flip?slots=4&open=overnight#overnight"
    );
}
