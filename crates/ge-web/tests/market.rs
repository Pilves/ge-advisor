use axum::{
    Router,
    body::{Body, to_bytes},
    http::{HeaderMap, Method, Request, StatusCode, header},
};
use ge_store::{config::Config, db};
use ge_web::AppState;
use std::sync::Arc;
use tempfile::TempDir;
use tower::ServiceExt;

fn setup() -> (TempDir, Config, Router) {
    let d = tempfile::tempdir().unwrap();
    let cfg = Config {
        db_path: d.path().join("market.db"),
        ..Config::default()
    };
    db::initialize_storage(&cfg).unwrap();
    db::market_connection(&cfg,false).unwrap().execute_batch("
      INSERT INTO items(item_id,name,members,buy_limit,updated_at,icon)
        VALUES(1,'Air rune',0,18000,1794906450,'Air rune.png'),(2,'Cannonball',1,11000,1794906450,NULL),(3,'100% <unsafe>',0,NULL,1794906450,NULL);
      INSERT INTO latest VALUES(1,1000,1794906390,900,1794906390,1794906450),(2,2000,1794906390,1700,1794906390,1794906450);
    ").unwrap();
    let app = AppState::private(
        cfg.clone(),
        Arc::new(|| 1794906450.0),
        Default::default(),
        None,
    )
    .unwrap();
    (d, cfg, app.router())
}

async fn send(
    app: &Router,
    uri: &str,
    form: Option<&str>,
    origin: &str,
    hx: bool,
) -> (StatusCode, HeaderMap, String) {
    let mut req = Request::builder()
        .uri(uri)
        .header("host", "testserver")
        .header("origin", origin);
    if form.is_some() {
        req = req
            .method(Method::POST)
            .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded");
    }
    if hx {
        req = req.header("hx-request", "true");
    }
    let res = app
        .clone()
        .oneshot(
            req.body(Body::from(form.unwrap_or_default().to_owned()))
                .unwrap(),
        )
        .await
        .unwrap();
    let (parts, body) = res.into_parts();
    let text = String::from_utf8(to_bytes(body, 8 * 1024 * 1024).await.unwrap().to_vec()).unwrap();
    (parts.status, parts.headers, text)
}
async fn get(app: &Router, uri: &str) -> String {
    let (status, _, text) = send(app, uri, None, "http://testserver", false).await;
    assert_eq!(status, 200, "{uri} {text}");
    text
}
#[tokio::test]
async fn market_links_bounds_and_prices() {
    let (_d, _cfg, app) = setup();
    let html = get(&app, "/market").await;
    assert!(html.contains("100% &lt;unsafe&gt;"));
    assert!(html.contains("Air_rune.png"));
    assert!(html.contains("q=&amp;view=watchlist"));
    let html = get(&app, "/market?q=%25").await;
    assert!(html.contains("100% &lt;unsafe&gt;") && !html.contains("Air rune"));
    let html = get(&app, "/market?access=members").await;
    assert!(html.contains("Cannonball") && !html.contains("Air rune"));
    get(&app, "/market/selloffs").await;
    for uri in [
        "/market?page=x",
        "/market?view=x",
        "/flip/prices?ids=0",
        "/flip/prices?ids=22,",
        "/flip/prices?ids=2147483648",
    ] {
        assert_eq!(
            send(&app, uri, None, "http://testserver", false).await.0,
            422,
            "{uri}"
        );
    }
    let prices = get(&app, "/flip/prices?ids=1,3").await;
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&prices).unwrap(),
        serde_json::json!({"1":{"low":900,"low_time":1794906390,"high":1000,"high_time":1794906390}})
    );
}
#[tokio::test]
async fn invalid_edits_do_not_change_settings() {
    let (_d, cfg, app) = setup();
    let origin = "http://testserver";
    let good = "target_margin=60&return_to=%2Fmarket%3Fview%3Dwatchlist";
    let (status, h, _) = send(&app, "/watchlist/1", Some(good), origin, false).await;
    assert_eq!(status, 303);
    assert_eq!(h["location"], "/market?view=watchlist");
    let (status, _, body) =
        send(&app, "/watchlist/1", Some("target_margin=0"), origin, false).await;
    assert_eq!(status, 422);
    assert!(body.contains("positive whole number"));
    assert_eq!(
        send(
            &app,
            "/watchlist/1",
            Some("action=remove"),
            "https://other.invalid",
            false
        )
        .await
        .0,
        403
    );
    assert_eq!(
        send(&app, "/watchlist/9999", Some(good), origin, false)
            .await
            .0,
        404
    );
    let account = db::account_connection(&cfg).unwrap();
    assert_eq!(
        account
            .query_row("SELECT target_margin FROM watchlist", [], |r| r
                .get::<_, i64>(0))
            .unwrap(),
        60
    );
    assert_eq!(
        send(
            &app,
            "/ignored/2/add",
            Some(""),
            "https://other.invalid",
            true
        )
        .await
        .0,
        403
    );
    let (status, h, body) = send(
        &app,
        "/ignored/2/add",
        Some("height=90&top=88"),
        origin,
        true,
    )
    .await;
    assert_eq!(status, 200, "{body}");
    assert!(h.contains_key("hx-trigger-after-settle"));
    assert!(body.contains("Undo"));
    assert!(get(&app, "/ignored").await.contains("Cannonball"));
    let (_, h, _) = send(
        &app,
        "/ignored/2/remove",
        Some("return_to=%2F%2Felsewhere"),
        origin,
        false,
    )
    .await;
    assert_eq!(h["location"], "/flip");
    assert!(!get(&app, "/ignored").await.contains("Cannonball"));
}

#[tokio::test]
async fn empty_button_posts_still_apply_origin_and_item_checks() {
    let (_d, cfg, app) = setup();
    for (path, site, expected) in [
        ("/watchlist/2", "https://other.invalid", 403),
        ("/ignored/2/add", "https://other.invalid", 403),
        ("/watchlist/9999", "http://testserver", 404),
        ("/ignored/9999/add", "http://testserver", 404),
        ("/flip/alerts", "http://testserver", 422),
        ("/flip/conversions/hide", "http://testserver", 422),
        ("/ignored/2/add", "http://testserver", 200),
        ("/ignored/2/remove", "http://testserver", 200),
    ] {
        let request = Request::post(path)
            .header("host", "testserver")
            .header("origin", site)
            .header("hx-request", "true")
            .body(Body::empty())
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), expected, "{path} from {site}");
    }
    let count: i64 = db::account_connection(&cfg)
        .unwrap()
        .query_row("SELECT count(*) FROM watchlist", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 0);
}

#[tokio::test]
async fn watchlist_accepts_multipart_and_last_field_without_clearing_on_bad_input() {
    let (_d, cfg, app) = setup();
    let form = concat!(
        "--browser\r\nContent-Disposition: form-data; name=\"target_margin\"\r\n\r\n10\r\n",
        "--browser\r\nContent-Disposition: form-data; name=\"target_margin\"\r\n\r\n20\r\n",
        "--browser--\r\n"
    );
    for (kind, body, expected) in [
        ("multipart/form-data; boundary=browser", form, 303),
        ("multipart/form-data", "malformed", 422),
        ("application/json", "{}", 415),
    ] {
        let request = Request::post("/watchlist/2")
            .header("host", "testserver")
            .header("origin", "http://testserver")
            .header("content-type", kind)
            .body(Body::from(body))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), expected, "{kind}");
        let margin: i64 = db::account_connection(&cfg)
            .unwrap()
            .query_row(
                "SELECT target_margin FROM watchlist WHERE item_id=2",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(margin, 20);
    }
}

#[tokio::test]
async fn watchlist_pagination_keeps_the_filtered_page_and_row_through_an_item_edit() {
    let (_d, cfg, app) = setup();
    let market = db::market_connection(&cfg, false).unwrap();
    market
        .execute_batch(
            "WITH RECURSIVE n(i) AS (SELECT 101 UNION ALL SELECT i+1 FROM n WHERE i<161)
         INSERT INTO items(item_id,name,members,buy_limit,updated_at)
         SELECT i,'Shot & shell ' || i,1,50,1794906450 FROM n;",
        )
        .unwrap();
    let account = db::account_connection(&cfg).unwrap();
    account
        .execute_batch(
            "INSERT INTO watchlist(item_id,created_at)
         SELECT item_id,1794906450 FROM items WHERE item_id>=101;",
        )
        .unwrap();
    let page = "/market?q=Shot+%26+shell&view=watchlist&access=members&sort=targets&page=2";
    let row = format!("{page}#market-item-161");
    let detail = "/items/161?back=%2Fmarket%3Fq%3DShot%2B%2526%2Bshell%26view%3Dwatchlist%26access%3Dmembers%26sort%3Dtargets%26page%3D2%23market-item-161";
    let listing = get(&app, page).await;
    assert!(listing.contains("Page 2 of 2"));
    assert!(listing.contains(&format!("href=\"{detail}\"")));
    let escape = |s: &str| s.replace('&', "&amp;");
    assert!(listing.contains(&format!("name=\"return_to\" value=\"{}\"", escape(&row))));
    let back = |target: &str| format!("href=\"{}\">Back to Watchlist", escape(target));
    assert!(get(&app, detail).await.contains(&back(&row)));
    let form = serde_urlencoded::to_string([("action", "remove"), ("return_to", detail)]).unwrap();
    let (status, headers, _) = send(
        &app,
        "/watchlist/161",
        Some(&form),
        "http://testserver",
        false,
    )
    .await;
    assert_eq!(status, 303);
    assert_eq!(&headers["location"], detail);
    assert!(
        get(&app, detail)
            .await
            .contains(&back(&format!("{page}#market-h")))
    );
    let form = serde_urlencoded::to_string([("action", "add"), ("return_to", detail)]).unwrap();
    let (status, _, _) = send(
        &app,
        "/watchlist/161",
        Some(&form),
        "http://testserver",
        false,
    )
    .await;
    assert_eq!(status, 303);
    assert!(get(&app, detail).await.contains(&back(&row)));
}
