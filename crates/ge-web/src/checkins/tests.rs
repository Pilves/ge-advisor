#[path = "../../../ge-screen/tests/checkins/common.rs"]
mod common;
use super::*;
use axum::{
    body::{Body, to_bytes},
    http::Request,
};
use common::*;
use ge_store::{config::Config, ignore_list, pulse::Pulse};
use std::sync::atomic::{AtomicI64, Ordering};
use tower::ServiceExt;

const ORIGIN: &str = "https://trade.test";
const SAVE: &str = "/check-ins/trial/save";
const CLEAR: &str = "/check-ins/trial/clear";

fn app(cfg: &Config, clock: &Arc<AtomicI64>) -> AppState {
    let live = Arc::clone(clock);
    AppState::new(
        cfg.clone(),
        Arc::new(move || live.load(Ordering::Relaxed) as f64),
        Pulse::default(),
        None,
        Some(ORIGIN.into()),
        true,
    )
    .unwrap()
}

fn clock() -> Arc<AtomicI64> {
    Arc::new(AtomicI64::new(NOW))
}

struct Page {
    code: u16,
    headers: HeaderMap,
    text: String,
}

impl Page {
    fn form(&self, action: &str) -> String {
        let prefix = format!("action=\"/check-ins/trial/{action}\"");
        let chunk = self
            .text
            .split_once(&prefix)
            .unwrap_or_else(|| panic!("no {action} form"))
            .1
            .split("</form>")
            .next()
            .unwrap();
        let hidden = |name| {
            chunk
                .split_once(&format!("name=\"{name}\" value=\""))
                .unwrap()
                .1
                .split('"')
                .next()
                .unwrap()
        };
        format!("expires={}&token={}", hidden("expires"), hidden("token"))
    }
}

async fn send(router: &Router, url: &str, body: Option<&str>, headers: &[(&str, &str)]) -> Page {
    let mut request = Request::builder().uri(url).header("host", "trade.test");
    if body.is_some() {
        request = request
            .method("POST")
            .header("content-type", "application/x-www-form-urlencoded");
    }
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let request = request
        .body(Body::from(body.unwrap_or("").to_string()))
        .unwrap();
    let response = router.clone().oneshot(request).await.unwrap();
    let (parts, body) = response.into_parts();
    let text = String::from_utf8(to_bytes(body, 1024 * 1024).await.unwrap().to_vec()).unwrap();
    assert_ne!(parts.status, StatusCode::INTERNAL_SERVER_ERROR, "{text}");
    Page {
        code: parts.status.as_u16(),
        headers: parts.headers,
        text,
    }
}

async fn get(router: &Router, query: &str) -> Page {
    send(router, &format!("/check-ins{query}"), None, &[]).await
}

async fn post(router: &Router, url: &str, form: &str) -> Page {
    send(router, url, Some(form), &[("origin", ORIGIN)]).await
}

#[test]
fn local_schedule_rollovers_and_daylight_saving() {
    let zone = TimeZoneDatabase::bundled().get("Europe/Tallinn").unwrap();
    let at = |date: &str, hour| {
        zone.to_timestamp(date.parse::<jiff::civil::Date>().unwrap().at(hour, 2, 0, 0))
            .unwrap()
            .as_second()
    };
    let visit = |date, hour, hours: &[i8]| schedule(at(date, hour), &zone, hours).unwrap();
    let lunch = visit("2026-11-18", 10, &[10, 14, 22]);
    assert_eq!((lunch.buy, lunch.sell), (4, 8));
    assert_eq!(visit("2026-11-18", 11, &[10, 14, 22]).first, "Today 22:00");
    assert_eq!(visit("2026-11-18", 22, &[10, 22]).first, "Tomorrow 10:00");
    assert_eq!(visit("2026-10-24", 22, &[10, 22]).buy, 13);
    assert_eq!(visit("2027-03-27", 22, &[10, 22]).buy, 11);
}

#[tokio::test]
async fn paused_live_paper_preview_and_stale_feed() {
    let (_temp, cfg) = market(false);
    let time = clock();
    let router = app(&cfg, &time).router();
    let home = get(&router, "").await;
    assert_eq!(home.code, 200);
    assert!(home.text.contains("Live offers paused"));
    assert!(!home.text.contains("data-copy=") && !home.text.contains("data-item="));
    let demo = get(&router, "?preview=50k&method=agreement").await;
    assert_eq!(demo.code, 200);
    assert!(demo.text.contains("Paper preview"));
    assert!(demo.text.contains("tested model is unavailable"));
    assert!(demo.text.contains(&format!("data-item=\"{ITEM}\"")));
    assert!(demo.text.contains("Example item 90113"));
    assert!(!demo.text.contains("data-copy="));
    assert_eq!(demo.headers[header::CACHE_CONTROL], "private, no-store");
    assert_eq!(demo.headers[header::REFERRER_POLICY], "no-referrer");
    assert_eq!(post(&router, "/check-ins", "").await.code, 405);
    for query in [
        "?preview=-1",
        "?preview=none",
        "?preview=0",
        "?layout=x",
        "?method=random",
        "?prices=oops",
        "?sizing=no",
        "?preview=111111111111111111111111111111111",
    ] {
        assert_eq!(get(&router, query).await.code, 422, "{query}");
    }
    let conn = db::account_connection(&cfg).unwrap();
    ge_bridge::save(&conn, &empty(), NOW, None).unwrap();
    let home = get(&router, "").await;
    assert!(home.text.contains("52,000 GP") && home.text.contains("data-copy=\"90\""));
    assert!(!home.text.contains("Paper preview ·"));
    ignore_list::add(&conn, ITEM, NOW).unwrap();
    assert!(!get(&router, "").await.text.contains("data-item="));
    time.store(NOW + 500, Ordering::Relaxed);
    let stale = get(&router, "?preview=14m").await;
    assert_eq!(stale.code, 503);
    assert!(!stale.text.contains("data-item="));
}

#[tokio::test]
async fn selected_model_and_digest_fallback() {
    let (_temp, cfg) = market(false);
    let digest = model(&cfg);
    let conn = db::market_connection(&cfg, false).unwrap();
    conn.execute("UPDATE items SET buy_limit=45 WHERE item_id=?", [ITEM])
        .unwrap();
    let account = db::account_connection(&cfg).unwrap();
    let mut data = empty();
    data["inventory_cash"] = json!(100_000);
    ge_bridge::save(&account, &data, NOW, None).unwrap();
    let router = with_weights(digest.clone()).with_state(app(&cfg, &clock()));
    let home = get(&router, "").await;
    assert!(home.text.contains(&digest[..12]));
    assert!(
        home.text.contains("value=\"agreement\" selected")
            && home.text.contains("value=\"spare\" selected")
    );
    assert!(home.text.contains("data-copy=\"135\"") && home.text.contains("45 per 4h"));
    let single = get(&router, "?sizing=single").await;
    assert!(single.text.contains("data-copy=\"45\"") && !single.text.contains("data-copy=\"135\""));
    std::fs::write(
        cfg.checkin_dir
            .as_ref()
            .unwrap()
            .join(format!("{digest}.json")),
        b"{}",
    )
    .unwrap();
    let fallback = get(&router, "").await;
    assert!(
        fallback.text.contains("tested model is unavailable")
            && fallback.text.contains("value=\"rule\" selected")
    );
    assert!(!fallback.text.contains(&digest[..12]));
}

#[tokio::test]
async fn same_origin_signed_trial_rechecks_live_board_and_expires() {
    let (_temp, cfg) = market(true);
    let time = clock();
    let router = with_weights(model(&cfg)).with_state(app(&cfg, &time));
    let conn = db::account_connection(&cfg).unwrap();
    ge_bridge::save(&conn, &empty(), NOW, None).unwrap();
    assert!(!get(&router, "").await.text.contains("Track these bids"));
    initial(&conn);
    let page = get(&router, "").await;
    assert!(page.text.contains("Track these bids"));
    assert_eq!(page.headers[header::REFERRER_POLICY], "same-origin");
    assert!(page.text.contains("data-copy=\"4\"") && page.text.contains("data-copy=\"50\""));
    let form = page.form("save");
    for query in [
        "?preview=1m",
        "?method=rule",
        "?layout=lunch",
        "?sizing=single",
        "?method=learned",
        "?prices=higher",
    ] {
        assert!(!get(&router, query).await.text.contains("Track these bids"));
    }
    for headers in [
        vec![],
        vec![("origin", "https://other.test")],
        vec![("origin", ORIGIN), ("sec-fetch-site", "cross-site")],
        vec![("origin", ORIGIN), ("origin", ORIGIN)],
    ] {
        assert_eq!(send(&router, SAVE, Some(&form), &headers).await.code, 403);
    }
    let bad = format!("expires={}&token=bad", NOW + 179);
    assert_eq!(post(&router, SAVE, &bad).await.code, 409);
    let other = with_weights(model(&cfg)).with_state(app(&cfg, &time));
    assert_eq!(post(&other, SAVE, &form).await.code, 409);
    assert_eq!(trial::view(&conn, NOW).unwrap().plans, 0);
    ignore_list::add(&conn, ITEM, NOW).unwrap();
    assert_eq!(post(&router, SAVE, &form).await.code, 409);
    ignore_list::remove(&conn, ITEM).unwrap();
    let saved = post(&router, SAVE, &form).await;
    assert_eq!(saved.code, 303);
    assert_eq!(saved.headers[header::LOCATION], "/check-ins#offers");
    assert_eq!(post(&router, SAVE, &form).await.code, 409);
    let after = get(&router, "").await;
    assert!(after.text.contains("Saved for the 1 GP test") && after.text.contains("1 saved plan"));
    assert!(
        !get(&router, "?preview=15k")
            .await
            .text
            .contains("1 saved plan")
    );
    let clear = after.form("clear");
    time.store(NOW + 181, Ordering::Relaxed);
    assert_eq!(post(&router, SAVE, &form).await.code, 409);
    assert_eq!(post(&router, CLEAR, &clear).await.code, 409);
    let paused = get(&router, "").await;
    assert_eq!(paused.code, 503);
    assert!(paused.text.contains("1 saved plan") && !paused.text.contains("data-copy="));
    assert_eq!(post(&router, CLEAR, &paused.form("clear")).await.code, 303);
    assert!(!get(&router, "").await.text.contains("1 saved plan"));
}

#[tokio::test]
async fn clear_rotates_key_and_corrupt_plans_are_removable() {
    let (_temp, cfg) = market(true);
    let router = with_weights(model(&cfg)).with_state(app(&cfg, &clock()));
    let conn = db::account_connection(&cfg).unwrap();
    ge_bridge::save(&conn, &empty(), NOW, None).unwrap();
    initial(&conn);
    let form = get(&router, "").await.form("save");
    assert_eq!(post(&router, SAVE, &form).await.code, 303);
    let clear = get(&router, "").await.form("clear");
    assert_eq!(post(&router, CLEAR, &clear).await.code, 303);
    assert_eq!(post(&router, SAVE, &form).await.code, 409);
    conn.execute("INSERT INTO settings VALUES(?,?)", [trial::KEY, "[false]"])
        .unwrap();
    let broken = get(&router, "").await;
    assert!(broken.text.contains("Could not read") && !broken.text.contains("Track these bids"));
    assert_eq!(post(&router, CLEAR, &broken.form("clear")).await.code, 303);
    assert!(get(&router, "").await.text.contains("Track these bids"));
}

#[tokio::test]
async fn step_down_filters_only_live_auto_and_explicit_higher_previews() {
    let (_temp, cfg) = market(true);
    let router = with_weights(model(&cfg)).with_state(app(&cfg, &clock()));
    let conn = db::account_connection(&cfg).unwrap();
    ge_bridge::save(&conn, &empty(), NOW, None).unwrap();
    let mut events = vec![json!({"type":"start","t":(NOW-3000)*1000})];
    let mut data = vec![];
    for i in 0..10 {
        let item = ITEM + 100 + i;
        data.push(json!([
            NOW - 2000 + i,
            NOW - 1820 + i,
            NOW - 600,
            0,
            [[item, 4, 100]]
        ]));
        events.extend(order(-1900 + i * 8, item, 4, 100, 0, 0));
    }
    observe(&conn, &events, NOW);
    conn.execute(
        "INSERT INTO settings VALUES(?,?)",
        [trial::KEY, &serde_json::to_string(&data).unwrap()],
    )
    .unwrap();
    let page = get(&router, "").await;
    assert!(page.text.contains("Auto now skips bids below 50 GP"));
    assert!(page.text.contains("10 of 10 measured") && page.text.contains("0 of 1,000 units"));
    assert!(!page.text.contains("data-copy=\"4\"") && page.text.contains("data-copy=\"50\""));
    assert!(
        get(&router, "?prices=all")
            .await
            .text
            .contains("data-copy=\"4\"")
    );
    let paper = get(&router, "?preview=1m").await;
    assert!(
        !paper.text.contains("10 of 10 measured") && paper.text.contains("data-item=\"90113\"")
    );
    let high = get(&router, "?preview=1m&prices=higher").await;
    assert!(
        !high.text.contains("data-item=\"90113\"") && high.text.contains("data-item=\"90114\"")
    );
    assert!(high.text.contains("prices=higher"));
}

#[tokio::test]
async fn fresh_purse_does_not_extend_saved_window() {
    let (_temp, cfg) = market(true);
    let time = clock();
    let router = with_weights(model(&cfg)).with_state(app(&cfg, &time));
    let conn = db::account_connection(&cfg).unwrap();
    ge_bridge::save(&conn, &empty(), NOW, None).unwrap();
    initial(&conn);
    let form = get(&router, "").await.form("save");
    for stamp in [NOW + 10, NOW + 15] {
        time.store(stamp, Ordering::Relaxed);
        let mut data = empty();
        data["saved_at"] = json!(stamp);
        ge_bridge::save(&conn, &data, stamp, None).unwrap();
        if stamp == NOW + 10 {
            assert_eq!(post(&router, SAVE, &form).await.code, 303);
        }
        assert!(
            get(&router, "")
                .await
                .text
                .contains(&format!("data-expires=\"{}\"", NOW + 179))
        );
    }
}
