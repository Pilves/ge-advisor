//! Synthetic collector requests through the real private router, with a
//! temporary split market and account. No network or player data.
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{HeaderMap, Request, StatusCode},
};
use ge_ledger::{ge_bridge, ge_events, holding_watch};
use ge_store::{config::Config, db, pulse::Pulse};
use ge_web::{AppState, Result, freshness};
use serde_json::{Value, json};
use std::sync::Arc;
use tempfile::TempDir;
use tower::ServiceExt;

const NOW: i64 = 1_794_906_042;
const READER: &str = "0123456789abcdef0123456789abcdef";
const EVENTS: &str = "/integration/ge-bridge-events";
const CURSOR: &str = "/integration/ge-bridge-events/cursor";
const BOARD: &str = "/integration/ge-bridge";
const COLLECTOR: &str = "/integration/collector";

struct Site {
    _dir: TempDir,
    cfg: Config,
    pulse: Pulse,
    router: Router,
}
impl Site {
    fn new() -> Result<Self> {
        let dir = tempfile::tempdir()?;
        let cfg = Config {
            db_path: dir.path().join("market.db"),
            ..Config::default()
        };
        db::initialize_storage(&cfg)?;
        let market = db::market_connection(&cfg, false)?;
        market.execute_batch("INSERT INTO items(item_id,name,members,buy_limit,updated_at,icon)
            VALUES(4151,'Whip <sample>',1,70,1794906000,NULL),(555,'Rune é',0,1000,1794906000,NULL);
            INSERT INTO latest VALUES(4151,120,1794906000,100,1794906000,1794906000);
            INSERT INTO bucket_1h VALUES (1794902400,4151,121,22,101,31),(1794902400,555,510,200,481,430);
            INSERT INTO bucket_5m VALUES (1794905700,4151,120,50,100,100),(1794905400,4151,122,50,101,100);
            INSERT INTO fetch_log VALUES ('5m',1794905700,1794906015,200,2000,0),('5m',1794905400,1794905715,200,2000,0);")?;
        let pulse = Pulse::default();
        let state = AppState::private(cfg.clone(), Arc::new(|| NOW as f64), pulse.clone(), None)?;
        Ok(Self {
            _dir: dir,
            cfg,
            pulse,
            router: state.router(),
        })
    }
    async fn request(
        &self,
        path: &str,
        data: Option<String>,
        hx: bool,
        origin: &str,
        reader: Option<&str>,
    ) -> (StatusCode, HeaderMap, String) {
        let mut builder = Request::builder()
            .uri(path)
            .header("host", "testserver")
            .header("origin", origin);
        if let Some(reader) = reader {
            builder = builder.header("x-ge-reader", reader);
        }
        if hx {
            builder = builder.header("hx-request", "true");
        }
        if data.is_some() {
            let content_type = if path.starts_with("/integration/") {
                "application/json"
            } else {
                "application/x-www-form-urlencoded"
            };
            builder = builder.method("POST").header("content-type", content_type);
        }
        let req = builder.body(Body::from(data.unwrap_or_default())).unwrap();
        let (parts, body) = self.router.clone().oneshot(req).await.unwrap().into_parts();
        let text =
            String::from_utf8(to_bytes(body, 8 * 1024 * 1024).await.unwrap().to_vec()).unwrap();
        (parts.status, parts.headers, text)
    }
    async fn json(
        &self,
        path: &str,
        data: Option<&Value>,
        reader: Option<&str>,
        code: u16,
    ) -> Value {
        let (status, _, text) = self
            .request(
                path,
                data.map(Value::to_string),
                true,
                "http://testserver",
                reader,
            )
            .await;
        assert_eq!(status, code, "{path} {text}");
        serde_json::from_str(&text).unwrap()
    }
    async fn form(&self, path: &str, body: &str, code: u16) -> HeaderMap {
        let (status, headers, text) = self
            .request(path, Some(body.into()), true, "http://testserver", None)
            .await;
        assert_eq!(status, code, "{path} {text}");
        headers
    }
    async fn page(&self) -> String {
        let (status, _, text) = self
            .request("/positions", None, false, "http://testserver", None)
            .await;
        assert_eq!(status, 200, "{text}");
        text
    }
}

fn board() -> Value {
    let slots=(0..8).map(|i|json!({"state":"EMPTY","slot":i,"item_id":0,"price":0,"qty":0,"filled":0,"spent":0,"seen":true})).collect::<Vec<_>>();
    json!({"saved_at":NOW-5,"logged_in":true,"bank_seen":NOW-60,"bank_loaded":true,
        "inventory_loaded":true,"ge_loaded":true,"bank_cash":8000,"inventory_cash":100000,"slots":slots,
        "inventory":[{"item_id":4151,"qty":2}]})
}
fn batch() -> Value {
    let start = (NOW - 30) * 1000;
    let base = json!({"slot":0,"itemId":4151,"side":"buy","state":"BUYING","price":100,"total":10,"done":0,"spent":0});
    let mut placed = base.clone();
    placed["type"] = json!("placed");
    placed["t"] = json!(start + 1000);
    let mut fill = base;
    fill["type"] = json!("fill");
    fill["t"] = json!(start + 2000);
    fill["done"] = json!(5);
    fill["spent"] = json!(499);
    fill["qty"] = json!(5);
    fill["gp"] = json!(499);
    json!({"from":0,"to":500,"anchor":"ae".repeat(32),"eof":true,"read_at":NOW*1000,"skipped":0,
        "events":[{"type":"login","t":start},placed,fill,{"type":"start","t":start-100,"unknown":"discard"}]})
}

#[tokio::test]
async fn collector_gates_and_per_reader_positions() -> Result<()> {
    let site = Site::new()?;
    for path in [
        CURSOR,
        EVENTS,
        BOARD,
        COLLECTOR,
        "/integration/bank-memory",
        "/integration/flipping-utilities",
    ] {
        let data = (path != CURSOR).then(|| "{}".into());
        let res = site
            .request(path, data, false, "http://testserver", None)
            .await;
        assert_eq!(res.0, 403, "{path}");
    }
    let report =
        json!({"mode":"stream","ok":true,"read":true,"error":null,"every":15,"since":NOW-3});
    for (k, v) in [
        ("mode", json!("cron")),
        ("every", json!(0)),
        ("every", json!(true)),
        ("error", json!("é".repeat(101))),
        ("ok", json!("yes")),
        ("since", json!(NOW + 61)),
        ("unknown", json!(0)),
    ] {
        let mut bad = report.clone();
        bad[k] = v;
        assert_eq!(
            site.json(COLLECTOR, Some(&bad), None, 422).await["detail"],
            "invalid collector report"
        );
    }
    site.json(COLLECTOR, Some(&report), None, 200).await;
    assert_eq!(
        site.json(CURSOR, None, Some(READER), 200).await,
        json!({"offset":0,"anchor":"","stream":true})
    );
    site.json(CURSOR, None, Some("UPPERCASE"), 422).await;
    let first = site.json(EVENTS, Some(&batch()), Some(READER), 200).await;
    assert_eq!(first["inserted"], 3);
    let second = site.json(EVENTS, Some(&batch()), Some(READER), 200).await;
    assert_eq!(second["inserted"], 0);
    assert_eq!(
        site.json(CURSOR, None, Some(READER), 200).await["offset"],
        500
    );
    // A new reader first tries the last known anchor. It can start a
    // different log without resetting the original reader.
    let other = "b".repeat(32);
    assert_eq!(
        site.json(CURSOR, None, Some(&other), 200).await["offset"],
        500
    );
    let mut alternate = batch();
    alternate["to"] = json!(100);
    alternate["events"] = json!([]);
    site.json(EVENTS, Some(&alternate), Some(&other), 200).await;
    assert_eq!(
        site.json(CURSOR, None, Some(READER), 200).await["offset"],
        500
    );
    assert_eq!(
        site.json(CURSOR, None, Some(&other), 200).await["offset"],
        100
    );
    assert_eq!(
        site.pulse.arrivals("events", 0.),
        vec![(NOW as f64, true), (NOW as f64, false), (NOW as f64, false)]
    );
    let conn = db::account_connection(&site.cfg)?;
    assert!(ge_events::active(&conn)?);
    let leak = conn.query_row(
        "SELECT count(*) FROM ge_bridge_events WHERE body LIKE '%discard%'",
        [],
        |r| r.get::<_, i64>(0),
    )?;
    assert_eq!(leak, 0);
    let pipe = freshness::pipeline(&conn, NOW, &site.cfg, &site.pulse)?;
    assert_eq!(pipe["via"], "stream");
    assert_eq!(
        pipe["timeline"][4]["ticks"],
        json!([[600.0, false], [600.0, true]])
    );
    assert_eq!(pipe["last_event"]["type"], "fill");
    Ok(())
}

#[tokio::test]
async fn positions_and_holding_forms_use_the_same_account() -> Result<()> {
    let site = Site::new()?;
    assert!(site.page().await.contains("GE Bridge is not linked"));
    let mut data = board();
    data["slots"][3] = json!({"slot":3,"state":"BUYING","item_id":4151,"price":102,"qty":10,
        "filled":4,"spent":402,"seen":true,"collected_qty":1,"collected_gp":0});
    site.json(BOARD, Some(&data), None, 200).await;
    let mut retry = data.clone();
    retry["saved_at"] = json!(NOW);
    site.json(BOARD, Some(&retry), None, 200).await;
    assert_eq!(
        site.pulse.arrivals("snapshot", 0.),
        vec![(NOW as f64, true), (NOW as f64, false)]
    );
    let bank = json!({"saved_at":NOW,"items":[{"item_id":4151,"qty":100}]});
    site.json("/integration/bank-memory", Some(&bank), None, 200)
        .await;
    let fu = json!({"saved_at":NOW,"slots":[{"slot":1,"item_id":4151,"state":"BUYING","price":100,"qty":10,"filled":4}]});
    site.json("/integration/flipping-utilities", Some(&fu), None, 200)
        .await;
    let page = site.page().await;
    assert!(page.contains("Whip &lt;sample&gt;") && page.contains("id=\"bank-4151\""));
    assert!(page.contains("120 gp") && page.contains("11,800 gp"));
    let mut invalid = retry.clone();
    invalid["slots"][0]["price"] = json!(1.5);
    site.json(BOARD, Some(&invalid), None, 422).await;
    let conn = db::account_connection(&site.cfg)?;
    let saved = ge_bridge::load(&conn, NOW)?.unwrap();
    assert_eq!(saved["slots"][0]["price"], 0);
    let hold = "/holdings/4151/hold";
    assert_eq!(
        site.request(
            hold,
            Some(String::new()),
            false,
            "https://other.invalid",
            None
        )
        .await
        .0,
        403
    );
    let (status, headers, _) = site
        .request(hold, Some(String::new()), false, "http://testserver", None)
        .await;
    assert_eq!(status, 303);
    assert_eq!(headers["location"], "/flip#sell");
    assert!(holding_watch::watched_ids(&conn)?.contains(&4151));
    assert!(site.page().await.contains("Whip &lt;sample&gt;"));
    assert_eq!(
        site.form("/holdings/4151/release", "", 204).await["hx-trigger"],
        "holdings-changed"
    );
    assert!(!holding_watch::watched_ids(&conn)?.contains(&4151));
    site.form("/holdings/4151/dismiss", "qty=%C2%B2", 422).await;
    let hidden = site.form("/holdings/555/dismiss", "qty=2", 204).await;
    let change: Value = serde_json::from_str(hidden["hx-trigger"].to_str().unwrap())?;
    assert_eq!(change["holding-dismissed"]["name"], "Rune é");
    site.form("/holdings/555/restore", "", 204).await;
    site.form("/holdings/99999999/hold", "", 404).await;
    Ok(())
}

#[tokio::test]
async fn forgetting_requires_fresh_inventory_and_retries_are_harmless() -> Result<()> {
    let site = Site::new()?;
    site.form("/holdings/forget-gone", "item=4151", 409).await;
    site.json(EVENTS, Some(&cleared_batch(900)), None, 200)
        .await;
    site.json(BOARD, Some(&banked_board()), None, 200).await;
    let conn = db::account_connection(&site.cfg)?;
    for _ in 0..2 {
        site.form("/holdings/forget-gone", "item=4151", 204).await;
        let entries = ge_events::forgotten(&conn)?;
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["dropped"], 3);
    }
    let entries = ge_events::forgotten(&conn)?;
    let data = format!("item=4151&t={}", entries[0]["t_ms"]);
    for _ in 0..2 {
        site.form("/holdings/forgotten/restore", &data, 204).await;
        assert!(ge_events::forgotten(&conn)?.is_empty());
    }
    Ok(())
}

const MULTIPART: &str = "multipart/form-data; boundary=browser";
const ENCODED: &str = "application/x-www-form-urlencoded";

fn multipart(fields: &[(&str, &str)]) -> String {
    let mut body = String::new();
    for (name, value) in fields {
        body.push_str(&format!(
            "--browser\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
        ));
    }
    body + "--browser--\r\n"
}

async fn holding_post(
    site: &Site,
    path: &str,
    media: Option<&str>,
    body: &str,
    code: u16,
) -> HeaderMap {
    let mut request = Request::post(path)
        .header("host", "testserver")
        .header("origin", "http://testserver")
        .header("hx-request", "true");
    if let Some(media) = media {
        request = request.header("content-type", media);
    }
    let response = site
        .router
        .clone()
        .oneshot(request.body(Body::from(body.to_owned())).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), code, "{path} {media:?}");
    response.into_parts().0.headers
}

async fn two_gone_buys() -> Result<Site> {
    let site = Site::new()?;
    let mut events = cleared_batch(900);
    for index in [1, 2, 4, 5] {
        let mut event = events["events"][index].clone();
        event["itemId"] = json!(555);
        event["slot"] = json!(1);
        event["t"] = json!(event["t"].as_i64().unwrap() + 3000);
        events["events"].as_array_mut().unwrap().push(event);
    }
    site.json(EVENTS, Some(&events), None, 200).await;
    site.json(BOARD, Some(&banked_board()), None, 200).await;
    Ok(site)
}

#[tokio::test]
async fn multipart_controls_dismiss_forget_and_restore_only_the_selected_holding() -> Result<()> {
    let site = two_gone_buys().await?;
    let conn = db::account_connection(&site.cfg)?;
    holding_post(
        &site,
        "/holdings/forget-gone",
        Some(MULTIPART),
        &multipart(&[("item", "4151")]),
        204,
    )
    .await;
    let entries = ge_events::forgotten(&conn)?;
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["item_id"], 4151);
    assert_eq!(entries[0]["dropped"], 3);
    let at = entries[0]["t_ms"].to_string();
    holding_post(
        &site,
        "/holdings/forgotten/restore",
        Some(MULTIPART),
        &multipart(&[("item", "4151"), ("t", &at)]),
        204,
    )
    .await;
    assert!(ge_events::forgotten(&conn)?.is_empty());
    let dismissed = holding_post(
        &site,
        "/holdings/555/dismiss",
        Some(MULTIPART),
        &multipart(&[("qty", "2")]),
        204,
    )
    .await;
    let change: Value = serde_json::from_str(dismissed["hx-trigger"].to_str().unwrap())?;
    assert_eq!(change["holding-dismissed"]["name"], "Rune é");
    Ok(())
}

#[tokio::test]
async fn malformed_or_ambiguous_holding_forms_never_become_forget_all() -> Result<()> {
    let site = two_gone_buys().await?;
    let conn = db::account_connection(&site.cfg)?;
    let path = "/holdings/forget-gone";
    for (media, body, code) in [
        (Some("application/json"), "{}", 415),
        (None, "item=4151", 415),
        (Some("multipart/form-data"), "malformed", 422),
        (Some(MULTIPART), "--browser\r\n", 422),
        (Some(ENCODED), "other=4151", 422),
        (Some(ENCODED), "item", 422),
        (Some(ENCODED), "item=4151&item=", 422),
        (Some(ENCODED), "&&", 422),
        (Some(ENCODED), "item=0", 422),
        (Some(ENCODED), "item=%zz", 422),
    ] {
        holding_post(&site, path, media, body, code).await;
        assert!(ge_events::forgotten(&conn)?.is_empty());
    }
    for fields in [
        vec![("other", "4151")],
        vec![("item", "4151"), ("item", "")],
    ] {
        holding_post(&site, path, Some(MULTIPART), &multipart(&fields), 422).await;
        assert!(ge_events::forgotten(&conn)?.is_empty());
    }
    // The explicit "Forget all" HTMX button sends no controls. The original
    // form endpoint also accepts an empty item field and an empty multipart form.
    for (media, body) in [
        (None, String::new()),
        (Some(ENCODED), "item=".into()),
        (Some(MULTIPART), multipart(&[])),
    ] {
        holding_post(&site, path, media, &body, 204).await;
        let entries = ge_events::forgotten(&conn)?;
        assert_eq!(entries.len(), 2);
        for entry in entries {
            let data = format!("item={}&t={}", entry["item_id"], entry["t_ms"]);
            site.form("/holdings/forgotten/restore", &data, 204).await;
        }
        assert!(ge_events::forgotten(&conn)?.is_empty());
    }
    Ok(())
}

async fn stream_frame(body: &mut Body) -> String {
    use http_body_util::BodyExt;
    let data = tokio::time::timeout(std::time::Duration::from_secs(8), body.frame())
        .await
        .expect("event stream did not deliver the update")
        .expect("event stream closed")
        .unwrap()
        .into_data()
        .expect("expected an SSE data frame");
    String::from_utf8(data.to_vec()).unwrap()
}

async fn open_stream(site: &Site) -> Body {
    let request = Request::builder()
        .uri("/flip/stream")
        .header("host", "testserver")
        .header("accept-encoding", "gzip")
        .body(Body::empty())
        .unwrap();
    let response = site.router.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let headers = response.headers();
    assert!(
        headers["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/event-stream")
    );
    assert_eq!(headers["cache-control"], "no-store");
    assert_eq!(headers["x-accel-buffering"], "no");
    assert!(!headers.contains_key("content-encoding"));
    let mut body = response.into_body();
    assert_eq!(stream_frame(&mut body).await, "retry: 3000\n\n");
    body
}

#[tokio::test]
async fn stream_delivers_one_uncompressed_frame_per_collector_burst_to_each_page() -> Result<()> {
    let site = Site::new()?;
    let (mut first, mut second) = tokio::join!(open_stream(&site), open_stream(&site));
    site.json(EVENTS, Some(&batch()), None, 200).await;
    site.json(BOARD, Some(&board()), None, 200).await;
    let pulse = site.pulse.clone();
    std::thread::spawn(move || pulse.record("timer", NOW as f64, false))
        .join()
        .unwrap();
    let (first_sync, second_sync) =
        tokio::join!(stream_frame(&mut first), stream_frame(&mut second));
    assert_eq!(first_sync, "event: sync\ndata: [\"bridge\", \"link\"]\n\n");
    assert_eq!(second_sync, first_sync);
    drop(first);
    // A replacement page subscribes from here, without inheriting the
    // earlier batch. Both subscribers receive the next distinct change.
    let mut next = open_stream(&site).await;
    site.pulse.record("5m", NOW as f64 + 5.0, true);
    let (a, b) = tokio::join!(stream_frame(&mut second), stream_frame(&mut next));
    assert_eq!(a, "event: sync\ndata: [\"prices\"]\n\n");
    assert_eq!(a, b);
    Ok(())
}

#[tokio::test]
async fn oversized_bank_estimates_leave_the_other_rows_and_raw_observation_intact() -> Result<()> {
    let site = Site::new()?;
    let bank = json!({"saved_at":NOW,"items":[{"item_id":4151,"qty":5},
        {"item_id":555,"qty":i32::MAX}]});
    site.json("/integration/bank-memory", Some(&bank), None, 200)
        .await;
    let market = db::market_connection(&site.cfg, false)?;
    market.execute_batch("INSERT INTO bucket_5m VALUES (1794905700,555,5000000000,1,100,1);
        WITH RECURSIVE seq(step) AS (VALUES(3) UNION ALL SELECT step+1 FROM seq WHERE step<70)
        INSERT INTO bucket_1h SELECT 1794906000-step*3600,item_id,50,5,45,5 FROM seq CROSS JOIN items;")?;
    let page = site.page().await;
    assert!(page.contains("590 gp"));
    assert!(page.contains("4,999,999,999 gp"));
    assert!(page.contains("data-label=\"Estimated proceeds\">—"));
    let c = db::account_connection(&site.cfg)?;
    let (observed, alerts) = ge_ledger::bank_alerts::find(
        &c,
        NOW,
        &site.cfg,
        &[1_794_905_700, 1_794_905_400],
        ge_store::reference_data::load_tax_exempt(),
    )?;
    assert_eq!(observed.unwrap()["items"], bank["items"]);
    assert_eq!(alerts.len(), 1);
    assert_eq!(alerts[0]["item_id"], 4151);
    assert_eq!(alerts[0]["proceeds"], 590);
    Ok(())
}

#[tokio::test]
async fn missed_logins_and_unobserved_trades_survive_the_real_event_fold() -> Result<()> {
    for missed in [true, false] {
        let site = Site::new()?;
        let mut data = batch();
        let mut events = vec![
            json!({"type":"login", "t":(NOW - 20_000)*1000}),
            json!({"type":"login", "t":(NOW - 19_000)*1000}),
            json!({"type":"logout","t":(NOW - 18_000)*1000}),
        ];
        if missed {
            let mut first = data["events"][1].clone();
            first["t"] = json!((NOW - 7200) * 1000);
            events.push(first.clone());
            first["t"] = json!((NOW - 3600) * 1000);
            first["itemId"] = json!(555);
            events.push(first);
        }
        data["events"] = json!(events);
        site.json(EVENTS, Some(&data), None, 200).await;
        site.json(BOARD, Some(&board()), None, 200).await;
        let (status, _, page) = site
            .request("/flip/section/sell", None, false, "http://testserver", None)
            .await;
        assert_eq!(status, 200, "{page}");
        assert!(page.contains(r#"id="log-gaps""#));
        assert_eq!(
            page.contains("GE Bridge missed some trades between"),
            missed
        );
        assert_eq!(page.contains("(1 more in the last day)."), missed);
        assert_eq!(
            page.contains("GE Bridge stopped without a logout between"),
            !missed
        );
    }
    Ok(())
}

#[tokio::test]
async fn private_quality_shows_the_last_feed_failure_and_the_live_collector() -> Result<()> {
    let site = Site::new()?;
    site.json(BOARD, Some(&board()), None, 200).await;
    site.json(
        COLLECTOR,
        Some(&json!({"mode":"stream","ok":true,"read":true,"error":null,
         "every":15,"since":NOW-600})),
        None,
        200,
    )
    .await;
    site.pulse
        .fail("latest", (NOW - 300) as f64, "WikiAPIError: HTTP 502");
    let (status, _, page) = site
        .request("/quality", None, false, "http://testserver", None)
        .await;
    assert_eq!(status, 200, "{page}");
    let pipeline = page.split_once(r#"<h2 id="pipeline">"#).unwrap().1;
    assert!(pipeline.contains("WikiAPIError: HTTP 502"));
    assert!(pipeline.contains(r#"<span class="badge fresh">connected</span>"#));
    for feed in [
        "Latest trades",
        "5-minute prices",
        "Hourly prices",
        "Game state",
    ] {
        assert!(pipeline.contains(feed));
    }
    Ok(())
}

/// `board()` with an empty bank, seen after anything `cleared_batch(900)` cleared.
fn banked_board() -> Value {
    let mut data = board();
    data["bank"] = json!([]);
    data
}

/// `batch()` moved `ago` seconds back, its bid cancelled and the slot cleared a second later.
fn cleared_batch(ago: i64) -> Value {
    let mut events = batch();
    let list = events["events"].as_array_mut().unwrap();
    for event in list.iter_mut() {
        event["t"] = json!(event["t"].as_i64().unwrap() - ago * 1000);
    }
    let mut cleared = list[2].clone();
    cleared.as_object_mut().unwrap().remove("qty");
    cleared.as_object_mut().unwrap().remove("gp");
    for (kind, state, offset) in [
        ("cancelled", "CANCELLED_BUY", 1000),
        ("cleared", "EMPTY", 2000),
    ] {
        let mut event = cleared.clone();
        event["type"] = json!(kind);
        event["state"] = json!(state);
        event["t"] = json!(list[2]["t"].as_i64().unwrap() + offset);
        list.push(event);
    }
    events
}

/// The 5 units collected to the bank: not carried, and `bank` is the last bank view.
async fn collected_to_bank(ago: i64, bank_seen: i64, bank: Option<Value>) -> Result<Site> {
    let site = Site::new()?;
    site.json(EVENTS, Some(&cleared_batch(ago)), None, 200)
        .await;
    let mut data = board();
    data["inventory"] = json!([]);
    data["bank_seen"] = json!(bank_seen);
    if let Some(bank) = bank {
        data["bank"] = bank;
    }
    site.json(BOARD, Some(&data), None, 200).await;
    Ok(site)
}

/// The Flip page, which lists what Forget offers.
async fn flip(site: &Site) -> String {
    let (status, _, text) = site
        .request("/flip", None, false, "http://testserver", None)
        .await;
    assert_eq!(status, 200, "{text}");
    text
}

async fn assert_not_offered(site: &Site) -> Result<String> {
    let page = flip(site).await;
    assert!(!page.contains("id=\"gone-list\""), "offered to forget");
    site.form("/holdings/forget-gone", "item=4151", 204).await;
    site.form("/holdings/forget-gone", "", 204).await;
    let conn = db::account_connection(&site.cfg)?;
    assert!(ge_events::forgotten(&conn)?.is_empty(), "route forgot it");
    Ok(page)
}

const BANK_UNSEEN: &str = "not in your bag. Open your bank to check";

#[tokio::test]
async fn a_bank_view_from_before_the_clearing_cannot_prove_a_stack_gone() -> Result<()> {
    let old = json!([{"item_id":555,"qty":1}]);
    let site = collected_to_bank(900, NOW - 1200, Some(old)).await?;
    assert!(assert_not_offered(&site).await?.contains(BANK_UNSEEN));
    Ok(())
}

#[tokio::test]
async fn a_rejected_bank_list_keeps_the_old_time() -> Result<()> {
    let site = Site::new()?;
    site.json(EVENTS, Some(&cleared_batch(900)), None, 200)
        .await;
    let mut data = board();
    data["inventory"] = json!([]);
    data["saved_at"] = json!(NOW - 6);
    data["bank_seen"] = json!(NOW - 1200);
    data["bank"] = json!([{"item_id":555,"qty":1}]);
    site.json(BOARD, Some(&data), None, 200).await;
    data["saved_at"] = json!(NOW - 5);
    data["bank_seen"] = json!(NOW - 60);
    data["bank"] = json!([{"item_id":555,"qty":0}]);
    site.json(BOARD, Some(&data), None, 200).await;
    assert_not_offered(&site).await?;
    Ok(())
}

#[tokio::test]
async fn a_just_cleared_stack_waits_ten_minutes() -> Result<()> {
    // Bank view after the clearing, snapshot within a minute of it, the units in neither.
    let site = collected_to_bank(30, NOW - 6, Some(json!([]))).await?;
    let page = assert_not_offered(&site).await?;
    assert!(!page.contains(BANK_UNSEEN));
    Ok(())
}

#[tokio::test]
async fn an_emptied_slot_the_log_has_not_reported_yet_counts_as_just_left() -> Result<()> {
    let site = Site::new()?;
    site.json(EVENTS, Some(&batch()), None, 200).await;
    let mut data = board();
    data["inventory"] = json!([]);
    data["bank"] = json!([]);
    site.json(BOARD, Some(&data), None, 200).await;
    assert_not_offered(&site).await?;
    Ok(())
}

#[tokio::test]
async fn a_true_leftover_is_offered_once_the_bank_has_been_seen() -> Result<()> {
    let site = collected_to_bank(900, NOW - 60, Some(json!([]))).await?;
    let page = flip(&site).await;
    assert!(page.contains("id=\"gone-list\"") && !page.contains(BANK_UNSEEN));
    site.form("/holdings/forget-gone", "item=4151", 204).await;
    let conn = db::account_connection(&site.cfg)?;
    assert_eq!(ge_events::forgotten(&conn)?[0]["dropped"], 5);
    Ok(())
}

#[tokio::test]
async fn a_noted_stack_named_as_members_only_is_carried() -> Result<()> {
    let site = Site::new()?;
    site.json(EVENTS, Some(&cleared_batch(900)), None, 200)
        .await;
    let mut data = board();
    data["bank"] = json!([]);
    data["inventory"] = json!([{"item_id":4152,"qty":5,"name":"Whip <sample> (Members)"}]);
    site.json(BOARD, Some(&data), None, 200).await;
    assert_not_offered(&site).await?;
    Ok(())
}

#[tokio::test]
async fn a_cancelled_sell_still_in_its_slot_is_not_gone() -> Result<()> {
    let site = Site::new()?;
    site.json(EVENTS, Some(&cleared_batch(900)), None, 200)
        .await;
    let mut data = banked_board();
    data["inventory"] = json!([]);
    data["slots"][2] = json!({"slot":2,"state":"CANCELLED_SELL","item_id":4151,"price":130,"qty":5,
        "filled":0,"spent":0,"seen":true});
    site.json(BOARD, Some(&data), None, 200).await;
    assert_not_offered(&site).await?;
    Ok(())
}

#[tokio::test]
async fn a_slot_reused_at_another_price_counts_as_just_left() -> Result<()> {
    let site = Site::new()?;
    site.json(EVENTS, Some(&batch()), None, 200).await;
    let mut data = banked_board();
    data["inventory"] = json!([]);
    data["slots"][0] = json!({"slot":0,"state":"BUYING","item_id":4151,"price":101,"qty":10,
        "filled":0,"spent":0,"seen":true});
    site.json(BOARD, Some(&data), None, 200).await;
    assert_not_offered(&site).await?;
    Ok(())
}

#[tokio::test]
async fn without_any_bank_view_nothing_is_offered_and_no_line_asks_for_one() -> Result<()> {
    let site = collected_to_bank(900, NOW - 60, None).await?;
    let page = assert_not_offered(&site).await?;
    assert!(!page.contains(BANK_UNSEEN));
    Ok(())
}
