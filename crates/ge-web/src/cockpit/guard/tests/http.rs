//! Request the rendered dashboard while the next generation is deliberately
//! blocked. This exercises the response headers, templates, and post-body
//! exposure writer in addition to the cached context checks.
use crate::{
    AppState, Result,
    cockpit::{self, DEFAULT_PAGE, PlanQuery},
    render_cache::Cache,
};
use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
    response::Response,
};
use ge_ledger::{Fields, bank_snapshot, ge_bridge, ge_events};
use ge_store::{config::Config, db};
use rusqlite::Connection;
use serde_json::{Value, json};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicI64, Ordering},
    mpsc,
};
use std::time::Duration;
use tower::ServiceExt;

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/support/market.rs"
));

struct Dashboard {
    state: AppState,
    app: Router,
    now: Arc<AtomicI64>,
    pause: Arc<AtomicBool>,
    resume: mpsc::Sender<()>,
    conn: Connection,
    _dir: tempfile::TempDir,
}

impl Dashboard {
    async fn warm(seed: impl FnOnce(&Connection, &Config) -> Result<()>) -> Result<Self> {
        let (dir, mut cfg, conn) = market()?;
        cfg.ml_live_dir = Some(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/ml_slot"),
        );
        seed(&conn, &cfg)?;
        let now = Arc::new(AtomicI64::new(NOW));
        let current = now.clone();
        let mut state = AppState::private(
            cfg,
            Arc::new(move || current.load(Ordering::SeqCst) as f64),
            Default::default(),
            None,
        )?;
        let (resume, next) = mpsc::channel();
        let next = Mutex::new(next);
        let pause = Arc::new(AtomicBool::new(false));
        let gate = pause.clone();
        let site = Arc::get_mut(&mut state.0).unwrap();
        site.cache = Cache::new(
            site.cfg.clone(),
            site.pulse.clone(),
            site.clock.clone(),
            false,
            move |cfg, pulse, q, names, now, publish| {
                if gate.swap(false, Ordering::SeqCst) {
                    let result = next.lock().unwrap().recv_timeout(Duration::from_secs(30));
                    assert_ne!(result, Err(mpsc::RecvTimeoutError::Timeout));
                }
                cockpit::compute(cfg, pulse, q, names, now, publish)
            },
        );
        state.prime();
        let first = state
            .cache
            .get(&PlanQuery::default(), &DEFAULT_PAGE, NOW, None)
            .await?;
        assert!(first.fresh);
        let app = state.router();
        Ok(Self {
            state,
            app,
            now,
            pause,
            resume,
            conn,
            _dir: dir,
        })
    }

    fn set(&self, at: i64) {
        self.now.store(at, Ordering::SeqCst);
    }

    fn save(&self, payload: &Value) -> Result<()> {
        self.set(payload.int("saved_at"));
        ge_bridge::save(&self.conn, payload, self.state.now(), Some(&self.state.cfg))?;
        Ok(())
    }

    fn exposures(&self) -> Result<i64> {
        Ok(self
            .conn
            .query_row("SELECT count(*) FROM recommendation_exposures", [], |row| {
                row.get(0)
            })?)
    }

    fn block(&self) {
        self.pause.store(true, Ordering::SeqCst);
    }

    fn release(&self) {
        self.resume.send(()).unwrap();
    }

    async fn request(&self, uri: &str, method: &str) -> Response {
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .header("host", "testserver")
            .header("origin", "http://testserver")
            .header("hx-request", "true")
            .body(Body::empty())
            .unwrap();
        self.app.clone().oneshot(req).await.unwrap()
    }

    async fn html(&self, uri: &str) -> String {
        let (parts, body) = self.request(uri, "GET").await.into_parts();
        let text =
            String::from_utf8(to_bytes(body, 8 * 1024 * 1024).await.unwrap().to_vec()).unwrap();
        assert_eq!(parts.status, StatusCode::OK, "{uri} returned {text}");
        self.state.recordings.drain().await;
        text
    }

    async fn deferred(&self, section: &str) {
        let uri = format!("/flip/section/{section}");
        let (parts, body) = self.request(&uri, "GET").await.into_parts();
        assert_eq!(parts.status, StatusCode::NO_CONTENT, "{section}");
        assert_eq!(parts.headers["x-cockpit-wait"], format!("{uri}?wait=1"));
        assert_eq!(parts.headers["cache-control"], "no-store");
        assert!(to_bytes(body, 1024).await.unwrap().is_empty());
    }
}

fn row<'a>(html: &'a str, id: &str) -> &'a str {
    html.split_once(&format!("id=\"{id}\""))
        .unwrap_or_else(|| panic!("missing row {id}"))
        .1
        .split_once("</tr>")
        .unwrap()
        .0
}

fn seven(conn: &Connection, cfg: &Config) -> Result<()> {
    save_board(conn, cfg, 7, 30_000)
}

#[tokio::test]
async fn a_stale_plan_keeps_its_quantity_and_records_both_clocks() -> Result<()> {
    let site = Dashboard::warm(seven).await?;
    assert_eq!(site.exposures()?, 0);
    site.block();
    site.save(&super::board(NOW + 2, 60_000, 7))?;
    site.deferred("buy").await;
    assert_eq!(site.exposures()?, 0);
    let html = site.html("/flip").await;
    assert!(html.contains("id=\"upd-buy-"));
    assert!(row(&html, "plan-4151").contains(r#"data-copy="29" data-copy-label="Qty""#));
    let observed: (i64, i64, i64, i64) = site.conn.query_row(
        "SELECT r.rec_qty,e.shown_ts,e.forecast_json->>'$.computed_at',
                e.forecast_json->>'$.recorded_at_ms'
         FROM recommendation_exposures e JOIN screener_recommendations r USING(rec_id)
         WHERE r.item_id=? AND r.record_only IS NULL",
        [WHIP],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
    )?;
    assert_eq!(observed, (29, NOW + 2, NOW, (NOW + 2) * 1000));
    site.release();
    let fresh = site.html("/flip/section/buy?wait=1").await;
    assert!(!fresh.contains("data-updating="));
    assert!(!row(&fresh, "plan-4151").contains(r#"data-copy="29" data-copy-label="Qty""#));
    assert_eq!(site.exposures()?, 2);
    site.state.stop().await;
    Ok(())
}

#[tokio::test]
async fn a_purchase_blocks_live_buttons_and_exposures_until_cash_is_confirmed() -> Result<()> {
    let site = Dashboard::warm(seven).await?;
    let events = |at: i64, rows: Vec<Value>| -> Result<()> {
        let from = ge_events::cursor(&site.conn, None)?.int("offset");
        let uploaded = ge_events::save(
            &site.conn,
            &json!({
                "from":from,"to":from+400,"anchor":"ae".repeat(32),"read_at":at*1000,
                "eof":true,"skipped":0,"events":rows
            }),
            at,
            None,
        )?;
        assert_eq!(uploaded.int("inserted"), rows.len() as i64);
        Ok(())
    };
    let event = |at: i64, kind: &str| {
        let mut value = super::placed(at);
        value["type"] = kind.into();
        if kind != "placed" {
            value["done"] = 1.into();
            value["spent"] = 73.into();
            if kind == "fill" {
                value["gp"] = 73.into();
                value["qty"] = 1.into();
            } else {
                value["state"] = "CANCELLED_BUY".into();
            }
        }
        value
    };
    site.block();
    site.set(NOW + 10);
    events(
        NOW + 10,
        vec![event(NOW + 8, "placed"), event(NOW + 9, "fill")],
    )?;
    for uri in ["/flip/section/buy", "/flip"] {
        let html = site.html(uri).await;
        assert!(html.contains("id=\"upd-buy-"));
        assert!(html.contains(r#"data-buy-funding-pending="1""#));
        assert!(!html.contains(r#"id="plan-4151""#));
        assert!(!html.contains(r#"data-next="buy""#));
    }
    for uri in ["/flip/section/sell", "/flip/section/strip"] {
        let html = site.html(uri).await;
        assert!(html.contains(r#"data-buy-snapshot-pending="1""#));
    }
    site.release();
    for uri in ["/flip/section/buy?wait=1", "/flip/section/buy?budget=30000"] {
        let html = site.html(uri).await;
        assert!(html.contains(r#"data-buy-funding-pending="1""#));
        assert!(!html.contains("data-updating="));
    }
    let html = site.html("/flip/section/buy?budget=30000&slots=1").await;
    assert!(html.contains(r#"id="plan-4151""#));
    assert!(!html.contains(r#"data-next="buy""#));
    site.set(NOW + 12);
    events(
        NOW + 12,
        vec![event(NOW + 11, "cancelled"), event(NOW + 12, "cleared")],
    )?;
    assert!(
        site.html("/flip")
            .await
            .contains(r#"data-buy-funding-pending="1""#)
    );
    assert_eq!(site.exposures()?, 0);
    site.save(&super::board(NOW + 14, 29_927, 7))?;
    let html = site.html("/flip/section/buy?wait=1").await;
    assert!(!html.contains("data-buy-funding-pending"));
    assert!(row(&html, "plan-4151").contains(r#"data-next="buy""#));
    site.state.stop().await;
    Ok(())
}

#[tokio::test]
async fn bank_watch_withdraws_only_that_stack_and_confirms_a_rise_for_review_only() -> Result<()> {
    let site = Dashboard::warm(|conn, cfg| {
        let prices = db::market_connection(cfg, false)?;
        prices.execute_batch(
            "INSERT INTO items(item_id,name,members,buy_limit,updated_at)
             VALUES(20997,'Twisted bow',1,8,1794906000);
             UPDATE bucket_1h SET avg_high=800,avg_low=790 WHERE item_id=4151;
             INSERT INTO bucket_1h SELECT ts,20997,800.0,4800,790.0,4800
                FROM fetch_log WHERE endpoint='1h';
             INSERT INTO bucket_5m SELECT ts,20997,1100.0,400,1000.0,400
                FROM fetch_log WHERE endpoint='5m';",
        )?;
        ge_bridge::save(conn, &super::board(NOW, 30_000, 0), NOW, Some(cfg))?;
        bank_snapshot::save(
            conn,
            &json!({"saved_at":NOW,"items":[
                {"item_id":WHIP,"qty":10_000},{"item_id":20997,"qty":10_000}
            ]}),
            NOW,
        )?;
        Ok(())
    })
    .await?;
    site.block();
    let updated = site.request("/holdings/4151/hold", "POST").await;
    assert_eq!(updated.status(), StatusCode::NO_CONTENT);
    assert_eq!(updated.headers()["hx-trigger"], "holdings-changed");
    let bank = site.html("/flip/section/bank").await;
    assert!(bank.contains("id=\"upd-bank-"));
    assert!(!bank.contains(r#"id="bank-4151""#));
    assert!(row(&bank, "bank-20997").contains(r#"data-copy="1099""#));
    let logged = site
        .conn
        .prepare("SELECT item_id,price,qty FROM shown_sells WHERE panel='bank'")?
        .query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, i64>(2)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    assert_eq!(logged, [(20997, 1099, 10000)]);
    let sell = site.html("/flip/section/sell").await;
    assert!(sell.contains(r#"id="kept-for-later""#));
    assert!(sell.contains("× 10,000 in bank"));
    assert!(sell.contains("cost unknown") && sell.contains("market 1,099"));
    assert!(!sell.contains(r#"data-next="review""#));
    site.release();

    let prices = db::market_connection(&site.state.cfg, false)?;
    for i in [1, 2] {
        let ts = T + i * 300;
        prices.execute(
            "INSERT INTO fetch_log VALUES ('5m',?,?,200,1500,0)",
            [ts, ts + 20],
        )?;
        for id in [WHIP, 20997] {
            prices.execute(
                "INSERT INTO bucket_5m VALUES (?,?,1300,400,1200,400)",
                [ts, id],
            )?;
        }
        site.set(ts + 313);
        let fresh = site.html("/flip/section/sell?wait=1").await;
        assert_eq!(fresh.contains(r#"data-next="review""#), i == 2);
        assert_eq!(fresh.contains("1,100 → 1,300"), i == 2);
        assert!(!fresh.contains(r#"id="held-4151""#));
    }
    let fresh = site.html("/flip/section/bank?wait=1").await;
    assert!(!fresh.contains(r#"id="bank-4151""#));
    assert!(fresh.contains(r#"id="bank-20997""#));
    assert_eq!(
        site.request("/holdings/4151/release", "POST")
            .await
            .status(),
        StatusCode::NO_CONTENT
    );
    assert!(
        site.html("/flip/section/bank?wait=1")
            .await
            .contains(r#"id="bank-4151""#)
    );
    site.state.stop().await;
    Ok(())
}

fn carried(at: i64) -> Value {
    let mut payload = super::board(at, 1_000_000, 0);
    payload["inventory"] = json!([{"item_id":WHIP,"qty":1000}]);
    payload
}

#[tokio::test]
async fn expired_inventory_waits_on_refresh_and_has_no_copy_buttons_in_any_plan() -> Result<()> {
    let site = Dashboard::warm(|conn, cfg| {
        ge_bridge::save(
            conn,
            &super::board(NOW - 30, 1_000_000, 0),
            NOW - 30,
            Some(cfg),
        )?;
        let mut bought = super::board(NOW - 20, 0, 0);
        bought["slots"][0] = json!({
            "state":"BOUGHT","slot":0,"price":1000,"qty":1000,"filled":1000,"spent":1_000_000,
            "item_id":WHIP,"seen":true,"collected_qty":0,"collected_gp":0
        });
        ge_bridge::save(conn, &bought, NOW - 20, Some(cfg))?;
        ge_bridge::save(conn, &carried(NOW), NOW, Some(cfg))?;
        Ok(())
    })
    .await?;
    let sell = site.html("/flip/section/sell?wait=1").await;
    assert!(sell.contains(r#"data-actions="1""#));
    assert!(row(&sell, "held-4151").contains("List at"));

    site.block();
    site.set(NOW + 360);
    site.deferred("sell").await;
    let page = site.html("/flip").await;
    assert!(page.contains("id=\"upd-sell-"));
    assert!(page.contains("Updating your inventory and offers"));
    assert!(page.contains(r#"data-actions="0""#));
    assert!(!page.contains(r#"id="held-4151""#));
    // The placeholder does not extend the earlier listing's recorded lifetime.
    let last: i64 = site.conn.query_row(
        "SELECT last_ts FROM shown_sells WHERE panel='sell' AND item_id=?",
        [WHIP],
        |r| r.get(0),
    )?;
    assert_eq!(last, NOW);
    site.release();

    let fresh = site.html("/flip/section/sell?wait=1").await;
    assert!(fresh.contains(r#"data-actions="0""#));
    let held = row(&fresh, "held-4151");
    assert!(held.contains("Last seen"));
    assert!(!held.contains("List at") && !held.contains("data-copy="));
    for (mode, key) in [("night", "eos"), ("morning", "sod")] {
        let html = site
            .html(&format!("/flip/section/{mode}?mode={mode}&wait=1"))
            .await;
        let held = row(&html, &format!("{key}-held-4151"));
        assert!(held.contains("Waiting for a fresh inventory"));
        assert!(!held.contains("data-copy="));
    }
    site.state.stop().await;
    Ok(())
}

#[tokio::test]
async fn refresh_keeps_a_noted_stack_but_withdraws_an_unrelated_item() -> Result<()> {
    let mut payload = carried(NOW);
    payload["slots"][0] = json!({"state":"BOUGHT","slot":0,"price":100,"qty":10,"filled":10,
        "spent":1000,"item_id":BOND,"seen":true});
    let site = Dashboard::warm(|conn, cfg| {
        ge_bridge::save(conn, &payload, NOW, Some(cfg))?;
        Ok(())
    })
    .await?;
    let initial = site.html("/flip/section/sell?wait=1").await;
    assert!(row(&initial, "held-4151").contains("data-copy="));
    assert!(initial.contains(r#"id="slot-0""#));
    site.block();
    payload["slots"][0]["collected_qty"] = 4.into();
    payload["slots"][0]["collected_gp"] = 0.into();
    site.save(&payload)?;
    site.deferred("sell").await;
    payload["saved_at"] = (NOW + 10).into();
    payload["inventory"][0] = json!({"item_id":WHIP+1,"qty":1000,"name":"Abyssal whip"});
    site.save(&payload)?;
    site.deferred("sell").await;
    payload["saved_at"] = (NOW + 20).into();
    payload["inventory"][0]["name"] = "Another item".into();
    site.save(&payload)?;
    let gone = site.html("/flip/section/sell").await;
    assert!(gone.contains(r#"data-sell-verified="1""#));
    assert!(gone.contains("id=\"upd-sell-"));
    assert!(!gone.contains(r#"id="held-4151""#));
    assert!(gone.contains(r#"id="slot-0""#));
    site.release();
    site.state.stop().await;
    Ok(())
}

#[tokio::test]
async fn stale_raise_disappears_until_resized_to_the_actual_coins() -> Result<()> {
    let order = |at, cash| {
        let mut payload = super::board(at, cash, 0);
        payload["slots"][0] = super::order(0, WHIP, 990, 1_000);
        payload
    };
    let site = Dashboard::warm(|conn, cfg| {
        ge_bridge::save(conn, &order(NOW, 12_000), NOW, Some(cfg))?;
        Ok(())
    })
    .await?;
    let sell = site.html("/flip/section/sell?wait=1").await;
    assert!(row(&sell, "slot-0").contains("Raise to"));
    assert!(row(&sell, "slot-0").contains(r#"data-copy="1001""#));
    site.block();
    site.save(&order(NOW + 5, 11_000))?;
    site.deferred("sell").await;
    site.save(&order(NOW + 10, 10_000))?;
    let stale = site.html("/flip/section/sell").await;
    assert!(stale.contains(r#"data-sell-verified="1""#));
    assert!(!stale.contains("Raise to"));
    site.release();
    let fresh = site.html("/flip/section/sell?wait=1").await;
    assert!(row(&fresh, "slot-0").contains("Raise to"));
    assert!(row(&fresh, "slot-0").contains(r#"data-copy="999""#));
    site.state.stop().await;
    Ok(())
}

#[tokio::test]
async fn losing_exit_support_retracts_a_funded_plan_before_recording_it() -> Result<()> {
    let site = Dashboard::warm(seven).await?;
    site.block();
    site.save(&super::board(T + 600, 30_000, 7))?;
    site.deferred("buy").await;
    site.set(T + 601);
    let expired = site.html("/flip/section/buy").await;
    assert!(expired.contains(r#"data-buy-quotes-verified="1""#));
    assert!(!expired.contains("data-buy-funding-pending"));
    assert!(!expired.contains(r#"id="plan-4151""#));
    assert!(!expired.contains(r#"data-next="buy""#));
    assert_eq!(site.exposures()?, 0);
    site.release();
    site.state.stop().await;
    Ok(())
}

#[tokio::test]
async fn collected_buys_show_their_shared_limit_or_unknown_capacity_until_expiry() -> Result<()> {
    let site = Dashboard::warm(|conn, cfg| {
        let catalog = db::market_connection(cfg, false)?;
        for id in [139, 141, 143, 2434, 12345] {
            catalog.execute(
                "INSERT INTO items(item_id,name,members,buy_limit,updated_at)
                 VALUES(?,?,1,?,?)",
                (
                    id,
                    format!("Fixture {id}"),
                    (id != 12345).then_some(100),
                    NOW,
                ),
            )?;
        }
        let mut bought = super::board(NOW - 1, 10_000_000, 0);
        for (i, (id, qty)) in [(WHIP, 30), (139, 20), (141, 80), (12345, 10)]
            .into_iter()
            .enumerate()
        {
            let slot = super::order(i as i64, id, 1000, qty);
            bought["slots"][i] = slot;
            bought["slots"][i]["state"] = "BOUGHT".into();
            bought["slots"][i]["filled"] = qty.into();
            bought["slots"][i]["spent"] = (qty * 1000).into();
        }
        ge_bridge::save(conn, &bought, NOW - 1, Some(cfg))?;
        let mut collected = super::board(NOW, 10_000_000, 0);
        collected["slots"][4] = super::order(4, BOND, 1_000_000, 1);
        ge_bridge::save(conn, &collected, NOW, Some(cfg))?;
        Ok(())
    })
    .await?;
    let html = site.html("/flip").await;
    assert_eq!(html.matches("data-limit-item=").count(), 4);
    let limit = |id: i64| {
        html.split_once(&format!(r#"<tr data-limit-item="{id}">"#))
            .unwrap_or_else(|| panic!("missing allowance for {id}"))
            .1
            .split_once("</tr>")
            .unwrap()
            .0
    };
    let partial = limit(WHIP);
    assert!(partial.contains(">30 / 70<") && partial.contains(r#"data-label="Left">40</td>"#));
    assert!(partial.contains("data-overlap"));
    let expiry = NOW - 1 + 4 * 3600;
    assert!(partial.contains(&format!(r#"data-limit-release-at="{expiry}""#)));
    let shared = limit(139);
    assert!(shared.contains("Shared across 4 variants"));
    assert!(shared.contains(">100 / 100<") && shared.contains(r#"data-label="Left"><b>0</b>"#));
    let unknown = limit(12345);
    assert!(unknown.contains(">10 / unknown<") && unknown.contains(r#"data-label="Left">–</td>"#));
    assert!(!unknown.contains("data-limit-release-at="));
    let working = limit(BOND);
    assert!(working.contains("open buy: no fixed release"));
    assert!(!working.contains("data-limit-release-at="));
    site.set(expiry);
    let expired = site.html("/flip").await;
    assert!(!expired.contains("data-limit-item="));
    assert!(expired.contains("No observed buys are counting toward a limit."));
    assert!(expired.contains(r#"data-budget-source="last_seen""#));
    site.state.stop().await;
    Ok(())
}
