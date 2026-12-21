use super::*;
use ge_ledger::{ge_bridge, ge_events};
use http_body_util::BodyExt;
use sha2::{Digest, Sha256};
use std::convert::Infallible;
use tokio::sync::oneshot;

#[test]
fn repeated_section_warnings_remain_scoped() {
    let log = LogLimit::default();
    assert_eq!(log.admit("A", "buy", NOW), Some(0));
    assert_eq!(log.admit("A", "buy", NOW + 1), None);
    assert_eq!(log.admit("A", "buy", NOW + 2), None);
    assert_eq!(log.admit("A", "sell", NOW + 2), Some(0));
    assert_eq!(log.admit("B", "buy", NOW + 2), Some(0));
    assert_eq!(log.admit("A", "buy", NOW + 60), Some(2));
}

#[tokio::test]
async fn admission_and_deadline_bound_even_chunked_requests() {
    let site = TestSite::options(|_, limits| {
        limits.requests = 1;
        limits.body_timeout = Duration::from_millis(150);
    })
    .await;
    let headers = [("origin", ORIGIN), ("content-type", "application/json")];
    let path = "/access/unused";
    let (begin, started) = oneshot::channel();
    let slow = Body::from_stream(async_stream::stream! {
        let _=begin.send(());
        std::future::pending::<()>().await;
        yield Ok::<_,Infallible>(Bytes::from_static(b"{}"));
    });
    let first = tokio::spawn(
        site.router
            .clone()
            .oneshot(request(path, &headers, Some(slow))),
    );
    started.await.unwrap();
    let unread = Body::from_stream(futures_util::stream::poll_fn(
        |_| -> std::task::Poll<Option<std::result::Result<Bytes, Infallible>>> {
            panic!("request over the limit was read")
        },
    ));
    let busy = reply(&site.router, request(path, &headers, Some(unread))).await;
    assert_eq!(busy.code, 429);
    assert_eq!(busy.headers[header::RETRY_AFTER], "2");
    first.abort();
    let _ = first.await;
    assert_eq!(site.access("unused", "", json!({})).await.code, 404);
    let stalled = Body::from_stream(futures_util::stream::pending::<
        std::result::Result<Bytes, Infallible>,
    >());
    assert_eq!(
        reply(&site.router, request(path, &headers, Some(stalled)))
            .await
            .code,
        408
    );
    assert_eq!(site.access("unused", "", json!({})).await.code, 404);
    let too_large = Body::from_stream(async_stream::stream! {
        yield Ok::<_,Infallible>(Bytes::from(vec![0;1024]));
        yield Ok::<_,Infallible>(Bytes::from_static(b"x"));
        panic!("extra frame was read");
    });
    assert_eq!(
        reply(&site.router, request(path, &headers, Some(too_large)))
            .await
            .code,
        413
    );
    assert_eq!(
        reply(
            &site.router,
            request(BOARD, &headers, Some(Body::from(vec![1; MAX_UPLOAD + 1])))
        )
        .await
        .code,
        413
    );
    site.shutdown().await;
}

#[tokio::test]
async fn isolated_accounts_with_scoped_collector_and_shared_read_only_market() {
    let site = TestSite::new().await;
    let owner = site.player("1", true);
    let guest = site.player("2", false);
    let market = db::market_connection(&site.ctx().cfg, true).unwrap();
    let version = || {
        market
            .query_row("PRAGMA data_version", [], |row| row.get::<_, i64>(0))
            .unwrap()
    };
    let before = version();
    for (visitor, cash) in [(&owner, 13700), (&guest, 29000)] {
        let result = site.post(BOARD, &visitor.headers(), snapshot(cash)).await;
        assert_eq!(result.code, 200, "{}", result.text());
        let conn = db::account_connection(&visitor.cfg).unwrap();
        assert_eq!(
            ge_bridge::load(&conn, NOW).unwrap().unwrap()["inventory_cash"],
            cash
        );
        assert!(conn.execute("DELETE FROM market.items", []).is_err());
    }
    let mut wrong = guest.headers();
    wrong[2].1 = &owner.digest;
    assert_eq!(site.post(BOARD, &wrong, snapshot(10)).await.code, 403);
    for route in [
        "/integration/flipping-utilities",
        BOARD,
        "/integration/bank-memory",
        EVENTS,
        "/integration/collector",
    ] {
        assert_eq!(
            site.post(
                route,
                &[
                    ("cookie", &owner.cookie),
                    ("origin", ORIGIN),
                    ("hx-request", "true")
                ],
                json!({})
            )
            .await
            .code,
            403
        );
    }
    let token = site
        .ctx()
        .registry
        .issue(&guest.token, "collector", NOW)
        .unwrap();
    let bearer = format!("Bearer {token}");
    let auth = [("authorization", bearer.as_str()), ("hx-request", "true")];
    assert_eq!(site.get("/flip", &auth).await.code, 401);
    assert_eq!(site.get(CURSOR, &auth).await.code, 200);
    for extra in [
        ("cookie", owner.cookie.as_str()),
        ("authorization", bearer.as_str()),
    ] {
        assert_eq!(site.get(CURSOR, &[auth[0], auth[1], extra]).await.code, 401);
    }
    for (digest, code) in [(&owner.digest, 403), (&guest.digest, 200)] {
        assert_eq!(
            site.get(CURSOR, &[auth[0], auth[1], ("x-ge-folder", digest)])
                .await
                .code,
            code
        );
    }
    site.time.store(NOW + 1, Ordering::Relaxed);
    let mut newer = snapshot(32000);
    newer["saved_at"] = json!(NOW + 1);
    assert_eq!(site.post(BOARD, &auth, newer).await.code, 200);
    assert_eq!(
        site.post(
            BOARD,
            &[auth[0], auth[1], ("origin", "https://elsewhere.test")],
            snapshot(99)
        )
        .await
        .code,
        403
    );
    for (visitor, cash) in [(&owner, 13700), (&guest, 32000)] {
        let page = site.get("/connect", &visitor.headers()).await;
        assert_eq!(page.code, 200);
        assert!(
            page.text().contains("data-public-account=\"1\"") && page.text().contains("/access")
        );
        let conn = db::account_connection(&visitor.cfg).unwrap();
        assert_eq!(
            ge_bridge::load(&conn, NOW).unwrap().unwrap()["inventory_cash"],
            cash
        );
    }
    assert_eq!(version(), before);
    let file = db::account_path(&guest.cfg);
    std::fs::rename(&file, file.with_extension("saved")).unwrap();
    assert_eq!(site.get("/connect", &guest.headers()).await.code, 503);
    assert!(!file.exists());
    site.shutdown().await;
}

#[tokio::test]
async fn independent_browser_log_positions_and_activation() {
    let site = TestSite::new().await;
    let visitor = site.player("1", false);
    let path = db::account_path(&visitor.cfg);
    std::fs::rename(&path, path.with_extension("current")).unwrap();
    let conn = db::connect(&path).unwrap();
    conn.execute_batch(include_str!(
        "../../../../../src/ge_advisor/migrations/account/0001_baseline.sql"
    ))
    .unwrap();
    conn.pragma_update(None, "user_version", 1).unwrap();
    conn.pragma_update(None, "application_id", db::ACCOUNT_ID)
        .unwrap();
    drop(conn);
    let a = "a".repeat(32);
    let b = "b".repeat(32);
    let mut pc = visitor.headers().to_vec();
    pc.push(("x-ge-reader", &a));
    let mut laptop = visitor.headers().to_vec();
    laptop.push(("x-ge-reader", &b));
    assert_eq!(site.get(CURSOR, &pc).await.code, 200);
    let conn = db::account_connection(&visitor.cfg).unwrap();
    assert!(db::pending_migrations(&conn).unwrap().is_empty());
    assert!(
        ge_events::active(&conn).unwrap()
            || conn
                .query_row("SELECT count(*) FROM event_ledger_state", [], |r| r
                    .get::<_, i64>(0))
                .unwrap()
                > 0
    );
    let batch = |to, letter: &str, t, base| {
        json!({"from":0,"to":to,"anchor":letter.repeat(64),"eof":true,
        "read_at":NOW*1000,"skipped":0,"events":[{"type":"login","t":t}],"base":base})
    };
    let start = json!({"offset":0,"anchor":""});
    let first = site
        .post(EVENTS, &pc, batch(20, "a", NOW * 1000, start))
        .await;
    assert_eq!(first.json()["offset"], 20, "{}", first.text());
    assert_eq!(site.get(CURSOR, &laptop).await.json()["offset"], 20);
    let offered = json!({"offset":20,"anchor":"a".repeat(64)});
    let second = site
        .post(EVENTS, &laptop, batch(30, "b", NOW * 1000 - 1, offered))
        .await;
    assert_eq!(second.json()["offset"], 30);
    assert_eq!(site.get(CURSOR, &pc).await.json()["offset"], 20);
    assert_eq!(site.get(CURSOR, &laptop).await.json()["offset"], 30);
    site.shutdown().await;
}

#[tokio::test]
async fn visitor_limits_spare_historical_uploads() {
    for store_limit in [true, false] {
        let site = TestSite::options(|cfg, _| {
            if store_limit {
                cfg.visitor_store_bytes = 1;
            } else {
                cfg.visitor_budget_bytes = 1;
            }
        })
        .await;
        let owner = site.player("1", true);
        let guest = site.player("2", false);
        let refused = site.post(BOARD, &guest.headers(), snapshot(10)).await;
        assert_eq!(refused.code, 507);
        assert_eq!(
            refused.json()["detail"],
            if store_limit {
                accounts::STORE_FULL
            } else {
                accounts::SERVER_FULL
            }
        );
        assert_eq!(
            site.post(BOARD, &owner.headers(), snapshot(12)).await.code,
            200
        );
        if !store_limit {
            assert_eq!(
                site.access("connect", "", json!({"digest":"3".repeat(64)}))
                    .await
                    .code,
                507
            );
        }
        site.shutdown().await;
    }
}

#[tokio::test]
async fn a_new_player_retires_a_stream_and_can_reconnect() {
    let site = TestSite::new().await;
    let viewer = site.player("a", false);
    let next = site.player("b", false);
    let open = || {
        site.router
            .clone()
            .oneshot(request("/flip/stream", &viewer.headers(), None))
    };
    let mut body = open().await.unwrap().into_body();
    assert_eq!(
        body.frame().await.unwrap().unwrap().into_data().unwrap(),
        "retry: 3000\n\n"
    );
    let arriving = site.get(CURSOR, &next.headers()).await;
    assert_eq!(arriving.code, 200);
    assert!(
        timeout(Duration::from_secs(5), body.frame())
            .await
            .unwrap()
            .is_none()
    );
    let mut again = open().await.unwrap().into_body();
    assert_eq!(
        again.frame().await.unwrap().unwrap().into_data().unwrap(),
        "retry: 3000\n\n"
    );
    // A stalled client cannot prevent shutdown from retiring its watcher.
    site.shutdown().await;
    assert!(again.frame().await.is_none());
}

#[tokio::test]
async fn no_eviction_of_in_flight_requests_and_per_player_caps() {
    let site = TestSite::options(|_, limits| limits.streams = 8).await;
    let a = site.player("a", false);
    let b = site.player("b", false);
    let leases: Vec<_> = (0..8)
        .map(|_| site.ctx().lease(&a.store, false).ok().unwrap())
        .collect();
    assert_eq!(site.get(CURSOR, &a.headers()).await.code, 429);
    assert_eq!(site.get(CURSOR, &b.headers()).await.code, 429);
    drop(leases);
    let streams: Vec<_> = (0..4)
        .map(|_| site.ctx().lease(&a.store, true).ok().unwrap())
        .collect();
    assert!(matches!(
        site.ctx().lease(&a.store, true),
        Err(Refusal::Busy)
    ));
    assert_eq!(site.get(CURSOR, &b.headers()).await.code, 200);
    assert!(*streams[0].entry.retired.borrow());
    drop(streams);
    site.shutdown().await;
}

#[tokio::test]
async fn deletion_waits_for_retired_work_and_revokes_all_credentials() {
    let site = TestSite::new().await;
    let owner = site.player("a", true);
    let guest = site.player("b", false);
    let confirmed = json!({"confirm":"DELETE"});
    assert_eq!(site.access("delete", "", confirmed.clone()).await.code, 401);
    assert_eq!(
        site.access("delete", &owner.token, confirmed.clone())
            .await
            .code,
        403
    );
    assert_eq!(
        site.access(
            "delete",
            &guest.token,
            json!({"confirm":"DELETE","extra":1})
        )
        .await
        .code,
        400
    );
    let registry = &site.ctx().registry;
    let pair = registry.issue(&guest.token, "pair", NOW).unwrap();
    let second = registry
        .redeem(&pair, "pair", NOW)
        .unwrap()
        .session
        .unwrap();
    let bearer = registry.issue(&guest.token, "collector", NOW).unwrap();
    let recovery = registry.issue(&guest.token, "recovery", NOW).unwrap();
    let lease = site.ctx().lease(&guest.store, true).ok().unwrap();
    assert!(lease.account(site.ctx()).await.is_some());
    assert_eq!(site.get(CURSOR, &owner.headers()).await.code, 200);
    assert!(*lease.entry.retired.borrow());
    let mut deletion = Box::pin(site.access("delete", &guest.token, confirmed));
    assert!(
        timeout(Duration::from_millis(80), &mut deletion)
            .await
            .is_err()
    );
    assert!(db::account_path(&guest.cfg).is_file());
    drop(lease);
    let response = deletion.await;
    assert_eq!(response.code, 200);
    assert!(
        response.headers[header::SET_COOKIE]
            .to_str()
            .unwrap()
            .contains("Max-Age=0")
    );
    assert!(!guest.cfg.accounts_dir.as_ref().unwrap().exists());
    for device in [&guest.token, &second] {
        assert!(registry.device(device, NOW).unwrap().is_none());
    }
    assert!(registry.collector(&bearer, NOW).unwrap().is_none());
    assert!(registry.redeem(&recovery, "recovery", NOW).is_err());
    assert_eq!(
        registry.device(&owner.token, NOW).unwrap().as_deref(),
        Some("default")
    );
    assert!(db::account_path(&owner.cfg).is_file());
    assert_ne!(site.player("b", false).store, guest.store);
    site.shutdown().await;
}

#[tokio::test]
async fn large_folds_reserve_one_slot_per_account_before_shared_workers() {
    let site = TestSite::options(|cfg, _| cfg.public_active_accounts = 2).await;
    let first = site.player("a", false);
    let second = site.player("b", false);
    for player in [&first, &second] {
        let conn = db::account_connection(&player.cfg).unwrap();
        conn.execute(
            "INSERT INTO settings VALUES('test.size',?)",
            [" ".repeat(8 * 1024 * 1024)],
        )
        .unwrap();
    }
    let a = site.ctx().lease(&first.store, false).ok().unwrap();
    let b = site.ctx().lease(&second.store, false).ok().unwrap();
    let first_fold = a.entry.fold_admission(site.ctx());
    let second_fold = b.entry.fold_admission(site.ctx());
    let held = first_fold.permit().await.unwrap().unwrap();
    let mut queued = Box::pin(first_fold.permit());
    assert!(
        timeout(Duration::from_millis(50), &mut queued)
            .await
            .is_err()
    );
    let other = timeout(Duration::from_secs(2), second_fold.permit())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(site.ctx().ledger_workers.available_permits(), 0);
    drop(held);
    drop(queued.await.unwrap().unwrap());
    drop(other);
    drop((a, b));
    site.shutdown().await;
}

fn placement_batch(logins: i64) -> Value {
    let mut events: Vec<_> = (1..=logins)
        .rev()
        .map(|i| json!({"t":NOW*1000-i,"type":"login"}))
        .collect();
    events.push(
        json!({"t":NOW*1000,"type":"placed","slot":7,"itemId":4151,"side":"buy",
        "state":"BUYING","price":1001,"total":29,"done":0,"spent":0}),
    );
    json!({"from":0,"to":100*(logins+1),"anchor":"ab".repeat(32),"read_at":NOW*1000,
        "base":{"offset":0,"anchor":""},"skipped":0,"eof":true,"events":events})
}

fn event_request(player: &Visitor, batch: &Value) -> Request {
    let mut headers = player.headers().to_vec();
    headers.push(("content-type", "application/json"));
    request(EVENTS, &headers, Some(Body::from(batch.to_string())))
}

#[tokio::test]
async fn first_import_crossing_eight_mib_in_the_wal_waits_only_after_raw_commit() {
    const LIMIT: u64 = 8 * 1024 * 1024;
    let site = TestSite::options(|cfg, _| cfg.public_active_accounts = 2).await;
    let player = site.player("a", false);
    let other = site.player("b", false);
    assert_eq!(site.get(CURSOR, &player.headers()).await.code, 200);
    let file = db::account_path(&player.cfg);
    let folder = file.parent().unwrap();
    let conn = db::account_connection(&player.cfg).unwrap();
    conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)")
        .unwrap();
    let room = LIMIT - file.metadata().unwrap().len() - 64 * 1024;
    conn.execute(
        "INSERT INTO settings VALUES ('test.size',?)",
        [" ".repeat(room as usize)],
    )
    .unwrap();
    conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)")
        .unwrap();
    assert!(accounts::store_bytes(folder).unwrap() < LIMIT);

    let total = site.ctx().requests.available_permits();
    let workers = site.ctx().ledger_workers.acquire_many(2).await.unwrap();
    let batch = placement_batch(2048);
    let mut upload = tokio::spawn(site.router.clone().oneshot(event_request(&player, &batch)));
    timeout(Duration::from_secs(5), async {
        while ge_events::cursor(&conn, None).unwrap()["offset"] != batch["to"] {
            sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the raw rows and cursor must commit before admission");
    assert!(file.metadata().unwrap().len() < LIMIT);
    assert!(accounts::store_bytes(folder).unwrap() >= LIMIT);
    assert!(
        timeout(Duration::from_millis(100), &mut upload)
            .await
            .is_err()
    );
    let last = || {
        conn.query_row("SELECT last_event_id FROM event_ledger_state", [], |r| {
            r.get::<_, i64>(0)
        })
        .unwrap()
    };
    assert_eq!(last(), 0);
    assert!(!ge_events::active(&conn).unwrap());
    conn.execute_batch("PRAGMA busy_timeout=100; BEGIN IMMEDIATE; ROLLBACK;")
        .unwrap();
    // A small player still gets a turn while both large workers are busy.
    let small = timeout(
        Duration::from_secs(5),
        site.post(EVENTS, &other.headers(), placement_batch(0)),
    )
    .await
    .unwrap();
    assert_eq!(small.json()["inserted"], 1);
    // Admission survives a dropped browser connection after body receipt.
    upload.abort();
    assert!(upload.await.unwrap_err().is_cancelled());
    assert_eq!(site.ctx().requests.available_permits(), total - 1);
    assert_eq!(site.ctx().bodies.available_permits(), total - 1);
    drop(workers);
    drop(
        timeout(
            Duration::from_secs(5),
            site.ctx().requests.acquire_many(total as u32),
        )
        .await
        .unwrap()
        .unwrap(),
    );
    assert_eq!(last(), 2049);
    assert!(ge_events::active(&conn).unwrap());
    let retry = site.post(EVENTS, &player.headers(), batch.clone()).await;
    assert_eq!(
        retry.json(),
        json!({"ok":true,"inserted":0,"dropped":0,"offset":batch["to"],"anchor":batch["anchor"]})
    );
    assert_eq!(site.ctx().ledger_workers.available_permits(), 2);
    site.shutdown().await;
}

#[tokio::test]
async fn failed_public_fold_retries_the_committed_batch_and_attributes_once() {
    let site = TestSite::new().await;
    let player = site.player("a", false);
    assert_eq!(site.get(CURSOR, &player.headers()).await.code, 200);
    let conn = db::account_connection(&player.cfg).unwrap();
    conn.execute(
        "INSERT INTO settings VALUES ('test.size',?)",
        [" ".repeat(8 * 1024 * 1024)],
    )
    .unwrap();
    let shown = NOW - 30;
    conn.execute(
        "INSERT INTO screener_recommendations
         (rec_id,fingerprint,mode,item_id,rec_buy_price,rec_sell_price,rec_qty,created_ts,last_seen_ts,assumed_capture_rate)
         VALUES(1,'sample','flip_now',4151,1001,1100,29,?1,?1,0.05)", [shown]).unwrap();
    conn.execute(
        "INSERT INTO recommendation_exposures(rec_id,shown_ts,forecast_json) VALUES (1,?,?)",
        (
            shown,
            json!({"expected_sold_qty":12.5,"recorded_at_ms":shown*1000}).to_string(),
        ),
    )
    .unwrap();
    conn.execute_batch(
        "CREATE TRIGGER fail_link BEFORE INSERT ON event_offer_links
                        BEGIN SELECT RAISE(ABORT,'temporary failure'); END;",
    )
    .unwrap();
    let batch = placement_batch(0);
    let res = site
        .router
        .clone()
        .oneshot(event_request(&player, &batch))
        .await
        .unwrap();
    assert_eq!(res.status(), 500);
    assert_eq!(site.ctx().ledger_workers.available_permits(), 2);
    assert_eq!(
        ge_events::cursor(&conn, None).unwrap()["offset"],
        batch["to"]
    );
    let count = |table: &str| {
        conn.query_row(&format!("SELECT count(*) FROM {table}"), [], |r| {
            r.get::<_, i64>(0)
        })
        .unwrap()
    };
    assert_eq!(count("ge_bridge_events"), 1);
    assert_eq!(count("event_offers"), 0);
    conn.execute_batch("DROP TRIGGER fail_link").unwrap();
    for _ in 0..2 {
        let retry = site.post(EVENTS, &player.headers(), batch.clone()).await;
        assert_eq!(retry.code, 200);
        assert_eq!(retry.json()["inserted"], 0);
        assert_eq!(count("ge_bridge_events"), 1);
        assert_eq!(count("event_offers"), 1);
        assert_eq!(count("event_offer_links"), 1);
        let link = conn
            .query_row(
                "SELECT status,shown_ts,expected_sold_qty FROM event_offer_links",
                [],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, i64>(1)?,
                        r.get::<_, f64>(2)?,
                    ))
                },
            )
            .unwrap();
        assert_eq!(link, ("app".into(), shown, 12.5));
    }
    site.shutdown().await;
}

#[tokio::test]
async fn check_ins_opt_in_is_private_to_one_authenticated_account() {
    let site =
        TestSite::options(|cfg, _| cfg.checkin_dir = Some(cfg.db_path.with_file_name("models")))
            .await;
    let opted = site.player("a", false);
    let other = site.player("b", false);
    let flags = site
        .ctx()
        .cfg
        .checkin_dir
        .as_ref()
        .unwrap()
        .join("accounts");
    std::fs::create_dir_all(&flags).unwrap();
    let label = format!(
        "{:x}",
        Sha256::digest(format!("check-ins/v1/{}", opted.store))
    );
    std::fs::write(flags.join(label), b"").unwrap();
    let conn = db::market_connection(&site.ctx().cfg, false).unwrap();
    let at = NOW / 3600 * 3600;
    conn.execute(
        "WITH RECURSIVE hours(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM hours WHERE i<408)
        INSERT INTO fetch_log(endpoint,ts,fetched_at,http_status,n_items,revised)
        SELECT '1h',?1-i*3600,?1-(i-1)*3600+10,200,100,0 FROM hours",
        [at],
    )
    .unwrap();
    ge_store::market::record_fetch(&conn, "5m", NOW / 300 * 300 - 300, NOW - 20, 200, 100, 0)
        .unwrap();
    ge_store::market::set_poll_state(&conn, "latest", Some(NOW), None, None).unwrap();
    conn.execute("INSERT INTO latest VALUES(1,10,?1,5,?1,?1)", [NOW])
        .unwrap();
    assert_eq!(site.get("/check-ins", &[]).await.code, 401);
    assert_eq!(
        site.get("/check-ins?preview=50k", &other.headers())
            .await
            .code,
        404
    );
    assert!(
        !site
            .get("/connect", &other.headers())
            .await
            .text()
            .contains("/check-ins")
    );
    let live = site.get("/check-ins", &opted.headers()).await;
    assert_eq!(live.code, 200);
    assert!(
        live.text().contains("Synced account") && live.text().contains("id=\"ge-sync-access\"")
    );
    site.shutdown().await;
}

#[tokio::test]
async fn an_account_page_failure_is_logged_once_with_its_route() {
    let site = TestSite::new().await;
    let guest = site.player("a", false);
    let headers = [("cookie", guest.cookie.as_str())];
    assert_eq!(site.get("/positions", &headers).await.code, 200);
    db::account_connection(&guest.cfg)
        .unwrap()
        .execute("DROP TABLE holding_dismissals", [])
        .unwrap();
    let log = crate::error::tests::Log::default();
    let _capture = log.capture();
    let response = site
        .router
        .clone()
        .oneshot(request("/positions", &headers, None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let line = log.text();
    assert_eq!(line.matches("request_failed").count(), 1, "{line}");
    assert!(line.contains("\"route\":\"/positions\""), "{line}");
    assert!(!line.contains(&guest.token), "{line}");
    site.shutdown().await;
}

#[tokio::test]
async fn an_account_that_cannot_open_is_logged_with_its_cause() {
    let site = TestSite::new().await;
    let guest = site.player("a", false);
    std::fs::write(db::account_path(&guest.cfg), b"not a database").unwrap();
    let log = crate::error::tests::Log::default();
    let _capture = log.capture();
    let response = site
        .router
        .clone()
        .oneshot(request("/positions", &[("cookie", &guest.cookie)], None))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let text = log.text();
    assert!(text.contains("account_activation_failed"), "{text}");
    assert!(text.contains("\"error\":"), "{text}");
    assert!(!text.contains(&guest.store), "{text}");
    site.shutdown().await;
}
