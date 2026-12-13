use super::*;
use ge_ledger::{ge_bridge, membership};
use ge_store::{market, storage_backup};
use http_body_util::BodyExt;

#[tokio::test]
async fn membership_uses_page_origin_and_remains_account_local() {
    let site = TestSite::new().await;
    let guest = site.player("a", false);
    let headers = [("cookie", guest.cookie.as_str())];
    let account = db::account_connection(&guest.cfg).unwrap();
    let owner = db::account_connection(&site.ctx().cfg).unwrap();
    let page = site.get("/pnl", &headers).await;
    assert_eq!(page.code, 200);
    assert_eq!(page.headers[header::REFERRER_POLICY], "same-origin");
    assert_eq!(
        site.get("/access", &headers).await.headers[header::REFERRER_POLICY],
        "no-referrer"
    );
    let submit = |origin: &str| {
        request(
            "/pnl/membership",
            &[
                headers[0],
                ("origin", origin),
                ("content-type", "application/x-www-form-urlencoded"),
            ],
            Some(Body::from(
                "action=save&version=0&bonds=3&held=2&expires=2033-06-01",
            )),
        )
    };
    assert_eq!(reply(&site.router, submit("null")).await.code, 403);
    assert!(membership::load(&account).unwrap().is_none());
    let saved = reply(&site.router, submit(ORIGIN)).await;
    assert_eq!(saved.code, 303, "{}", saved.text());
    assert_eq!(saved.headers[header::LOCATION], "/pnl#membership");
    assert!(
        site.get("/pnl", &headers)
            .await
            .text()
            .contains("Buy 1 more bond")
    );
    assert!(membership::load(&account).unwrap().is_some());
    assert!(membership::load(&owner).unwrap().is_none());
    site.shutdown().await;
}

#[tokio::test]
async fn duplicate_identity_headers_never_select_a_store() {
    let site = TestSite::new().await;
    let a = site.player("a", false);
    let b = site.player("b", false);
    let ambiguous = format!("{}; {}", a.cookie, b.cookie);
    let own = ("cookie", a.cookie.as_str());
    for headers in [
        vec![own, ("cookie", &b.cookie)],
        vec![("cookie", ambiguous.as_str())],
        vec![own, own],
    ] {
        assert_eq!(site.get("/positions", &headers).await.code, 401);
        let mut danger = headers;
        danger.push(("origin", ORIGIN));
        assert_eq!(
            site.post("/access/delete", &danger, json!({"confirm":"DELETE"}))
                .await
                .code,
            401
        );
    }
    let mut origin = a.headers().to_vec();
    origin.push(("origin", ORIGIN));
    assert_eq!(site.post(BOARD, &origin, snapshot(100)).await.code, 403);
    let mut folders = a.headers().to_vec();
    folders.push(("x-ge-folder", &a.digest));
    assert_eq!(site.post(BOARD, &folders, snapshot(100)).await.code, 403);
    for guest in [&a, &b] {
        assert!(
            ge_bridge::load(&db::account_connection(&guest.cfg).unwrap(), NOW)
                .unwrap()
                .is_none()
        );
    }
    site.shutdown().await;
}

#[tokio::test]
async fn accepted_uploads_hold_the_body_slot_across_client_cancellation() {
    let site = TestSite::options(|_, limits| limits.requests = 1).await;
    let gate = db::connect(accounts::registry_path(&site.ctx().cfg)).unwrap();
    gate.execute_batch("BEGIN IMMEDIATE").unwrap();
    let digest = "d".repeat(64);
    let data = json!({"digest":digest}).to_string();
    let (done, accepted) = tokio::sync::oneshot::channel();
    let body = Body::from_stream(async_stream::stream! {
        yield Ok::<_,std::convert::Infallible>(Bytes::from(data));
        let _ = done.send(());
    });
    let connect = request(
        "/access/connect",
        &[("origin", ORIGIN), ("content-type", "application/json")],
        Some(body),
    );
    let task = tokio::spawn(site.router.clone().oneshot(connect));
    accepted.await.unwrap();
    task.abort();
    let _ = task.await;
    assert_eq!(site.ctx().bodies.available_permits(), 0);
    assert_eq!(site.access("unused", "", json!({})).await.code, 429);
    gate.execute_batch("COMMIT").unwrap();
    drop(
        timeout(Duration::from_secs(5), site.ctx().bodies.acquire())
            .await
            .unwrap()
            .unwrap(),
    );
    let stored: i64 = gate
        .query_row(
            "SELECT count(*) FROM accounts WHERE folder_digest=?",
            [digest],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(stored, 1);
    site.shutdown().await;
}

#[tokio::test]
async fn a_disconnected_browser_cannot_cancel_accepted_deletion() {
    let site = TestSite::new().await;
    let guest = site.player("a", false);
    let lease = site.ctx().lease(&guest.store, false).ok().unwrap();
    let mut headers = guest.headers().to_vec();
    headers.push(("content-type", "application/json"));
    let req = request(
        "/access/delete",
        &headers,
        Some(Body::from(r#"{"confirm":"DELETE"}"#)),
    );
    let deleting = tokio::spawn(site.router.clone().oneshot(req));
    timeout(Duration::from_secs(4), async {
        while !*lease.entry.retired.borrow() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    deleting.abort();
    let _ = deleting.await;
    assert_eq!(site.get(CURSOR, &guest.headers()).await.code, 409);
    assert!(db::account_path(&guest.cfg).exists());
    drop(lease);
    let folder = guest.cfg.accounts_dir.unwrap();
    timeout(Duration::from_secs(8), site.app.shutdown())
        .await
        .unwrap();
    assert!(site._temp.path().exists());
    assert!(!folder.exists());
}

#[tokio::test]
async fn startup_rejects_lost_identity_and_resumes_pending_erasure() {
    let temp = tempfile::tempdir().unwrap();
    let cfg = Config {
        db_path: temp.path().join("market.db"),
        min_free_disk_bytes: 0,
        ..Default::default()
    };
    db::initialize_storage(&cfg).unwrap();
    let registry = Registry::for_public(&cfg, NOW).unwrap();
    let token = registry
        .connect(&cfg, &"a".repeat(64), "", "", None, NOW)
        .unwrap()
        .session
        .unwrap();
    let store = registry.device(&token, NOW).unwrap().unwrap();
    let path = accounts::registry_path(&cfg);
    let saved = path.with_extension("old");
    std::fs::rename(&path, &saved).unwrap();
    let start = || {
        start_with(
            cfg.clone(),
            Arc::new(|| NOW as f64),
            ORIGIN,
            Limits::new(&cfg).unwrap(),
        )
    };
    assert!(start().await.is_err());
    assert!(!path.exists());
    std::fs::rename(&saved, &path).unwrap();
    registry.delete_visitor(&token, &store, NOW).unwrap();
    let backup = temp.path().join("backup");
    storage_backup::backup(&cfg, &backup).unwrap();
    assert!(!backup.join("accounts/visitors").join(&store).exists());
    let folder = accounts::visitors_dir(&cfg).join(&store);
    assert!(folder.is_dir());
    let public = start().await.unwrap();
    assert!(registry.pending_deletions().unwrap().is_empty());
    assert!(!folder.exists());
    public.shutdown().await;
}

#[tokio::test]
async fn an_idle_router_retires_while_busy_entries_and_new_visits_survive() {
    let site = TestSite::new().await;
    let guest = site.player("a", false);
    let lease = site.ctx().lease(&guest.store, false).ok().unwrap();
    let account = lease.account(site.ctx()).await.unwrap();
    assert!(account.state.charts.is_none());
    account.state.pulse.record("snapshot", NOW as f64, true);
    let old = Arc::clone(&lease.entry);
    let expire = || site.ctx().pool.lock().unwrap().expire(Duration::ZERO);
    expire();
    assert!(!*old.retired.borrow());
    drop(lease);
    sleep(Duration::from_millis(1)).await;
    expire();
    assert!(*old.retired.borrow());
    let fresh = site.ctx().lease(&guest.store, false).ok().unwrap();
    assert!(!Arc::ptr_eq(&fresh.entry, &old));
    assert!(
        fresh
            .account(site.ctx())
            .await
            .unwrap()
            .state
            .pulse
            .arrivals("snapshot", 0.0)
            .is_empty()
    );
    drop(fresh);
    site.shutdown().await;
}

async fn next(body: &mut Body) -> Option<String> {
    timeout(Duration::from_secs(5), body.frame())
        .await
        .unwrap()
        .map(|frame| {
            let bytes = frame.unwrap().into_data().unwrap();
            String::from_utf8(bytes.to_vec()).unwrap()
        })
}

#[tokio::test]
async fn streams_share_market_changes_but_never_private_activity_or_revoked_sessions() {
    let site = TestSite::options(|cfg, _| cfg.public_active_accounts = 2).await;
    let owner = site.player("a", true);
    let visitor = site.player("b", false);
    let open = |guest: &Visitor| {
        site.router
            .clone()
            .oneshot(request("/flip/stream", &guest.headers(), None))
    };
    let mut first = open(&owner).await.unwrap().into_body();
    let mut other = open(&visitor).await.unwrap().into_body();
    assert_eq!(next(&mut first).await.unwrap(), "retry: 3000\n\n");
    assert_eq!(next(&mut other).await.unwrap(), "retry: 3000\n\n");
    // Simulate out-of-process writes that cannot notify the public Pulse.
    let account = db::account_connection(&owner.cfg).unwrap();
    ge_bridge::save(&account, &snapshot(120), NOW, None).unwrap();
    assert_eq!(
        next(&mut first).await.unwrap(),
        "event: sync\ndata: [\"bridge\"]\n\n"
    );
    let mut newer = snapshot(120);
    newer["saved_at"] = json!(NOW + 10);
    site.time.store(NOW + 10, Ordering::Relaxed);
    ge_bridge::save(&account, &newer, NOW + 10, None).unwrap();
    assert_eq!(
        next(&mut first).await.unwrap(),
        "event: sync\ndata: [\"link\"]\n\n"
    );
    let market = db::market_connection(&owner.cfg, false).unwrap();
    market::set_poll_state(&market, "latest", Some(NOW + 10), None, None).unwrap();
    let prices = "event: sync\ndata: [\"prices\"]\n\n";
    assert_eq!(next(&mut other).await.unwrap(), prices);
    assert_eq!(next(&mut first).await.unwrap(), prices);
    site.ctx().registry.logout(&owner.token, NOW + 10).unwrap();
    market::set_poll_state(&market, "latest", Some(NOW + 11), None, None).unwrap();
    assert!(next(&mut first).await.is_none());
    assert_eq!(next(&mut other).await.unwrap(), prices);
    assert_eq!(open(&owner).await.unwrap().status(), 401);
    site.shutdown().await;
    assert!(next(&mut other).await.is_none());
}
