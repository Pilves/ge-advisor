//! The public gate and the inner cockpit share one request lifetime, including
//! a recording started after the final response chunk has been sent.
use super::{ORIGIN, TestSite, request};
use crate::{
    Result,
    public::{Limits, Recording, start_with},
};
use axum::{
    body::to_bytes,
    http::{Method, header},
    response::Response,
};
use ge_ledger::ge_bridge;
use ge_store::{config::Config, db};
use http_body_util::BodyExt;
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
include!("../../../tests/support/market.rs");

async fn setup() -> Result<(TestSite, super::Visitor, Connection, Connection)> {
    let (temp, mut cfg, owner) = market()?;
    cfg.min_free_disk_bytes = 0;
    cfg.public_active_accounts = 1;
    let limits = Limits::new(&cfg)?;
    let time = Arc::new(AtomicI64::new(NOW));
    let current = time.clone();
    let app = start_with(
        cfg,
        Arc::new(move || current.load(Ordering::SeqCst) as f64),
        ORIGIN,
        limits,
    )
    .await?;
    let site = TestSite {
        _temp: temp,
        router: app.router(),
        app,
        time,
    };
    let guest = site.player("a", false);
    let account = db::account_connection(&guest.cfg)?;
    save_board(&account, &guest.cfg, 7, 30_000)?;
    Ok((site, guest, account, owner))
}

fn views(conn: &Connection) -> i64 {
    conn.query_row("SELECT count(*) FROM recommendation_exposures", [], |row| {
        row.get(0)
    })
    .unwrap()
}

async fn get(site: &TestSite, path: &str, guest: &super::Visitor, gzip: bool) -> Response {
    let mut headers = guest.headers().to_vec();
    if gzip {
        headers.push(("accept-encoding", "gzip"));
    }
    let response = site
        .router
        .clone()
        .oneshot(request(path, &headers, None))
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    response
}

#[tokio::test]
async fn only_a_sent_quote_is_recorded_and_only_in_that_visitors_store() -> Result<()> {
    let (site, guest, account, owner) = setup().await?;
    let next = site.player("b", false);
    let available = || site.ctx().requests.available_permits();
    let initial = available();
    let quote = get(&site, "/flip/section/buy", &guest, false).await;
    assert_eq!(available(), initial - 1);
    assert_eq!(site.get(super::CURSOR, &next.headers()).await.code, 429);
    drop(quote);
    assert_eq!(available(), initial);
    assert_eq!(views(&account), 0);
    let response = get(&site, "/flip", &guest, true).await;
    assert_eq!(response.headers()["content-encoding"], "gzip");
    assert_eq!(available(), initial - 1);
    assert_eq!(views(&account), 0);
    to_bytes(response.into_body(), 8 * 1024 * 1024)
        .await
        .unwrap();
    drop(
        timeout(
            Duration::from_secs(5),
            site.ctx().requests.acquire_many(initial as u32),
        )
        .await
        .unwrap()
        .unwrap(),
    );
    assert_eq!(available(), initial);
    assert!(views(&account) > 0);
    assert_eq!(
        account.query_row(
            "SELECT item_id FROM screener_recommendations LIMIT 1",
            [],
            |r| r.get::<_, i64>(0)
        )?,
        WHIP
    );
    assert_eq!(views(&owner), 0);
    assert_eq!(site.get(super::CURSOR, &next.headers()).await.code, 200);
    assert_eq!(views(&db::account_connection(&next.cfg)?), 0);
    site.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn plain_and_gzip_finish_before_sqlite_and_keep_the_slot_and_eof_clock() -> Result<()> {
    for gzip in [false, true] {
        let (site, guest, account, _owner) = setup().await?;
        let initial = site.ctx().requests.available_permits();
        let response = get(&site, "/flip", &guest, gzip).await;
        assert_eq!(
            response.headers().contains_key(header::CONTENT_ENCODING),
            gzip
        );
        assert!(!response.headers().contains_key(header::CONTENT_LENGTH));
        account.execute_batch("BEGIN IMMEDIATE")?;
        let mut body = response.into_body();
        let first = timeout(Duration::from_secs(2), body.frame())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .into_data()
            .unwrap();
        assert!(!first.is_empty());
        site.time.store(NOW + 1, Ordering::SeqCst);
        timeout(Duration::from_secs(2), to_bytes(body, 8 * 1024 * 1024))
            .await
            .expect("a locked writer must not delay the HTTP response")
            .unwrap();
        site.time.store(NOW + 4, Ordering::SeqCst);
        assert_eq!(site.ctx().requests.available_permits(), initial - 1);
        assert_eq!(views(&account), 0);
        let mut shutdown = Box::pin(site.shutdown());
        assert!(
            timeout(Duration::from_millis(80), &mut shutdown)
                .await
                .is_err()
        );
        account.execute_batch("COMMIT")?;
        shutdown.await;
        let recorded: (i64, i64) = account.query_row(
            "SELECT shown_ts, forecast_json->>'$.recorded_at_ms' FROM recommendation_exposures
             JOIN screener_recommendations USING(rec_id) WHERE item_id=? AND record_only IS NULL",
            [WHIP],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        assert_eq!(recorded, (NOW, (NOW + 1) * 1000));
    }
    Ok(())
}

#[tokio::test]
async fn head_and_dropped_frames_never_count_as_exposures() -> Result<()> {
    let (site, guest, account, _owner) = setup().await?;
    let initial = site.ctx().requests.available_permits();
    let mut head = request("/flip", &guest.headers(), None);
    *head.method_mut() = Method::HEAD;
    let response = site.router.clone().oneshot(head).await.unwrap();
    assert_eq!(response.status(), 200);
    assert!(
        to_bytes(response.into_body(), 1024)
            .await
            .unwrap()
            .is_empty()
    );
    for gzip in [false, true] {
        let response = get(&site, "/flip", &guest, gzip).await;
        let mut body = response.into_body();
        assert!(body.frame().await.unwrap().unwrap().is_data());
        drop(body);
        assert_eq!(site.ctx().requests.available_permits(), initial);
    }
    site.shutdown().await;
    assert_eq!(views(&account), 0);
    Ok(())
}

#[tokio::test]
async fn shutdown_abandons_an_unread_body_without_recording_it() -> Result<()> {
    let (site, guest, account, _owner) = setup().await?;
    let response = get(&site, "/flip/section/buy", &guest, false).await;
    site.shutdown().await;
    to_bytes(response.into_body(), 8 * 1024 * 1024)
        .await
        .unwrap();
    assert_eq!(views(&account), 0);
    Ok(())
}

#[tokio::test]
async fn deleting_a_visitor_releases_an_unread_quote() -> Result<()> {
    let (site, guest, account, owner) = setup().await?;
    let initial = site.ctx().requests.available_permits();
    let response = get(&site, "/flip/section/buy", &guest, true).await;
    assert_eq!(site.ctx().requests.available_permits(), initial - 1);
    assert_eq!(views(&account), 0);
    drop(account);
    let folder = guest.cfg.accounts_dir.as_ref().unwrap();
    let deleted = timeout(
        Duration::from_secs(5),
        site.access("delete", &guest.token, json!({"confirm":"DELETE"})),
    )
    .await
    .expect("deletion must not wait for the browser to read the response");
    assert_eq!(deleted.code, 200);
    assert!(!folder.exists());
    assert_eq!(site.ctx().requests.available_permits(), initial);
    to_bytes(response.into_body(), 8 * 1024 * 1024)
        .await
        .unwrap();
    assert!(!folder.exists());
    assert_eq!(views(&owner), 0);
    site.shutdown().await;
    Ok(())
}

#[tokio::test]
async fn deletion_drains_started_writes_and_rejects_late_recordings_for_only_this_visitor() {
    let site = TestSite::options(|cfg, _| cfg.public_active_accounts = 2).await;
    let guest = site.player("a", false);
    let other = site.player("b", false);
    let lease = |store: &str| site.ctx().lease(store, false).ok().unwrap();
    let pending = Recording::default();
    pending.retain(site.ctx(), lease(&other.store));
    let started = Recording::default();
    started.retain(site.ctx(), lease(&guest.store));
    let writer = started.begin().unwrap();
    let handler = lease(&guest.store);
    let mut retired = handler.entry.retired.subscribe();
    let mut deletion = Box::pin(site.access("delete", &guest.token, json!({"confirm":"DELETE"})));
    tokio::select! {
        _ = &mut deletion => panic!("a running writer must block deletion"),
        result = timeout(Duration::from_secs(5), retired.changed()) => result.unwrap().unwrap(),
    }

    // The handler was admitted before deletion, but has only just returned
    // its headers. The browser may never poll its response body.
    let late = Recording::default();
    late.retain(site.ctx(), handler);
    assert!(late.begin().is_none());
    assert!(pending.begin().is_some());
    assert!(
        timeout(Duration::from_millis(80), &mut deletion)
            .await
            .is_err()
    );
    assert!(db::account_path(&guest.cfg).is_file());
    drop(writer);
    assert_eq!(
        timeout(Duration::from_secs(5), deletion)
            .await
            .unwrap()
            .code,
        200
    );
    assert!(!db::account_path(&guest.cfg).exists());
    assert!(db::account_path(&other.cfg).is_file());
    site.shutdown().await;
}
