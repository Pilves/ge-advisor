//! Loopback-only integration with real gzip decoding, HTTP headers, cancellation
//! and the SQLite writer. No connection is made to an external API.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use ge_store::config::Config;
use ge_store::pulse::Pulse;
use ge_store::{db, market};
use ge_wiki::{Error, WikiClient, clients, ingest};
use serde_json::json;
use tokio::net::TcpListener;

const UA: &str = "ge-advisor recorded-response tests";
const ETAG: &str = r#"W/"fixture-v1""#;

async fn server(app: Router) -> Config {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Config {
        api_base: format!("http://{address}/api/v2/osrs"),
        user_agent: UA.into(),
        ..Config::default()
    }
}

fn gzip(bytes: &'static [u8]) -> Response {
    (
        [
            (header::CONTENT_TYPE, "application/json"),
            (header::CONTENT_ENCODING, "gzip"),
        ],
        bytes,
    )
        .into_response()
}

async fn fixtures(uri: Uri, headers: HeaderMap) -> Response {
    assert_eq!(headers[header::USER_AGENT], UA);
    assert_eq!(headers[header::ACCEPT_ENCODING], "gzip");
    let endpoint = uri.path().strip_prefix("/api/v2/osrs/").unwrap();
    match endpoint {
        "latest" => gzip(include_bytes!("../../../tests/fixtures/api/latest.json.gz")),
        "mapping" if headers.get(header::IF_NONE_MATCH).is_some() => {
            assert_eq!(headers[header::IF_NONE_MATCH], ETAG);
            StatusCode::NOT_MODIFIED.into_response()
        }
        "mapping" => {
            let mut response = gzip(include_bytes!(
                "../../../tests/fixtures/api/mapping.json.gz"
            ));
            response
                .headers_mut()
                .insert(header::ETAG, ETAG.parse().unwrap());
            response
        }
        "timeseries" => {
            assert_eq!(uri.query(), Some("id=2&lookback=7d"));
            gzip(include_bytes!(
                "../../../tests/fixtures/api/timeseries_2_7d.json.gz"
            ))
        }
        "5m" | "1h" => {
            if uri.query().is_none() {
                assert_eq!(endpoint, "5m");
                return gzip(include_bytes!("../../../tests/fixtures/api/5m.json.gz"));
            }
            let ts: i64 = uri
                .query()
                .unwrap()
                .strip_prefix("timestamp=")
                .unwrap()
                .parse()
                .unwrap();
            assert_eq!(ts % if endpoint == "5m" { 300 } else { 3600 }, 0);
            if ts == 1790964000 && endpoint == "1h" {
                return gzip(include_bytes!(
                    "../../../tests/fixtures/api/1h_ts_1790964000.json.gz"
                ));
            }
            // An empty answer exercises both the live retry and settled backfill paths.
            Json(json!({"timestamp":ts,"data":{}})).into_response()
        }
        other => panic!("unexpected endpoint {other}"),
    }
}

#[tokio::test]
async fn shared_client_passes_through_etags_and_spaces_simultaneous_requests() -> ge_wiki::Result<()>
{
    let cfg = server(Router::new().fallback(fixtures)).await;
    let (bulk, charts) = clients(&cfg)?;
    let start = Instant::now();
    let (mapping, chart) = tokio::join!(bulk.mapping(None), charts.timeseries(2, "7d"));
    assert!(start.elapsed() >= Duration::from_secs(2));
    let (rows, tag) = mapping?;
    assert_eq!(rows.unwrap().len(), 4681);
    assert_eq!(tag.as_deref(), Some(ETAG));
    assert_eq!(chart?.1.len(), 168);
    assert_eq!(bulk.mapping(tag.as_deref()).await?, (None, tag));
    assert!(start.elapsed() >= Duration::from_secs(4));
    Ok(())
}

#[tokio::test]
async fn timestamp_parameters_and_payload_validation() -> ge_wiki::Result<()> {
    let cfg = server(Router::new().fallback(fixtures)).await;
    let (bulk, charts) = clients(&cfg)?;
    assert!(charts.timeseries(2, "other").await.is_err());
    assert!(
        bulk.five_min(Some(1794906007))
            .await
            .unwrap_err()
            .to_string()
            .contains("divisible")
    );
    assert!(
        bulk.one_hour(Some(1794907200))
            .await
            .unwrap_err()
            .to_string()
            .contains("divisible")
    );
    assert_eq!(bulk.five_min(None).await?.0, 1794907200);
    assert_eq!(bulk.one_hour(Some(1790964000)).await?.1.len(), 3331);
    let cfg = server(
        Router::new()
            .fallback(|| async { gzip(include_bytes!("../../../tests/fixtures/api/5m.json.gz")) }),
    )
    .await;
    assert!(
        WikiClient::new(&cfg)?
            .five_min(Some(1794906900))
            .await
            .unwrap_err()
            .to_string()
            .contains("requested timestamp 1794906900")
    );
    Ok(())
}

#[test]
fn no_default_library_user_agent_or_shorter_request_interval() {
    for ua in [
        "",
        " ",
        "curl/8.1",
        "java",
        "python-requests/1",
        "bad\nheader",
    ] {
        assert!(
            WikiClient::new(&Config {
                user_agent: ua.into(),
                ..Config::default()
            })
            .is_err()
        );
    }
    for base in [
        "file:///tmp/test",
        "http://guest:secret@localhost/",
        "https://localhost/api?key=secret",
        "http://localhost/api#test",
    ] {
        let Err(error) = WikiClient::new(&Config {
            api_base: base.into(),
            ..Config::default()
        }) else {
            panic!("unsafe API base was accepted")
        };
        assert!(!error.to_string().contains("secret"));
    }
    for interval in [0.0, 1.999, f64::INFINITY, f64::NAN] {
        assert!(
            WikiClient::new(&Config {
                min_request_interval_s: interval,
                ..Config::default()
            })
            .is_err()
        );
    }
}

#[tokio::test]
async fn statuses_invalid_json_and_connection_failures_are_reported() -> ge_wiki::Result<()> {
    let cfg = server(Router::new().fallback(|uri: Uri| async move {
        let status = uri
            .path()
            .split('/')
            .nth(4)
            .unwrap()
            .parse::<StatusCode>()
            .unwrap();
        let body = match status.as_u16() {
            200 => "not JSON".into(),
            400 => r#"{"error":"timestamp must be divisible by 300"}"#.into(),
            403 => ".".into(),
            _ => "x".repeat(220),
        };
        (status, body)
    }))
    .await;
    for status in [200, 304, 400, 403, 404, 429, 500, 503] {
        let base = format!("{}/{status}", cfg.api_base);
        let client = WikiClient::new(&Config {
            api_base: base.clone(),
            ..cfg.clone()
        })?;
        let err = client.latest().await.unwrap_err();
        assert_eq!(err.status(), Some(status));
        assert_eq!(err.url().unwrap(), format!("{base}/latest"));
        assert!(err.body_snippet().unwrap().chars().count() <= 200);
        let message = err.to_string();
        match status {
            200 => assert!(message.contains("invalid JSON")),
            400 => assert!(message.contains("timestamp must be divisible by 300")),
            403 => {
                assert!(message.contains("User-Agent"));
                assert_eq!(err.body_snippet(), Some("."));
            }
            _ => assert!(message.contains(&format!("HTTP {status}"))),
        }
    }
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    let client = WikiClient::new(&Config {
        api_base: base.clone(),
        ..cfg
    })?;
    tokio::spawn(async move {
        drop(listener.accept().await.unwrap());
    });
    let err = client.latest().await.unwrap_err();
    assert!(matches!(err, Error::Transport { .. }));
    assert_eq!(err.url().unwrap(), format!("{base}/latest"));
    Ok(())
}

#[tokio::test]
async fn private_service_owns_one_writer_and_stops_all_loops() -> ge_wiki::Result<()> {
    let mut cfg = server(Router::new().fallback(fixtures)).await;
    let dir = tempfile::tempdir()?;
    cfg.db_path = dir.path().join("market.db");
    cfg.model_epoch = jiff::Timestamp::now().as_second() - 3 * 86400;
    cfg.backfill_5m_days = 1;
    let c = db::connect(&cfg.db_path)?;
    c.pragma_update(None, "application_id", db::MARKET_ID)?;
    db::migrate(&c)?;
    drop(c);

    let pulse = Pulse::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let hook_calls = calls.clone();
    let hook = Arc::new(move |_| {
        hook_calls.fetch_add(1, Ordering::Relaxed);
        Err("startup warmup failure".to_owned())
    });
    let writer = ingest::start(&cfg, pulse.clone(), Some(hook))?;
    assert!(matches!(
        ingest::start(&cfg, pulse.clone(), None),
        Err(Error::Invalid(_))
    ));
    let reader = db::market_connection(&cfg, true)?;
    let ready = || {
        ["latest", "mapping", "1h", "5m", "backfill", "retention"]
            .iter()
            .all(|endpoint| {
                market::get_poll_state(&reader, endpoint)
                    .unwrap()
                    .is_some_and(|s| s.last_ok_at.is_some())
            })
    };
    tokio::time::timeout(Duration::from_secs(24), async {
        while !ready() {
            assert!(!writer.is_finished());
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("all six ingest tasks should complete at least one poll");
    writer.shutdown().await?;
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(pulse.arrivals("latest", 0.0).len(), 1);
    let saved: (i64, i64, i64) = reader.query_row(
        "SELECT (SELECT count(*) FROM latest), (SELECT count(*) FROM items),
         (SELECT count(*) FROM fetch_log WHERE n_items=0)",
        [],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )?;
    assert_eq!((saved.0, saved.1), (4558, 4681));
    assert!(saved.2 >= 1);
    assert_eq!(
        market::get_poll_state(&reader, "mapping")?
            .unwrap()
            .etag
            .as_deref(),
        Some(ETAG)
    );
    // The persistent lock file must not prevent a clean restart.
    ingest::start(&cfg, pulse, None)?.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn loopback_sees_serial_requests_and_failure_does_not_reset_spacing() -> ge_wiki::Result<()> {
    use tokio::sync::{Notify, mpsc};
    let (tx, mut requests) = mpsc::unbounded_channel();
    let release = Arc::new(Notify::new());
    let gate = release.clone();
    let cfg = server(Router::new().fallback(move |uri: Uri, headers: HeaderMap| {
        let gate = gate.clone();
        tx.send((
            uri.path().rsplit('/').next().unwrap().to_owned(),
            Instant::now(),
        ))
        .unwrap();
        async move {
            if uri.path().ends_with("/latest") {
                gate.notified().await;
            }
            if uri.path().ends_with("/mapping") {
                return StatusCode::SERVICE_UNAVAILABLE.into_response();
            }
            fixtures(uri, headers).await
        }
    }))
    .await;
    let (bulk, charts) = clients(&cfg)?;
    let first = bulk.clone();
    let latest = tokio::spawn(async move { first.latest().await });
    let (name, start) = tokio::time::timeout(Duration::from_secs(8), requests.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(name, "latest");
    let queued =
        tokio::spawn(
            async move { tokio::join!(biased; bulk.mapping(None), charts.timeseries(2,"7d")) },
        );
    // The nominal minimum interval has elapsed, but the first response
    // remains outstanding. The client must not overlap it.
    assert!(
        tokio::time::timeout(Duration::from_millis(2150), requests.recv())
            .await
            .is_err()
    );
    let released = Instant::now();
    release.notify_one();
    let (name, second) = tokio::time::timeout(Duration::from_secs(8), requests.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(name, "mapping");
    let (name, third) = tokio::time::timeout(Duration::from_secs(8), requests.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(name, "timeseries");
    assert!(second.duration_since(start) >= Duration::from_secs(2));
    // 'released' is a lower bound for the second request's actual launch.
    assert!(third.duration_since(released) >= Duration::from_secs(2));
    eprintln!(
        "loopback arrival intervals: {:?}, {:?}",
        second - start,
        third - second
    );
    assert_eq!(latest.await.unwrap()?.len(), 4558);
    let (mapping, chart) = queued.await.unwrap();
    assert_eq!(mapping.unwrap_err().status(), Some(503));
    assert_eq!(chart?.1.len(), 168);
    Ok(())
}

#[tokio::test]
async fn shutdown_cancels_pending_http_and_drains_a_running_callback() -> ge_wiki::Result<()> {
    use tokio::{sync::Notify, time::timeout};
    let arrived = Arc::new(Notify::new());
    let seen = arrived.clone();
    let mut cfg = server(Router::new().fallback(move || {
        let seen = seen.clone();
        async move {
            seen.notify_one();
            std::future::pending::<StatusCode>().await
        }
    }))
    .await;
    let folder = tempfile::tempdir()?;
    cfg.db_path = folder.path().join("market.db");
    cfg.model_epoch = jiff::Timestamp::now().as_second() - 3 * 3600;
    db::initialize_storage(&cfg)?;
    let linked = folder.path().join("linked.db");
    std::fs::hard_link(&cfg.db_path, &linked)?;
    assert!(matches!(
        ingest::start(&cfg, Pulse::default(), None),
        Err(Error::Invalid(_))
    ));
    std::fs::remove_file(linked)?;

    let started = Arc::new(Notify::new());
    let warming = started.clone();
    let (send, release) = std::sync::mpsc::channel();
    let gate = std::sync::Mutex::new(release);
    let hook = Arc::new(move |_| {
        warming.notify_one();
        gate.lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(8))
            .map_err(|e| e.to_string())
    });
    let ing = ingest::start(&cfg, Pulse::default(), Some(hook))?;
    let mut alias = cfg.clone();
    alias.db_path = folder.path().join("alias.db");
    std::os::unix::fs::symlink(&cfg.db_path, &alias.db_path)?;
    assert!(matches!(
        ingest::start(&alias, Pulse::default(), None),
        Err(Error::Invalid(_))
    ));
    timeout(Duration::from_secs(5), started.notified())
        .await
        .unwrap();
    timeout(Duration::from_secs(5), arrived.notified())
        .await
        .unwrap();
    let mut stop = Box::pin(ing.shutdown());
    assert!(
        timeout(Duration::from_millis(100), &mut stop)
            .await
            .is_err()
    );
    send.send(()).unwrap();
    timeout(Duration::from_secs(3), stop).await.unwrap()?;
    let reader = db::market_connection(&cfg, true)?;
    assert!(market::get_poll_state(&reader, "latest")?.is_none());
    Ok(())
}
