use super::*;
use crate::Period::{FiveMin, OneHour};
use crate::schedule::*;
use flate2::read::GzDecoder;

const T: i64 = 1_794_907_200;
const C: i64 = T + 300;
const H: i64 = 1_794_906_000;

fn tasks() -> Tasks {
    let conn = db::connect(":memory:").unwrap();
    conn.pragma_update(None, "application_id", db::MARKET_ID)
        .unwrap();
    db::migrate(&conn).unwrap();
    let cfg = Config {
        api_base: "http://127.0.0.1:0".into(),
        ..Config::default()
    };
    Tasks {
        conn,
        client: WikiClient::new(&cfg).unwrap(),
        cfg,
        pulse: Pulse::default(),
        after_hourly: None,
        warm: Arc::new(Mutex::new(())),
        live_requests: RefCell::default(),
        pruned_before: Cell::new(None),
    }
}

fn recorded() -> Vec<BucketRow> {
    let gz = include_bytes!("../../../../tests/fixtures/api/5m.json.gz");
    let payload = serde_json::from_reader(GzDecoder::new(gz.as_slice())).unwrap();
    crate::parse_bucket(&payload, Some(T)).unwrap().1
}

#[test]
fn bucket_timing_uses_close_delay_settlement_and_remaining_repolls() {
    let mut cfg = Config::default();
    for (time, rounded) in [(0.0, T), (299.9, T), (300.0, T + 300), (-0.1, T - 300)] {
        assert_eq!(align_down(T as f64 + time, 300), rounded);
    }
    assert_eq!(first_fetch_at(FiveMin, T, &cfg), (C + 15) as f64);
    assert_eq!(first_fetch_at(OneHour, H, &cfg), (H + 3630) as f64);
    for (offset, has_data, suspect, next) in [
        (15, false, false, Some(30)),
        (1799, false, false, Some(1814)),
        (1800, false, false, None),
        (5000, false, false, None),
        (15, true, false, None),
        (30, true, true, Some(4200)),
        (4200, true, true, None),
    ] {
        assert_eq!(
            next_fetch_at(FiveMin, T, (C + offset) as f64, has_data, suspect, &cfg),
            next.map(|x| (C + x) as f64),
        );
    }
    assert_eq!(live_window_start(FiveMin, (C + 4499) as f64, &cfg), T);
    assert_eq!(live_window_start(FiveMin, (C + 4500) as f64, &cfg), T + 300);
    cfg.repoll_offsets_s = vec![7300, 300, 4200];
    assert_eq!(
        next_fetch_at(FiveMin, T, (C + 15) as f64, true, true, &cfg),
        Some((C + 300) as f64)
    );
    assert_eq!(
        next_fetch_at(FiveMin, T, (C + 300) as f64, true, true, &cfg),
        Some((C + 4200) as f64)
    );
    cfg.repoll_offsets_s.clear();
    assert_eq!(
        next_fetch_at(FiveMin, T, (C + 15) as f64, true, true, &cfg),
        None
    );
    assert_eq!(live_window_start(FiveMin, (C + 2100) as f64, &cfg), C);
    assert_eq!(
        [1, 2, 3, 4, 5, 6, 500].map(backoff_s),
        [15., 30., 60., 120., 240., 300., 300.]
    );
}

#[test]
fn gaps_prefer_newer_hours_and_live_never_duplicates_backfill() {
    let mut cfg = Config {
        backfill_5m_days: 1,
        backfill_1h_start: Some(H - 48 * 3600),
        ..Config::default()
    };
    for now in [T, T + 1, T + 299, C, C + 15, C + 4321, H + 7 * 3600 + 17] {
        let now = now as f64;
        let work = backfill_work(now, &BTreeMap::new(), &cfg);
        for p in [OneHour, FiveMin] {
            let step = p.seconds();
            let live = initial_schedule(p, now, &BTreeMap::new(), &BTreeSet::new(), &cfg);
            let earlier = work
                .iter()
                .filter(|(period, _)| *period == p)
                .map(|(_, ts)| *ts)
                .rev();
            assert!(
                earlier
                    .chain(live.into_keys())
                    .eq((backfill_start(p, now, &cfg)..=align_down(now, step))
                        .step_by(step as usize))
            );
        }
        let mut done = BTreeMap::<_, BTreeSet<_>>::new();
        let gaps = [work[2], work[3], work[work.len() - 2]];
        for (p, ts) in work {
            if !gaps.contains(&(p, ts)) {
                done.entry(p).or_default().insert(ts);
            }
        }
        assert_eq!(backfill_work(now, &done, &cfg), gaps);
        assert!(gaps[0].0 == OneHour && gaps[0].1 > gaps[1].1 && gaps[2].0 == FiveMin);
    }
    cfg.backfill_1h_start = Some(cfg.model_epoch - 86400);
    assert_eq!(backfill_start(OneHour, H as f64, &cfg), cfg.model_epoch);
    assert_eq!(
        backfill_start(FiveMin, cfg.model_epoch as f64 + 300.0, &cfg),
        cfg.model_epoch
    );
}

#[test]
fn isolated_backoff_keeps_new_buckets_on_time_until_handoff() {
    let cfg = Config::default();
    let mut at = (C - 1) as f64;
    let done = (live_window_start(FiveMin, at, &cfg)..T)
        .step_by(300)
        .map(|ts| (ts, 1500))
        .collect();
    let mut live = Live::new(FiveMin, at, &done, &BTreeSet::new(), &cfg);
    let mut attempts = Vec::new();
    let mut newer = Vec::new();
    for _ in 0..500 {
        match live.next(at, &cfg) {
            Action::Sleep(s) => at += s,
            Action::Fetch(T, mut entry) => {
                attempts.push(at as i64 - C);
                entry.failures += 1;
                entry.at = at + backoff_s(entry.failures);
                live.retry(T, entry);
            }
            Action::Fetch(ts, _) => {
                assert_eq!(at, first_fetch_at(FiveMin, ts, &cfg));
                newer.push(ts);
            }
            Action::Retire(ts, entry) => {
                assert_eq!(ts, T);
                assert!(!entry.has_data);
                assert_eq!(entry.failures as usize, attempts.len());
                assert_eq!(&attempts[..6], &[15, 30, 60, 120, 240, 480]);
                assert!(attempts.iter().all(|&offset| offset < 4500));
                assert_eq!(&newer[..2], &[T + 300, T + 600]);
                assert!(backfill_work(at, &BTreeMap::new(), &cfg).contains(&(FiveMin, T)));
                return;
            }
        }
    }
    panic!("failed bucket was never handed to backfill");
}

#[test]
fn partial_bucket_survives_restart_and_a_later_empty_copy() -> Result<()> {
    let ing = tasks();
    let rows = recorded();
    for i in 1..=12 {
        market::record_fetch(&ing.conn, "5m", T - i * 300, T, 200, rows.len() as i64, 0)?;
    }
    let mut entry = Pending {
        at: (C + 15) as f64,
        has_data: false,
        failures: 0,
    };
    let save = |rows: &[BucketRow], entry: &mut Pending, offset| {
        ing.store_live(FiveMin, T, rows, entry, (C + offset) as f64, Instant::now())
    };
    assert_eq!(save(&[], &mut entry, 15)?, Some((C + 30) as f64));
    assert!(!entry.has_data);
    let repoll = (C + 4200) as f64;
    assert_eq!(save(&rows[..426], &mut entry, 30)?, Some(repoll));
    assert!(entry.has_data);
    let mut restarted = ing.live(FiveMin, (C + 60) as f64)?;
    // The restart also sees any missing older buckets. Complete those first.
    let mut at = (C + 60) as f64;
    for _ in 0..100 {
        match restarted.next(at, &ing.cfg) {
            Action::Fetch(T, pending) => {
                assert_eq!(at, repoll);
                assert!(pending.has_data);
                entry = pending;
                break;
            }
            Action::Sleep(delay) => at += delay,
            Action::Fetch(_, pending) => assert!(!pending.has_data),
            Action::Retire(_, _) => panic!("unexpected handoff"),
        }
    }
    assert_eq!(at, repoll);
    assert_eq!(save(&[], &mut entry, 4200)?, None);
    let fetch = || {
        ing.conn.query_row(
            "SELECT fetched_at,n_items,revised FROM fetch_log WHERE endpoint='5m' AND ts=?",
            [T],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                ))
            },
        )
    };
    assert_eq!(fetch()?, (C + 30, 426, 0));
    assert_eq!(save(&rows, &mut entry, 4200)?, None);
    assert_eq!(fetch()?, (C + 4200, 1486, 1060));
    assert_eq!(ing.pulse.arrivals("5m", 0.0), [(repoll, true)]);
    assert!(quality::suspect_buckets(&ing.conn, "5m", T, C, 0.5)?.is_empty());
    Ok(())
}

#[test]
fn failed_observation_cannot_publish_or_mark_prices_as_seen() -> Result<()> {
    let ing = tasks();
    ing.conn.execute_batch(
        "CREATE TRIGGER fail BEFORE INSERT ON fetch_log
        BEGIN SELECT RAISE(ABORT, 'evidence failed'); END;",
    )?;
    let at = (C + 15) as f64;
    let mut entry = Pending {
        at,
        has_data: false,
        failures: 0,
    };
    let err = ing
        .store_live(FiveMin, T, &recorded(), &mut entry, at, Instant::now())
        .unwrap_err();
    assert!(!entry.has_data);
    assert!(ing.pulse.arrivals("5m", 0.0).is_empty());
    assert_eq!(
        ing.conn
            .query_row("SELECT count(*) FROM bucket_5m", [], |r| r.get::<_, i64>(0))?,
        0
    );
    assert_eq!(ing.on_error("5m", &err, 2), 30.0);
    let state = market::get_poll_state(&ing.conn, "5m")?.unwrap();
    assert!(state.last_ok_at.is_none());
    assert!(state.last_error.unwrap().contains("evidence failed"));
    assert!(
        ing.pulse
            .last_error("5m")
            .unwrap()
            .1
            .contains("evidence failed")
    );
    Ok(())
}

/// Keep a real loopback response pending across a scheduler or retention boundary.
async fn delayed(ing: &mut Tasks, ts: i64) -> (Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>) {
    use axum::{Json, Router};
    use tokio::{net::TcpListener, sync::Notify};
    let arrived = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    ing.cfg.api_base = format!("http://{}", listener.local_addr().unwrap());
    ing.client = WikiClient::new(&ing.cfg).unwrap();
    let seen = arrived.clone();
    let gate = release.clone();
    let router = Router::new().fallback(move || {
        let seen = seen.clone();
        let gate = gate.clone();
        async move {
            seen.notify_one();
            gate.notified().await;
            Json(serde_json::json!({"timestamp":ts, "data":{"1":{
                "avgHighPrice":110.0,"highPriceVolume":5,"avgLowPrice":98.0,"lowPriceVolume":3
            }}}))
        }
    });
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    (arrived, release)
}

#[tokio::test]
async fn rescan_excludes_a_live_fetch_that_crosses_the_ownership_boundary() -> Result<()> {
    let mut ing = tasks();
    let at = (C + 4500) as f64;
    let key = (FiveMin, T);
    let (arrived, release) = delayed(&mut ing, T).await;
    assert!(ing.gaps(at)?.contains(&key));
    let mut entry = Pending {
        at: at - 1.0,
        has_data: false,
        failures: 0,
    };
    let (result, ()) = tokio::join!(ing.fetch_live(FiveMin, T, &mut entry), async {
        tokio::time::timeout(Duration::from_secs(5), arrived.notified())
            .await
            .unwrap();
        assert!(!ing.gaps(at).unwrap().contains(&key));
        release.notify_one();
    });
    assert!(result?.is_none());
    assert!(entry.has_data);
    assert!(ing.live_requests.borrow().is_empty());
    assert!(!ing.gaps(at)?.contains(&key));
    Ok(())
}

#[tokio::test]
async fn a_slow_backfill_response_cannot_resurrect_a_pruned_bucket() -> Result<()> {
    let mut ing = tasks();
    ing.cfg.retention_5m_days = 7;
    let (arrived, release) = delayed(&mut ing, T).await;
    let (result, ()) = tokio::join!(ing.fetch_backfill(FiveMin, T), async {
        tokio::time::timeout(Duration::from_secs(5), arrived.notified())
            .await
            .unwrap();
        ing.prune(C + 7 * 86400).unwrap();
        release.notify_one();
    });
    result?;
    assert_eq!(ing.pruned_before.get(), Some(C));
    // Older entries remaining on the same queued pass also need no request.
    ing.fetch_backfill(FiveMin, T - 300).await?;
    assert_eq!(
        ing.conn
            .query_row("SELECT count(*) FROM fetch_log", [], |r| r.get::<_, i64>(0))?,
        0
    );
    assert_eq!(
        ing.conn
            .query_row("SELECT count(*) FROM bucket_5m", [], |r| r.get::<_, i64>(0))?,
        0
    );
    Ok(())
}

#[tokio::test]
async fn a_poll_state_retry_keeps_already_committed_coverage_and_revisions() -> Result<()> {
    let ing = tasks();
    let rows = recorded();
    market::upsert_buckets(&ing.conn, "5m", T, &rows[..2], Some(C), false)?;
    market::upsert_buckets(&ing.conn, "5m", T, &rows[..3], Some(C + 45), true)?;
    market::set_poll_state(&ing.conn, "backfill", None, Some("interrupted"), None)?;
    // The test client has no listener. Any redundant HTTP request fails.
    ing.fetch_backfill(FiveMin, T).await?;
    let saved = market::get_poll_state(&ing.conn, "backfill")?.unwrap();
    assert_eq!(saved.last_ok_at, Some(C + 45));
    assert_eq!(saved.last_error, None);
    let observed: (i64, i64, i64) = ing.conn.query_row(
        "SELECT fetched_at,n_items,revised FROM fetch_log WHERE endpoint='5m' AND ts=?",
        [T],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )?;
    assert_eq!(observed, (C + 45, 3, 1));
    Ok(())
}

#[tokio::test]
async fn startup_and_hourly_cache_work_never_overlap() -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut ing = tasks();
    let busy = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let entered = calls.clone();
    let active = busy.clone();
    ing.after_hourly = Some(Arc::new(move |_| {
        entered.fetch_add(1, Ordering::Relaxed);
        if active.fetch_add(1, Ordering::SeqCst) != 0 {
            return Err("overlap".to_owned());
        }
        std::thread::sleep(Duration::from_millis(50));
        active.fetch_sub(1, Ordering::SeqCst);
        Err("warmup failed".to_owned())
    }));
    let (arrived, release) = delayed(&mut ing, H).await;
    let mut entry = Pending {
        at: H as f64,
        has_data: false,
        failures: 0,
    };
    let ((), result, ()) =
        tokio::join!(ing.warm(), ing.fetch_live(OneHour, H, &mut entry), async {
            tokio::time::timeout(Duration::from_secs(5), arrived.notified())
                .await
                .unwrap();
            release.notify_one();
        });
    result?;
    assert!(entry.has_data);
    assert_eq!(busy.load(Ordering::SeqCst), 0);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert!(
        market::get_poll_state(&ing.conn, "1h")?
            .unwrap()
            .last_error
            .is_none()
    );
    Ok(())
}

#[test]
fn returning_after_a_long_sleep_only_enqueues_the_current_live_window() {
    let cfg = Config::default();
    let mut live = Live::new(FiveMin, T as f64, &BTreeMap::new(), &BTreeSet::new(), &cfg);
    let at = (T + 30 * 86400) as f64;
    let mut retired = 0;
    loop {
        match live.next(at, &cfg) {
            Action::Retire(ts, _) => {
                // Only entries already pending before sleep should retire.
                assert!(ts <= T);
                retired += 1;
            }
            Action::Fetch(ts, _) => {
                assert!(retired > 0);
                assert_eq!(ts, live_window_start(FiveMin, at, &cfg));
                break;
            }
            Action::Sleep(_) => panic!("a closed bucket should be due"),
        }
    }
}

#[tokio::test]
async fn server_observes_unexpected_writer_exit_and_panic_without_polling() {
    for fail in [false, true] {
        let (cancel, stopped) = oneshot::channel();
        let (exit, triggered) = std::sync::mpsc::channel();
        let worker = thread::spawn(move || {
            let _guard = stopped;
            triggered.recv().unwrap();
            assert!(!fail, "simulated writer panic");
        });
        let mut ingest = Ingest {
            cancel,
            worker,
            charts: clients(&Config::default()).unwrap().1,
            warm: Arc::new(Mutex::new(())),
        };
        // Dropping the server's wait must not shut down a healthy writer.
        assert!(
            tokio::time::timeout(Duration::from_millis(5), ingest.stopped())
                .await
                .is_err()
        );
        assert!(!ingest.is_finished());
        exit.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(3), ingest.stopped())
            .await
            .expect("server did not wake when writer exited");
        assert_eq!(ingest.shutdown().await.is_err(), fail);
    }
}
