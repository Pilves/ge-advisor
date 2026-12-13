//! Version tracking uses real split files. Gates, rather than elapsed CPU
//! time, determine which transaction is open at each commit.
use super::*;
use serde_json::json;
use std::sync::{
    atomic::{AtomicI64, AtomicUsize, Ordering},
    mpsc,
};
use tempfile::TempDir;

const T: i64 = 1_794_916_813;
const WAIT: Duration = Duration::from_secs(10);
fn setup() -> Result<(TempDir, Config)> {
    let dir = tempfile::tempdir()?;
    let cfg = Config {
        db_path: dir.path().join("market.db"),
        ..Config::default()
    };
    db::initialize_storage(&cfg)?;
    Ok((dir, cfg))
}
fn render(
    cfg: &Config,
    _: &Pulse,
    q: &PlanQuery,
    names: &[Name],
    now: i64,
    publish: &mut dyn FnMut(Event),
) -> Result<()> {
    let c = db::account_connection(cfg)?;
    let tx = c.unchecked_transaction()?;
    let count = |sql| tx.query_row(sql, [], |r| r.get::<_, i64>(0));
    let context = json!([
        q.budget,
        count("SELECT count(*) FROM settings")?,
        count("SELECT count(*) FROM items")?,
        now
    ]);
    publish(Event::Expires(now + 5));
    for &n in names {
        publish(Event::Part(
            n,
            Part {
                context: context.clone(),
                computed_at: now,
                ..Part::default()
            },
        ));
    }
    tx.commit()?;
    Ok(())
}
fn stored(cfg: &Config, key: &str) -> Result<()> {
    db::account_connection(cfg)?.execute("INSERT INTO settings VALUES(?, '1')", [key])?;
    Ok(())
}
fn clock(at: &Arc<AtomicI64>) -> Clock {
    let at = at.clone();
    Arc::new(move || at.load(Ordering::SeqCst) as f64)
}
fn query(s: &str) -> PlanQuery {
    PlanQuery {
        budget: Some(s.into()),
        ..PlanQuery::default()
    }
}

#[tokio::test]
async fn public_activation_primes_the_default_page_once_and_lets_it_go_cold() -> Result<()> {
    let (_dir, cfg) = setup()?;
    let (rendered, mut done) = tokio::sync::mpsc::unbounded_channel();
    let cache = Cache::new(
        cfg,
        Pulse::default(),
        Arc::new(|| T as f64),
        true,
        move |cfg, pulse, q, names, now, publish| {
            render(cfg, pulse, q, names, now, publish)?;
            rendered.send((q.clone(), names.to_vec())).unwrap();
            Ok(())
        },
    );
    let q = PlanQuery::default();
    cache.start();
    cache.start();
    let (query, parts) = timeout(WAIT, done.recv()).await.unwrap().unwrap();
    assert_eq!(query, q);
    assert_eq!(parts, DEFAULT_PAGE);
    assert!(cache.get(&q, &DEFAULT_PAGE, T, None).await?.fresh);
    {
        let mut queue = cache.shared.queue();
        assert_eq!(queue.seq, 1);
        let slot = queue.slots.get_mut(&q).unwrap();
        assert!(!slot.always);
        let idle = Instant::now() - cache.shared.policy.hot - Duration::from_secs(1);
        slot.hot.values_mut().for_each(|at| *at = idle);
        let changed = Versions {
            all: 1,
            content: 1,
            repeat: None,
        };
        queue.refresh(changed, T + 6, cache.shared.policy);
        assert!(
            queue.jobs.is_empty(),
            "inactive accounts must not keep refreshing"
        );
    }
    cache.stop().await;
    assert!(done.try_recv().is_err());
    Ok(())
}

#[tokio::test]
async fn isolated_queries_follow_both_files_expiry_and_shutdown() -> Result<()> {
    let (_dir, cfg) = setup()?;
    let now = Arc::new(AtomicI64::new(T));
    let c = Cache::new(cfg.clone(), Pulse::default(), clock(&now), true, render);
    let q = PlanQuery::default();
    let get = |at| c.get(&q, &["buy"], at, Some(WAIT));
    let a = get(T).await?;
    assert_ne!(
        a.generation,
        get(T).await?.generation,
        "no cache before start"
    );
    c.start();
    let first = get(T).await?;
    assert!(first.fresh);
    assert_eq!(first.parts["buy"].context, json!([null, 0, 0, T]));
    assert_eq!(first.generation, get(T).await?.generation);
    let b = c.get(&query("20m"), &["buy"], T, None).await?;
    assert_eq!(b.parts["buy"].context, json!(["20m", 0, 0, T]));
    stored(&cfg, "one")?;
    let updated = get(T).await?;
    assert!(updated.fresh);
    assert_eq!(updated.parts["buy"].context, json!([null, 1, 0, T]));
    db::market_connection(&cfg,false)?.execute_batch("INSERT INTO items(item_id,name,members,buy_limit,updated_at) VALUES (1,'One',0,10,1794916813)")?;
    let after = get(T).await?;
    assert_eq!(after.parts["buy"].context, json!([null, 1, 1, T]));
    assert_eq!(get(T + 4).await?.generation, after.generation);
    now.store(T + 5, Ordering::SeqCst);
    assert_eq!(get(T + 5).await?.computed_at, T + 5);
    c.stop().await;
    assert!(get(T + 5).await.is_err());
    Ok(())
}

#[tokio::test]
async fn a_commit_mid_read_rejects_the_inflight_version_even_for_a_waiting_page() -> Result<()> {
    let (_dir, cfg) = setup()?;
    let (release, allow) = mpsc::channel();
    let allow = Mutex::new(allow);
    let (paused, mut ready) = tokio::sync::mpsc::unbounded_channel();
    let index = AtomicUsize::new(0);
    let c = Cache::new(
        cfg.clone(),
        Pulse::default(),
        Arc::new(|| T as f64),
        true,
        move |cfg, pulse, q, names, now, publish| {
            let block = index.fetch_add(1, Ordering::SeqCst) == 1;
            render(cfg, pulse, q, names, now, &mut |event| {
                if block && matches!(&event, Event::Part("buy", _)) {
                    paused.send(()).unwrap();
                    allow.lock().unwrap().recv_timeout(WAIT).unwrap();
                }
                publish(event);
            })
        },
    );
    let q = PlanQuery::default();
    c.start();
    let first = c.get(&q, &["strip", "buy"], T, None).await?;
    stored(&cfg, "one")?;
    let waiter = c.get(&q, &["strip", "buy"], T, Some(WAIT));
    let change = async {
        timeout(WAIT, ready.recv()).await.unwrap().unwrap();
        let strip = c.get(&q, &["strip"], T, None).await?;
        assert!(strip.fresh);
        assert_eq!(strip.parts["strip"].context[1], 1);
        stored(&cfg, "two")?;
        let stale = c
            .get(&q, &["strip", "buy"], T, Some(Duration::ZERO))
            .await?;
        assert!(!stale.fresh);
        assert_eq!(stale.generation, first.generation);
        assert_eq!(stale.parts["strip"].context[1], 0);
        assert_eq!(stale.parts["buy"].context[1], 0);
        release.send(()).unwrap();
        Ok::<_, Error>(())
    };
    let (got, changed) = tokio::join!(waiter, change);
    changed?;
    let got = got?;
    assert!(got.fresh);
    assert_eq!(got.parts["buy"].context[1], 2);
    assert_eq!(got.parts["strip"].context, got.parts["buy"].context);
    c.stop().await;
    Ok(())
}

#[tokio::test]
async fn queued_preload_uses_the_start_time_and_serves_an_open_request() -> Result<()> {
    let (_dir, cfg) = setup()?;
    let at = Arc::new(AtomicI64::new(T));
    let (release, allow) = mpsc::channel();
    let allow = Mutex::new(allow);
    let (paused, mut ready) = tokio::sync::mpsc::unbounded_channel();
    let c = Cache::new(
        cfg,
        Pulse::default(),
        clock(&at),
        true,
        move |cfg, pulse, q, names, now, publish| {
            if q.budget.as_deref() == Some("2m") {
                paused.send(()).unwrap();
                allow.lock().unwrap().recv_timeout(WAIT).unwrap();
            }
            render(cfg, pulse, q, names, now, publish)
        },
    );
    c.start();
    c.preload(&query("2m"), &["buy"], T).await?;
    timeout(WAIT, ready.recv()).await.unwrap().unwrap();
    let q = query("3m");
    c.preload(&q, &["overnight"], T).await?;
    let seq = c.shared.queue().seq;
    at.store(T + 7, Ordering::SeqCst);
    release.send(()).unwrap();
    let got = c.get(&q, &["overnight"], T, Some(WAIT)).await?;
    assert!(got.fresh);
    assert_eq!((got.generation, got.computed_at), (seq, T));
    assert_eq!(got.parts["overnight"].computed_at, T + 7);
    c.stop().await;
    Ok(())
}

#[tokio::test]
async fn no_cached_rows_escape_after_a_missing_or_replaced_file() -> Result<()> {
    for market in [false, true] {
        let (_dir, cfg) = setup()?;
        let path = if market {
            cfg.db_path.clone()
        } else {
            db::account_path(&cfg)
        };
        let c = Cache::new(cfg, Pulse::default(), Arc::new(|| T as f64), true, render);
        let q = query("9m");
        c.start();
        let get = || c.get(&q, &["sell"], T, Some(Duration::ZERO));
        assert!(get().await?.fresh);
        let moved = path.with_extension("moved");
        std::fs::rename(&path, &moved)?;
        assert!(matches!(get().await, Err(Error::StoreChanged(_))));
        std::fs::copy(&moved, &path)?;
        assert!(matches!(get().await, Err(Error::StoreChanged(_))));
        c.stop().await;
    }
    Ok(())
}
#[tokio::test]
async fn transient_failure_reports_the_http_error_and_recovers_on_demand() -> Result<()> {
    let (_dir, cfg) = setup()?;
    let n = AtomicUsize::new(0);
    let c = Cache::new(
        cfg,
        Pulse::default(),
        Arc::new(|| T as f64),
        true,
        move |cfg, pulse, q, names, now, publish| {
            if q.budget.is_some() && n.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err(Error::http(409, "changed"));
            }
            render(cfg, pulse, q, names, now, publish)
        },
    );
    c.start();
    let q = query("3m");
    let get = || c.get(&q, &["buy"], T, Some(WAIT));
    assert!(
        matches!(get().await,Err(Error::Http{status,message}) if status==409 && message=="changed")
    );
    assert!(get().await?.fresh);
    c.stop().await;
    Ok(())
}
#[test]
fn speculative_work_is_bounded_even_when_visitors_vary_the_query() {
    let mut queue = Queue::default();
    let policy = Policy::new(false);
    let version = Versions::default();
    let default = PlanQuery::default();
    queue.touch(&default, &DEFAULT_PAGE, policy);
    let asked = queue.target(&query("1"), &["overnight"], version, T, policy);
    for n in 2..200 {
        queue.target(&query(&n.to_string()), &["overnight"], version, T, policy);
    }
    assert!(queue.slots.contains_key(&default));
    assert_eq!(queue.slots.len(), MAX_KEYS);
    assert_eq!(queue.jobs.len(), MAX_KEYS);
    assert_eq!(queue.jobs[0].seq, asked.seq);
    queue.refresh(version, T, policy);
    assert_eq!(queue.jobs.back().unwrap().names, DEFAULT_PAGE);
}
#[test]
fn repeated_heartbeat_is_not_a_background_refresh_but_content_is() {
    let mut q = Queue::default();
    let policy = Policy::new(true);
    let key = PlanQuery::default();
    let v = Versions::default();
    let first = q.target(&key, &["buy"], v, T, policy);
    first.output().version = Some(v.all);
    first.output().done = true;
    q.jobs.clear();
    let repeat = Versions {
        all: 1,
        content: 0,
        repeat: Some(Instant::now()),
    };
    q.refresh(repeat, T, policy);
    assert!(q.jobs.is_empty());
    let market = Versions {
        all: 2,
        content: 1,
        repeat: repeat.repeat,
    };
    q.refresh(market, T, policy);
    assert_eq!(q.jobs.len(), 1);
    let next = q.jobs[0].clone();
    assert_eq!(q.target(&key, &["buy"], market, T, policy).seq, next.seq);
    q.cutoff = q.seq;
    assert_ne!(q.target(&key, &["buy"], market, T, policy).seq, next.seq);
}

#[tokio::test]
async fn external_ignore_edits_withdraw_previous_buys_and_wake_the_private_stream() -> Result<()> {
    for public in [false, true] {
        let (_dir, cfg) = setup()?;
        let pulse = Pulse::default();
        let mut sub = pulse.subscribe();
        let c = Cache::new(
            cfg.clone(),
            pulse.clone(),
            Arc::new(|| T as f64),
            public,
            render,
        );
        c.start();
        let q = query("2m");
        let get = || c.get(&q, &["buy"], T, Some(Duration::ZERO));
        let before = get().await?;
        assert_eq!(before.parts["buy"].context[1], 0);
        // The owner's other service has a different in-process cache and pulse.
        let other = db::account_connection(&cfg)?;
        ge_store::ignore_list::add(&other, 4151, T)?;
        let ignored = get().await?;
        assert!(
            ignored.fresh,
            "a prior plan can still contain the ignored item"
        );
        assert_eq!(ignored.parts["buy"].context[1], 1);
        assert!(c.shared.queue().cutoff >= before.generation);
        if !public {
            assert_eq!(pulse.take(&mut sub), BTreeSet::from(["ignored"]));
        }
        ge_store::ignore_list::remove(&other, 4151)?;
        let restored = get().await?;
        assert!(restored.fresh);
        assert_eq!(restored.parts["buy"].context[1], 0);
        if !public {
            assert_eq!(pulse.take(&mut sub), BTreeSet::from(["ignored"]));
        }
        c.stop().await;
    }
    Ok(())
}
