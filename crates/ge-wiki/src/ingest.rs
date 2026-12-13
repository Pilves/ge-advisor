//! Private-service ingest. All six loops run on one dedicated thread with one
//! SQLite writer. Tokio polls the loops cooperatively while HTTP and timers wait.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use ge_store::config::Config;
use ge_store::pulse::Pulse;
use ge_store::{db, market, quality};
use rusqlite::{Connection, OptionalExtension, params};
use tokio::sync::{Mutex, oneshot};
use tracing::{debug, error, info, warn};

use crate::schedule::{self, Action, Live, Pending};
use crate::{BucketRow, ChartClient, Error, Period, Result, WikiClient, clients};

const RETENTION_EVERY_S: i64 = 86400;
const BACKFILL_MAX_TRIES: u32 = 5;

pub type AfterHourly = Arc<dyn Fn(i64) -> std::result::Result<(), String> + Send + Sync>;

/// Keep this handle alive for the lifetime of the private service. Dropping the
/// sender cancels outstanding requests. shutdown also waits for the writer to exit.
pub struct Ingest {
    cancel: oneshot::Sender<()>,
    worker: thread::JoinHandle<()>,
    charts: ChartClient,
    warm: Arc<Mutex<()>>,
}

impl Ingest {
    pub fn chart_client(&self) -> ChartClient {
        self.charts.clone()
    }

    pub fn is_finished(&self) -> bool {
        self.worker.is_finished()
    }

    /// Wake the private server if the writer exits on its own, including a panic.
    /// Dropping this wait leaves the cancellation signal and writer intact.
    pub async fn stopped(&mut self) {
        self.cancel.closed().await;
    }

    pub async fn shutdown(self) -> Result<()> {
        let _ = self.cancel.send(());
        // Dropping a Tokio blocking task does not cancel it. Wait for an
        // already-started warmup before taking a blocking slot for join().
        let _warm = self.warm.lock_owned().await;
        tokio::task::spawn_blocking(move || self.worker.join())
            .await
            .map_err(|e| Error::Worker(e.to_string()))?
            .map_err(|_| Error::Worker("writer panicked".into()))
    }
}

fn writer_lock(cfg: &Config) -> Result<File> {
    let path = cfg.db_path.canonicalize()?;
    // A hard link would give one database distinct WAL and lock filenames.
    if path.metadata()?.nlink() != 1 {
        return Err(Error::Invalid(
            "market database has multiple hard links".into(),
        ));
    }
    let mut name = path.into_os_string();
    name.push(".ingest.lock");
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .mode(0o600)
        .truncate(false)
        .open(name)?;
    file.try_lock().map_err(|err| match err {
        std::fs::TryLockError::WouldBlock => {
            Error::Invalid("market already has an ingester".into())
        }
        std::fs::TryLockError::Error(err) => Error::Io(err),
    })?;
    Ok(file)
}

/// Called by the private run command only, after storage has been initialized.
pub fn start(cfg: &Config, pulse: Pulse, after_hourly: Option<AfterHourly>) -> Result<Ingest> {
    let handle = tokio::runtime::Handle::try_current().map_err(|e| Error::Worker(e.to_string()))?;
    let (client, charts) = clients(cfg)?;
    let writer = writer_lock(cfg)?;
    let warm = Arc::new(Mutex::new(()));
    let tasks = Tasks {
        conn: db::market_connection(cfg, false)?,
        cfg: cfg.clone(),
        client,
        pulse,
        after_hourly,
        warm: warm.clone(),
        live_requests: RefCell::default(),
        pruned_before: Cell::new(None),
    };
    // A single startup clock partitions live work and backfill without a boundary gap.
    let now0 = now();
    let five = tasks.live(Period::FiveMin, now0)?;
    let hour = tasks.live(Period::OneHour, now0)?;
    let (cancel, stopped) = oneshot::channel();
    let worker = thread::Builder::new()
        .name("market-ingest".into())
        .spawn(move || {
            let _lock = writer;
            handle.block_on(async {
                tokio::select! {
                    biased;
                    _ = stopped => {}
                    _ = tasks.run(now0, five, hour) => {}
                }
            });
        })?;
    Ok(Ingest {
        cancel,
        worker,
        charts,
        warm,
    })
}

fn now() -> f64 {
    jiff::Timestamp::now().as_microsecond() as f64 / 1_000_000.0
}

fn elapsed_ms(start: Instant) -> i64 {
    (start.elapsed().as_secs_f64() * 1000.0).round_ties_even() as i64
}

async fn wait(seconds: f64) {
    tokio::time::sleep(Duration::from_secs_f64(seconds.max(0.0))).await;
}

struct Tasks {
    conn: Connection,
    cfg: Config,
    client: WikiClient,
    pulse: Pulse,
    after_hourly: Option<AfterHourly>,
    warm: Arc<Mutex<()>>,
    live_requests: RefCell<BTreeSet<(Period, i64)>>,
    pruned_before: Cell<Option<i64>>,
}

#[derive(Clone, Copy)]
enum Periodic {
    Latest,
    Mapping,
    Retention,
}

impl Tasks {
    async fn run(&self, now0: f64, five: Live, hour: Live) {
        tokio::join!(
            self.every(Periodic::Latest),
            self.bucket_task(five),
            self.bucket_task(hour),
            self.every(Periodic::Mapping),
            self.backfill(now0),
            self.every(Periodic::Retention),
            self.warm(),
        );
    }

    async fn warm(&self) {
        if let Some(hook) = self.after_hourly.clone() {
            let permit = self.warm.clone().lock_owned().await;
            let result = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                hook(now() as i64)
            })
            .await;
            let failure = match result {
                Ok(Ok(())) => return,
                Ok(Err(message)) => message,
                Err(err) => err.to_string(),
            };
            warn!(event = "after_hourly_failed", error = failure);
        }
    }

    fn on_error(&self, endpoint: &str, err: &Error, failures: u32) -> f64 {
        let retry_in_s = schedule::backoff_s(failures);
        let api = matches!(
            err,
            Error::Payload(_)
                | Error::Transport { .. }
                | Error::Http { .. }
                | Error::InvalidJson { .. }
        );
        if err.status() == Some(403) {
            error!(event="ua_blocked", endpoint, error=%err, failures, retry_in_s, user_agent=self.cfg.user_agent);
        } else if api {
            error!(event="fetch_failed", endpoint, error=%err, failures, retry_in_s);
        } else {
            error!(event="task_error", endpoint, error=%err, failures, retry_in_s);
        }
        let kind = if api { "WikiAPIError" } else { "IngestError" };
        let message = format!("{kind}: {err}");
        self.pulse.fail(endpoint, now().trunc(), message.clone());
        if let Err(e) = market::set_poll_state(&self.conn, endpoint, None, Some(&message), None) {
            error!(event="poll_state_write_failed", endpoint, error=%e);
        }
        retry_in_s
    }

    async fn every(&self, task: Periodic) {
        let (endpoint, interval) = match task {
            Periodic::Latest => ("latest", self.cfg.latest_poll_s),
            Periodic::Mapping => ("mapping", self.cfg.mapping_refresh_s),
            Periodic::Retention => ("retention", RETENTION_EVERY_S),
        };
        let mut failures = 0u32;
        loop {
            let started = now();
            let result = match task {
                Periodic::Latest => self.poll_latest().await,
                Periodic::Mapping => self.poll_mapping().await,
                Periodic::Retention => self.prune(started as i64),
            };
            let delay = match result {
                Ok(()) => {
                    failures = 0;
                    started + interval as f64 - now()
                }
                Err(err) => {
                    failures = failures.saturating_add(1);
                    self.on_error(endpoint, &err, failures)
                }
            };
            wait(delay).await;
        }
    }

    async fn poll_latest(&self) -> Result<()> {
        let start = Instant::now();
        let rows = self.client.latest().await?;
        let at = now() as i64;
        market::upsert_latest(&self.conn, &rows, ge_core::model::Ts(at))?;
        market::set_poll_state(&self.conn, "latest", Some(at), None, None)?;
        self.pulse.record("latest", at as f64, true);
        info!(
            event = "latest_fetched",
            endpoint = "latest",
            n_items = rows.len(),
            duration_ms = elapsed_ms(start)
        );
        Ok(())
    }

    async fn poll_mapping(&self) -> Result<()> {
        let start = Instant::now();
        let prior = market::get_poll_state(&self.conn, "mapping")?.and_then(|s| s.etag);
        let (rows, etag) = self.client.mapping(prior.as_deref()).await?;
        let at = now() as i64;
        if let Some(items) = &rows {
            market::upsert_items(&self.conn, items, at)?;
        }
        market::set_poll_state(&self.conn, "mapping", Some(at), None, etag.as_deref())?;
        let event = if rows.is_some() {
            "mapping_fetched"
        } else {
            "mapping_unchanged"
        };
        info!(
            event,
            endpoint = "mapping",
            n_items = rows.as_ref().map(Vec::len),
            duration_ms = elapsed_ms(start)
        );
        Ok(())
    }

    fn prune(&self, at: i64) -> Result<()> {
        let cutoff =
            schedule::align_down(at as f64 - self.cfg.retention_5m_days as f64 * 86400.0, 300);
        let deleted = market::prune_5m(&self.conn, cutoff)?;
        self.pruned_before.set(Some(cutoff));
        market::set_poll_state(&self.conn, "retention", Some(at), None, None)?;
        info!(
            event = "retention_pruned",
            endpoint = "5m",
            ts = cutoff,
            deleted
        );
        Ok(())
    }

    fn live(&self, period: Period, now0: f64) -> Result<Live> {
        let start = schedule::live_window_start(period, now0, &self.cfg);
        let p = period.seconds();
        let name = period.as_str();
        let fetched = self
            .conn
            .prepare("SELECT ts,n_items FROM fetch_log WHERE endpoint=? AND ts>=?")?
            .query_map(params![name, start], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<BTreeMap<_, _>>>()?;
        let suspects = quality::suspect_buckets(
            &self.conn,
            name,
            start,
            schedule::align_down(now0, p) + p,
            self.cfg.suspect_share,
        )?;
        Ok(Live::new(period, now0, &fetched, &suspects, &self.cfg))
    }

    async fn bucket(&self, period: Period, ts: i64) -> Result<Vec<BucketRow>> {
        let (_, rows) = match period {
            Period::FiveMin => self.client.five_min(Some(ts)).await?,
            Period::OneHour => self.client.one_hour(Some(ts)).await?,
        };
        Ok(rows)
    }

    fn store_live(
        &self,
        period: Period,
        ts: i64,
        rows: &[BucketRow],
        entry: &mut Pending,
        at: f64,
        start: Instant,
    ) -> Result<Option<f64>> {
        let endpoint = period.as_str();
        let seen = entry.has_data;
        let (inserted, revised) = if rows.is_empty() {
            (0, 0)
        } else {
            let counts =
                market::upsert_buckets(&self.conn, endpoint, ts, rows, Some(at as i64), seen)?;
            entry.has_data = true;
            counts
        };
        let suspect = entry.has_data
            && quality::suspect_buckets(
                &self.conn,
                endpoint,
                ts,
                ts + period.seconds(),
                self.cfg.suspect_share,
            )?
            .contains(&ts);
        let next = schedule::next_fetch_at(period, ts, at, entry.has_data, suspect, &self.cfg);
        if rows.is_empty() && !seen && next.is_none() {
            market::record_fetch(&self.conn, endpoint, ts, at as i64, 200, 0, 0)?;
        }
        market::set_poll_state(&self.conn, endpoint, Some(at as i64), None, None)?;
        macro_rules! log_bucket {
            ($log:ident, $event:expr) => {
                $log!(
                    event = $event,
                    endpoint,
                    ts,
                    n_items = rows.len(),
                    inserted,
                    revised,
                    suspect,
                    duration_ms = elapsed_ms(start)
                )
            };
        }
        if !rows.is_empty() {
            self.pulse.record(endpoint, at.trunc(), true);
            log_bucket!(
                info,
                if seen {
                    "bucket_repolled"
                } else {
                    "bucket_fetched"
                }
            );
        } else if seen {
            // A re-poll returning no rows cannot improve on an earlier observation.
            log_bucket!(warn, "bucket_went_empty");
        } else if next.is_none() {
            log_bucket!(warn, "bucket_settled_empty");
        } else {
            log_bucket!(debug, "bucket_not_ready");
        }
        Ok(next)
    }

    async fn fetch_live(
        &self,
        period: Period,
        ts: i64,
        entry: &mut Pending,
    ) -> Result<Option<f64>> {
        let start = Instant::now();
        // A request may still be queued or reading its response when the
        // window rolls forward. Do not let a rescan schedule a second fetch.
        self.live_requests.borrow_mut().insert((period, ts));
        let result = self.bucket(period, ts).await;
        self.live_requests.borrow_mut().remove(&(period, ts));
        let rows = result?;
        let next = self.store_live(period, ts, &rows, entry, now(), start)?;
        if period == Period::OneHour && !rows.is_empty() {
            self.warm().await;
        }
        Ok(next)
    }

    async fn bucket_task(&self, mut live: Live) {
        let period = live.period;
        let endpoint = period.as_str();
        loop {
            match live.next(now(), &self.cfg) {
                Action::Sleep(delay) => wait(delay).await,
                Action::Retire(ts, entry) => {
                    let event = if entry.has_data {
                        "bucket_repoll_dropped"
                    } else {
                        "bucket_handed_to_backfill"
                    };
                    warn!(event, endpoint, ts, failures = entry.failures);
                }
                Action::Fetch(ts, mut entry) => {
                    match self.fetch_live(period, ts, &mut entry).await {
                        Ok(None) => continue,
                        Ok(Some(at)) => {
                            entry.at = at;
                            entry.failures = 0;
                        }
                        Err(err) => {
                            // Only the failed bucket backs off. Newer closes stay on schedule.
                            entry.failures = entry.failures.saturating_add(1);
                            entry.at = now() + self.on_error(endpoint, &err, entry.failures);
                        }
                    }
                    live.retry(ts, entry);
                }
            }
        }
    }

    fn gaps(&self, at: f64) -> Result<Vec<(Period, i64)>> {
        let mut fetched = BTreeMap::new();
        let mut stmt = self
            .conn
            .prepare("SELECT ts FROM fetch_log WHERE endpoint=?")?;
        for p in [Period::FiveMin, Period::OneHour] {
            let mut done = stmt
                .query_map([p.as_str()], |r| r.get(0))?
                .collect::<rusqlite::Result<BTreeSet<_>>>()?;
            for &(period, ts) in self.live_requests.borrow().iter() {
                if p == period {
                    done.insert(ts);
                }
            }
            fetched.insert(p, done);
        }
        Ok(schedule::backfill_work(at, &fetched, &self.cfg))
    }

    async fn fetch_backfill(&self, period: Period, ts: i64) -> Result<()> {
        // A long backfill pass can outlast the daily retention sweep.
        let pruned = || {
            period == Period::FiveMin && self.pruned_before.get().is_some_and(|cutoff| ts < cutoff)
        };
        if pruned() {
            return Ok(());
        }
        // A previous attempt could have committed data and then failed to
        // update poll_state. Retry that bookkeeping without replacing a good
        // observation or charging the API for it a second time.
        let saved: Option<i64> = self
            .conn
            .prepare_cached("SELECT fetched_at FROM fetch_log WHERE endpoint=? AND ts=?")?
            .query_row(params![period.as_str(), ts], |row| row.get(0))
            .optional()?;
        if let Some(at) = saved {
            market::set_poll_state(&self.conn, "backfill", Some(at), None, None)?;
            return Ok(());
        }
        let start = Instant::now();
        let rows = self.bucket(period, ts).await?;
        if pruned() {
            return Ok(());
        }
        let at = now() as i64;
        // Outside the live window even an empty answer is final.
        let (inserted, revised) =
            market::upsert_buckets(&self.conn, period.as_str(), ts, &rows, Some(at), false)?;
        market::set_poll_state(&self.conn, "backfill", Some(at), None, None)?;
        info!(
            event = "backfill_fetched",
            endpoint = period.as_str(),
            ts,
            n_items = rows.len(),
            inserted,
            revised,
            duration_ms = elapsed_ms(start)
        );
        Ok(())
    }

    async fn backfill_pass(&self, work: Vec<(Period, i64)>) {
        let n_buckets = work.len();
        let n_1h = work.iter().filter(|(p, _)| *p == Period::OneHour).count();
        info!(event = "backfill_planned", n_5m = n_buckets - n_1h, n_1h);
        let mut skipped = 0;
        for (period, ts) in work {
            for failures in 1..=BACKFILL_MAX_TRIES {
                match self.fetch_backfill(period, ts).await {
                    Ok(()) => break,
                    Err(err) => {
                        let delay = self.on_error("backfill", &err, failures);
                        if failures == BACKFILL_MAX_TRIES {
                            // Keep the gap visible. The next rescan will pick it up again.
                            skipped += 1;
                            error!(event="backfill_skipped",endpoint=period.as_str(),ts,failures,error=%err);
                        } else {
                            wait(delay).await;
                        }
                    }
                }
            }
        }
        info!(event = "backfill_done", n_buckets, skipped);
    }

    async fn backfill(&self, mut at: f64) {
        let mut failures = 0u32;
        loop {
            let delay = match self.gaps(at) {
                Ok(work) => {
                    failures = 0;
                    self.backfill_pass(work).await;
                    self.cfg.backfill_rescan_s as f64
                }
                Err(err) => {
                    failures = failures.saturating_add(1);
                    self.on_error("backfill", &err, failures)
                }
            };
            wait(delay).await;
            at = now();
        }
    }
}

#[cfg(test)]
mod tests;
