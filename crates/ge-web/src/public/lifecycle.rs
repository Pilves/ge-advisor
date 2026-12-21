//! Admission and retirement of account-local routers. The pool mutex guards
//! only bookkeeping. Activation, SQL, stream draining, and cache shutdown
//! always happen after the mutex is released.

use super::Context;
use crate::{AppState, Error, Result, blocking};
use axum::Router;
use ge_ledger::ge_events;
use ge_store::{accounts, config::Config, db, pulse::Pulse};
use indexmap::IndexMap;
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::{
    sync::{Notify, OnceCell, OwnedSemaphorePermit, Semaphore, oneshot, watch},
    task::JoinHandle,
};

const ISOLATE_BYTES: u64 = 8 * 1024 * 1024;

pub(super) struct Account {
    pub state: AppState,
    pub router: Router,
}

pub(super) struct Entry {
    store: String,
    pub cfg: Config,
    ready: OnceCell<Option<Account>>,
    requests: AtomicUsize,
    streams: AtomicUsize,
    pub retired: watch::Sender<bool>,
    drained: Notify,
    last_used: Mutex<Instant>,
    fold: Arc<Semaphore>,
}

type FoldPermit = (OwnedSemaphorePermit, OwnedSemaphorePermit);

#[derive(Clone)]
pub(crate) struct FoldAdmission {
    file: PathBuf,
    account: Arc<Semaphore>,
    workers: Arc<Semaphore>,
}

impl FoldAdmission {
    /// Measure committed storage, including the WAL before its checkpoint.
    /// Take the player's slot first so a second fold from the same player
    /// cannot occupy the shared worker needed by another player.
    pub(crate) async fn permit(&self) -> Result<Option<FoldPermit>> {
        let file = self.file.clone();
        let size = blocking(move || {
            Ok(accounts::store_bytes(
                file.parent().ok_or("Missing account directory")?,
            )?)
        })
        .await?;
        if size < ISOLATE_BYTES {
            return Ok(None);
        }
        let local = Arc::clone(&self.account)
            .acquire_owned()
            .await
            .map_err(|_| "Account stopping")?;
        let shared = Arc::clone(&self.workers)
            .acquire_owned()
            .await
            .map_err(|_| "Service stopping")?;
        Ok(Some((local, shared)))
    }
}

impl Entry {
    fn new(store: &str, cfg: Config, fold: Arc<Semaphore>) -> Self {
        Self {
            store: store.into(),
            cfg,
            ready: OnceCell::new(),
            requests: AtomicUsize::new(0),
            streams: AtomicUsize::new(0),
            retired: watch::channel(false).0,
            drained: Notify::new(),
            last_used: Mutex::new(Instant::now()),
            fold,
        }
    }

    fn count(&self, stream: bool) -> &AtomicUsize {
        if stream {
            &self.streams
        } else {
            &self.requests
        }
    }

    fn idle(&self) -> bool {
        self.requests.load(Ordering::Acquire) == 0 && self.streams.load(Ordering::Acquire) == 0
    }

    fn expired(&self, ttl: Duration) -> bool {
        self.idle()
            && self
                .last_used
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .elapsed()
                > ttl
    }

    pub(super) fn fold_admission(&self, ctx: &Context) -> FoldAdmission {
        FoldAdmission {
            file: db::account_path(&self.cfg),
            account: self.fold.clone(),
            workers: ctx.ledger_workers.clone(),
        }
    }

    async fn activate(&self, ctx: &Context) -> Result<Account> {
        let cfg = self.cfg.clone();
        let (cfg, conn) = blocking(move || {
            // Public activation cannot create a missing private file and
            // only the private ingester can migrate the shared market.
            db::initialize_account(&db::account_path(&cfg), false)?;
            let conn = db::account_connection(&cfg)?;
            Ok((cfg, conn))
        })
        .await?;
        let permit = self.fold_admission(ctx).permit().await?;
        let store = self.store.clone();
        let clock = ctx.clock.clone();
        let origin = ctx.origin.clone();
        let state = blocking(move || {
            let _permit = permit;
            ge_events::refresh(&conn, Some(clock() as i64))?;
            let enabled = accounts::checkins_enabled(&cfg, &store);
            AppState::new(cfg, clock, Pulse::default(), None, Some(origin), enabled)
        })
        .await?;
        state.prime();
        let router = state.router();
        Ok(Account { state, router })
    }

    async fn stop(&self) {
        while !self.idle() {
            self.drained.notified().await;
        }
        if let Some(Some(account)) = self.ready.get() {
            account.state.stop().await;
        }
    }
}

/// A lease survives until the handler has finished or the stream has
/// closed, including across client cancellation of an accepted upload.
pub(super) struct Lease {
    pub entry: Arc<Entry>,
    stream: bool,
    _permit: OwnedSemaphorePermit,
}

impl Drop for Lease {
    fn drop(&mut self) {
        *self
            .entry
            .last_used
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Instant::now();
        self.entry.count(self.stream).fetch_sub(1, Ordering::AcqRel);
        self.entry.drained.notify_one();
    }
}

impl Lease {
    pub async fn account(&self, ctx: &Context) -> Option<&Account> {
        let ready = self
            .entry
            .ready
            .get_or_init(|| async {
                let account = self.entry.activate(ctx).await;
                // The 503 this becomes cannot say why.
                account
                    .inspect_err(|e| tracing::error!(event = "account_activation_failed", error=%e))
                    .ok()
            })
            .await;
        if ready.is_none() {
            let mut pool = ctx.pool.lock().unwrap_or_else(|e| e.into_inner());
            if pool
                .active
                .get(&self.entry.store)
                .is_some_and(|entry| Arc::ptr_eq(entry, &self.entry))
            {
                pool.retire(&self.entry.store);
            }
        }
        ready.as_ref()
    }
}

/// The account handler returns headers before the cockpit body is sent.
/// Transfer its admission slot to the streamed response, then into the
/// SQLite writer. A dropped response never reaches begin().
#[derive(Clone, Default)]
pub(crate) struct Recording(Arc<Mutex<Option<Lease>>>);

impl Recording {
    pub(super) fn retain(&self, ctx: &Context, lease: Lease) {
        let mut pool = ctx.pool.lock().unwrap_or_else(|e| e.into_inner());
        // A handler may finish after deletion has already retired its entry.
        if !pool.closed && !*lease.entry.retired.borrow() {
            *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(lease);
            pool.unsent.retain(|entry| entry.strong_count() > 0);
            pool.unsent.push(Arc::downgrade(&self.0));
        }
    }

    pub(crate) fn begin(self) -> Option<impl Send + 'static> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

pub(super) enum Refusal {
    Busy,
    Unavailable,
    Deleting,
}

#[derive(Default)]
pub(super) struct Pool {
    active: IndexMap<String, Arc<Entry>>,
    stopping: BTreeMap<String, Vec<JoinHandle<()>>>,
    deleting: BTreeMap<String, JoinHandle<()>>,
    folds: BTreeMap<String, Weak<Semaphore>>,
    unsent: Vec<Weak<Mutex<Option<Lease>>>>,
    closed: bool,
}

impl Pool {
    /// Cancel only responses whose writers have not started. A writer that
    /// already took its lease in begin() will drain normally before erasure.
    fn abandon_unsent(&mut self, store: Option<&str>) {
        self.unsent.retain(|pending| {
            let Some(slot) = pending.upgrade() else {
                return false;
            };
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            slot.take_if(|lease| store.is_none_or(|id| lease.entry.store == id));
            slot.is_some()
        });
    }

    fn retire(&mut self, store: &str) {
        if let Some(entry) = self.active.shift_remove(store) {
            entry.retired.send_replace(true);
            let stop = tokio::spawn(async move {
                entry.stop().await;
            });
            self.stopping.entry(store.into()).or_default().push(stop);
        }
    }

    fn reap(&mut self) {
        self.stopping.retain(|_, tasks| {
            tasks.retain(|task| !task.is_finished());
            !tasks.is_empty()
        });
        self.folds
            .retain(|_, semaphore| semaphore.strong_count() > 0);
    }

    pub fn expire(&mut self, ttl: Duration) {
        let idle: Vec<_> = self
            .active
            .iter()
            .filter(|(_, e)| e.expired(ttl))
            .map(|(key, _)| key.clone())
            .collect();
        for store in idle {
            self.retire(&store);
        }
        self.reap();
    }

    pub fn enter(
        &mut self,
        ctx: &Context,
        store: &str,
        stream: bool,
    ) -> std::result::Result<Lease, Refusal> {
        if self.closed {
            return Err(Refusal::Unavailable);
        }
        if self.deleting.contains_key(store) {
            return Err(Refusal::Deleting);
        }
        let semaphore = if stream { &ctx.streams } else { &ctx.requests };
        let permit = Arc::clone(semaphore)
            .try_acquire_owned()
            .map_err(|_| Refusal::Busy)?;
        if self
            .active
            .get(store)
            .is_some_and(|e| e.count(stream).load(Ordering::Acquire) >= if stream { 4 } else { 8 })
        {
            return Err(Refusal::Busy);
        }
        let entry = if let Some(entry) = self.active.shift_remove(store) {
            entry
        } else {
            self.reap();
            if self.active.len() >= ctx.cfg.public_active_accounts {
                // Prefer an idle account, then retire the oldest stream.
                // Never evict a request with an in-flight response.
                let Some(oldest) = self
                    .active
                    .iter()
                    .find(|(_, e)| e.idle())
                    .or_else(|| {
                        self.active
                            .iter()
                            .find(|(_, e)| e.requests.load(Ordering::Acquire) == 0)
                    })
                    .map(|(id, _)| id.clone())
                else {
                    return Err(Refusal::Busy);
                };
                self.retire(&oldest);
            }
            let cfg =
                accounts::account_config(&ctx.cfg, store).map_err(|_| Refusal::Unavailable)?;
            let fold = self
                .folds
                .get(store)
                .and_then(Weak::upgrade)
                .unwrap_or_else(|| Arc::new(Semaphore::new(1)));
            self.folds.insert(store.into(), Arc::downgrade(&fold));
            Arc::new(Entry::new(store, cfg, fold))
        };
        entry.count(stream).fetch_add(1, Ordering::AcqRel);
        self.active.insert(store.into(), Arc::clone(&entry));
        Ok(Lease {
            entry,
            stream,
            _permit: permit,
        })
    }

    fn delete(
        &mut self,
        ctx: Context,
        store: String,
        device: String,
    ) -> Result<oneshot::Receiver<Result<()>>> {
        if self.closed {
            return Err(Error::http(503, "Account store unavailable"));
        }
        if self.deleting.contains_key(&store) {
            return Err(Error::http(409, "Account deletion is in progress."));
        }
        self.retire(&store);
        self.abandon_unsent(Some(&store));
        let stops = self.stopping.remove(&store).unwrap_or_default();
        let (send, recv) = oneshot::channel();
        // Keep ownership of the task even if the requesting browser leaves.
        self.deleting.insert(
            store.clone(),
            tokio::spawn(async move {
                let result = async {
                    for stop in stops {
                        stop.await?;
                    }
                    let service = ctx.clone();
                    let id = store.clone();
                    blocking(move || {
                        let now = service.now();
                        service.registry.delete_visitor(&device, &id, now)?;
                        service.registry.erase(&service.cfg, &id, now)?;
                        Ok(())
                    })
                    .await
                }
                .await;
                ctx.pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .deleting
                    .remove(&store);
                let _ = send.send(result);
            }),
        );
        Ok(recv)
    }

    pub fn close(&mut self) -> Vec<JoinHandle<()>> {
        self.closed = true;
        self.abandon_unsent(None);
        for store in self.active.keys().cloned().collect::<Vec<_>>() {
            self.retire(&store);
        }
        let mut tasks: Vec<_> = std::mem::take(&mut self.deleting).into_values().collect();
        tasks.extend(std::mem::take(&mut self.stopping).into_values().flatten());
        tasks
    }
}

impl Context {
    pub(in crate::public) fn lease(
        &self,
        store: &str,
        stream: bool,
    ) -> std::result::Result<Lease, Refusal> {
        self.pool
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .enter(self, store, stream)
    }

    pub(crate) async fn delete(&self, device: String) -> Result<()> {
        let ctx = self.clone();
        let token = device.clone();
        let store = blocking(move || Ok(ctx.registry.device(&token, ctx.now())?))
            .await?
            .ok_or_else(|| Error::http(401, "Connect this browser first."))?;
        if store == "default" {
            return Err(Error::http(
                403,
                "The historical account cannot be deleted here.",
            ));
        }
        let result = self.pool.lock().unwrap_or_else(|e| e.into_inner()).delete(
            self.clone(),
            store,
            device,
        )?;
        result
            .await
            .map_err(|_| "Account deletion worker stopped")?
    }
}
