//! Bounded, per-account dashboard generations. A generation publishes sections
//! in order from one read transaction. No request ever mixes two generations.
//! The watcher has its own persistent connection for PRAGMA data_version.
use crate::{
    Clock, Error, Result, blocking,
    cockpit::{DEFAULT_PAGE, ORDER, Part, PlanQuery},
    error::Fault,
    stream,
};
use ge_store::{config::Config, db, pulse::Pulse};
use indexmap::IndexMap;
use rusqlite::Connection;
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    os::unix::fs::MetadataExt,
    sync::{Arc, Mutex, MutexGuard},
    time::{Duration, Instant},
};
use tokio::{
    sync::{Notify, watch},
    task::JoinHandle,
    time::timeout,
};

type Name = &'static str;
type Names = BTreeSet<Name>;
const PREVIOUS_S: i64 = 600;
const MAX_AGE_S: i64 = 60;
const MAX_KEYS: usize = 8;
const RETRY: Duration = Duration::from_secs(30);
const NO_RESULT: Duration = Duration::from_secs(120);
const STOPPING: &str = "Dashboard is shutting down";
#[derive(Clone, Copy)]
struct Policy {
    hot: Duration,
    patience: Duration,
    poll: Duration,
    private: bool,
}
impl Policy {
    fn new(public: bool) -> Self {
        if public {
            Self {
                hot: Duration::from_secs(30),
                patience: Duration::from_millis(150),
                poll: Duration::from_secs(1),
                private: false,
            }
        } else {
            Self {
                hot: Duration::from_secs(600),
                patience: Duration::from_millis(200),
                poll: Duration::from_millis(250),
                private: true,
            }
        }
    }
}

type Ids = [(u64, u64); 2];
fn identities(cfg: &Config) -> Result<Ids> {
    let stat = |p: &std::path::Path| {
        let m = p
            .metadata()
            .map_err(|_| Error::StoreChanged("Account or market storage became unavailable"))?;
        Ok::<_, Error>((m.dev(), m.ino()))
    };
    Ok([stat(&db::account_path(cfg))?, stat(&cfg.db_path)?])
}
#[derive(Clone, Copy, Default)]
struct Versions {
    all: u64,
    content: u64,
    repeat: Option<Instant>,
}
struct Watcher {
    conn: Connection,
    ids: Ids,
    last: (i64, i64),
    game: stream::Snapshot,
    versions: Versions,
}
impl Watcher {
    fn open(cfg: &Config) -> Result<Self> {
        let ids = identities(cfg)?;
        let conn = db::account_connection(cfg)?;
        conn.execute_batch("PRAGMA query_only=ON")?;
        Ok(Self {
            ids,
            last: stream::versions(&conn)?,
            game: stream::Snapshot::read(&conn)?,
            conn,
            versions: Versions::default(),
        })
    }
    fn check(&mut self, cfg: &Config) -> Result<(Versions, bool)> {
        let mut ignored_changed = false;
        if self.ids != identities(cfg)? {
            return Err(Error::StoreChanged(
                "Account or market storage was replaced; restart the app",
            ));
        }
        let tokens = stream::versions(&self.conn)?;
        if tokens != self.last {
            let mut changed = tokens.1 != self.last.1;
            if tokens.0 != self.last.0 {
                let read = self.conn.unchecked_transaction()?;
                let observed = stream::Snapshot::read(&read)?;
                read.commit()?;
                ignored_changed = self.game.ignored != observed.ignored;
                changed |= !self.game.same_content(&observed);
                if !changed && self.game != observed {
                    self.versions.repeat = Some(Instant::now());
                }
                self.game = observed;
            }
            self.versions.all += 1;
            self.versions.content += u64::from(changed);
            self.last = tokens;
        }
        Ok((self.versions, ignored_changed))
    }
}

pub(crate) enum Event {
    Expires(i64),
    Part(Name, Part),
}
type Compute = dyn Fn(&Config, &Pulse, &PlanQuery, &[Name], i64, &mut dyn FnMut(Event)) -> Result<()>
    + Send
    + Sync;
pub(crate) struct Served {
    pub parts: BTreeMap<Name, Arc<Part>>,
    pub computed_at: i64,
    pub fresh: bool,
    pub generation: u64,
}
#[derive(Default)]
struct Output {
    parts: BTreeMap<Name, Arc<Part>>,
    version: Option<u64>,
    expires: Option<i64>,
    done: bool,
    failure: Option<Failure>,
}
enum Failure {
    Http(u16, String),
    StoreChanged(&'static str),
    Internal(Fault),
}
struct Generation {
    seq: u64,
    query: PlanQuery,
    names: Vec<Name>,
    now: i64,
    output: Mutex<Output>,
}
impl Generation {
    fn output(&self) -> MutexGuard<'_, Output> {
        self.output.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn current(&self, version: u64, now: i64) -> bool {
        let r = self.output();
        r.failure.is_none()
            && r.version.is_none_or(|v| v >= version)
            && self.now <= now
            && now <= self.now.saturating_add(MAX_AGE_S)
            && r.expires.is_none_or(|t| now < t)
    }
    fn serves(&self, names: &[Name], fresh: bool) -> Option<Served> {
        let r = self.output();
        if r.failure.is_some() {
            return None;
        }
        let parts = names
            .iter()
            .map(|&name| r.parts.get(name).map(|p| (name, p.clone())))
            .collect::<Option<_>>()?;
        Some(Served {
            parts,
            computed_at: self.now,
            fresh,
            generation: self.seq,
        })
    }
}

#[derive(Default)]
struct Slot {
    always: bool,
    hot: BTreeMap<Name, Instant>,
    queued: BTreeMap<Name, (Instant, u64)>,
    failed: Option<Instant>,
    results: Vec<Arc<Generation>>,
}
impl Slot {
    fn hot(&self, v: Versions, policy: Policy) -> Names {
        ORDER
            .into_iter()
            .filter(|name| {
                let asked = self.hot.get(name);
                let recent = (self.always && DEFAULT_PAGE.contains(name))
                    || asked.is_some_and(|t| t.elapsed() <= policy.hot);
                recent
                    && self.queued.get(name).is_none_or(|&(at, basis)| {
                        basis != v.content
                            || asked.is_some_and(|t| *t >= at && v.repeat.is_none_or(|r| *t >= r))
                    })
            })
            .collect()
    }
    fn ready(&self) -> bool {
        self.failed.is_none_or(|t| t.elapsed() >= RETRY)
    }
    fn trim(&mut self) {
        let mut covered = Names::new();
        self.results.reverse();
        self.results.retain(|g| {
            let r = g.output();
            if !r.done {
                return true;
            }
            if r.failure.is_some() {
                return false;
            }
            let used = g.names.iter().any(|name| !covered.contains(name));
            covered.extend(g.names.iter().copied());
            used
        });
        self.results.reverse();
    }
}

#[derive(Default)]
struct Queue {
    slots: IndexMap<PlanQuery, Slot>,
    jobs: VecDeque<Arc<Generation>>,
    seq: u64,
    cutoff: u64,
    started: bool,
    stopping: bool,
}
impl Queue {
    fn touch(&mut self, q: &PlanQuery, names: &[Name], policy: Policy) {
        let mut slot = self.slots.shift_remove(q).unwrap_or_default();
        slot.always = policy.private && q == &PlanQuery::default();
        for &name in names {
            slot.hot.insert(name, Instant::now());
        }
        self.slots.insert(q.clone(), slot);
        if self.slots.len() > MAX_KEYS
            && let Some(i) = self.slots.iter().position(|(key, s)| key != q && !s.always)
        {
            let (evicted, slot) = self.slots.shift_remove_index(i).unwrap();
            drop(slot);
            // Eviction also removes speculative preloads. A request holding
            // this generation can still receive it, even after key churn.
            self.jobs
                .retain(|g| g.query != evicted || Arc::strong_count(g) > 1);
        }
    }
    fn enqueue(
        &mut self,
        q: &PlanQuery,
        names: &[Name],
        v: Versions,
        now: i64,
        p: Policy,
    ) -> Arc<Generation> {
        let slot = self.slots.get_mut(q).unwrap();
        let mut all = slot.hot(v, p);
        all.extend(names);
        let mut ordered = Vec::new();
        let queued = Instant::now();
        for name in ORDER.into_iter().filter(|n| all.contains(n)) {
            ordered.push(name);
            slot.queued.insert(name, (queued, v.content));
        }
        for &name in names {
            slot.hot.insert(name, queued);
        }
        self.seq += 1;
        let g = Arc::new(Generation {
            seq: self.seq,
            query: q.clone(),
            names: ordered,
            now,
            output: Mutex::default(),
        });
        slot.results.push(g.clone());
        self.jobs.push_back(g.clone());
        g
    }
    fn target(
        &mut self,
        q: &PlanQuery,
        names: &[Name],
        v: Versions,
        now: i64,
        p: Policy,
    ) -> Arc<Generation> {
        self.touch(q, names, p);
        if let Some(g) = self.slots[q].results.iter().rev().find(|g| {
            g.seq > self.cutoff
                && names.iter().all(|n| g.names.contains(n))
                && g.current(v.all, now)
        }) {
            return g.clone();
        }
        self.enqueue(q, names, v, now, p)
    }
    fn refresh(&mut self, v: Versions, now: i64, p: Policy) {
        let stale = self
            .slots
            .iter()
            .filter_map(|(q, slot)| {
                if !slot.ready() {
                    return None;
                }
                let mut hot = slot.hot(v, p);
                for g in &slot.results {
                    if g.seq > self.cutoff && g.current(v.all, now) {
                        hot.retain(|n| !g.names.contains(n));
                    }
                }
                (!hot.is_empty()).then(|| q.clone())
            })
            .collect::<Vec<_>>();
        for q in stale {
            self.enqueue(&q, &[], v, now, p);
        }
    }
}

pub(crate) struct Cache {
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
}
struct Shared {
    cfg: Config,
    pulse: Pulse,
    clock: Clock,
    policy: Policy,
    compute: Box<Compute>,
    queue: Mutex<Queue>,
    watcher: Mutex<Option<Watcher>>,
    work: Notify,
    changed: watch::Sender<()>,
}
impl Shared {
    fn queue(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn version(&self) -> Result<Versions> {
        let mut guard = self.watcher.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(Watcher::open(&self.cfg)?);
        }
        let (version, ignored_changed) = guard.as_mut().unwrap().check(&self.cfg)?;
        if ignored_changed {
            // The same account can change through the other service. No
            // previous plan is safe until it reflects the new exclusions.
            self.forget_previous();
            // The private stream follows the cache worker's pulse. Each
            // public stream has a separate SQLite watcher for its account.
            if self.policy.private {
                self.pulse.ignored_items_changed();
            }
        }
        Ok(version)
    }
    fn forget_previous(&self) {
        let mut q = self.queue();
        q.cutoff = q.seq;
        self.work.notify_one();
        self.changed.send_replace(());
    }
    async fn read(self: &Arc<Self>) -> Result<Versions> {
        let s = self.clone();
        blocking(move || s.version()).await
    }
    fn stop(&self) {
        let mut q = self.queue();
        q.stopping = true;
        q.jobs.clear();
        self.work.notify_one();
        self.changed.send_replace(());
    }
    async fn run(self: Arc<Self>) {
        while !self.queue().stopping {
            let job = match self.read().await {
                Ok(v) => {
                    let mut q = self.queue();
                    if q.stopping {
                        break;
                    }
                    if q.jobs.is_empty() {
                        q.refresh(v, (self.clock)() as i64, self.policy);
                    }
                    q.jobs.pop_front()
                }
                Err(err) => {
                    tracing::warn!(event="cockpit_watch_failed",error=%err);
                    self.changed.send_replace(());
                    None
                }
            };
            let Some(g) = job else {
                let _ = timeout(self.policy.poll, self.work.notified()).await;
                continue;
            };
            let started = Instant::now();
            let (s, work) = (self.clone(), g.clone());
            let status = blocking(move || s.execute(&work)).await;
            let failed = status.is_err();
            {
                let mut out = g.output();
                if let Err(e) = status {
                    tracing::warn!(event="cockpit_compute_failed",names=?g.names,error=%e);
                    out.failure = Some(match e {
                        Error::Http { status, message } => Failure::Http(status.as_u16(), message),
                        Error::StoreChanged(message) => Failure::StoreChanged(message),
                        e => Failure::Internal(Fault::of(&e)),
                    });
                }
                out.done = true;
            }
            if let Some(slot) = self.queue().slots.get_mut(&g.query) {
                if failed {
                    slot.failed = Some(Instant::now());
                }
                slot.trim();
            }
            self.changed.send_replace(());
            tracing::info!(event="cockpit_computed",names=?g.names,now=g.now,duration_ms=started.elapsed().as_millis() as u64);
        }
        self.watcher
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
    }
    fn execute(&self, g: &Generation) -> Result<()> {
        // Label before opening the computation's transaction. Commits after
        // this point make the result ineligible for a newer request.
        let v = self.version()?;
        g.output().version = Some(v.all);
        let now = g.now.max((self.clock)() as i64);
        (self.compute)(
            &self.cfg,
            &self.pulse,
            &g.query,
            &g.names,
            now,
            &mut |event| {
                match event {
                    Event::Expires(ts) => g.output().expires = Some(ts.max(now + 1)),
                    Event::Part(name, part) => {
                        g.output().parts.insert(name, Arc::new(part));
                    }
                }
                self.changed.send_replace(());
            },
        )
    }
}
impl Cache {
    pub fn new(
        cfg: Config,
        pulse: Pulse,
        clock: Clock,
        public: bool,
        compute: impl Fn(&Config, &Pulse, &PlanQuery, &[Name], i64, &mut dyn FnMut(Event)) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            worker: Mutex::default(),
            shared: Arc::new(Shared {
                cfg,
                pulse,
                clock,
                policy: Policy::new(public),
                compute: Box::new(compute),
                queue: Mutex::default(),
                watcher: Mutex::default(),
                work: Notify::new(),
                changed: watch::channel(()).0,
            }),
        }
    }
    pub fn started(&self) -> bool {
        self.shared.queue().started
    }
    pub fn start(&self) {
        let mut worker = self.worker.lock().unwrap_or_else(|e| e.into_inner());
        let s = &self.shared;
        let mut q = s.queue();
        if q.started || q.stopping {
            return;
        }
        q.started = true;
        // Prime both roles on activation. Queue::touch keeps only the
        // private default page hot after its last visitor has left.
        q.touch(&PlanQuery::default(), &DEFAULT_PAGE, s.policy);
        *worker = Some(tokio::spawn(s.clone().run()));
    }
    pub async fn stop(&self) {
        self.shared.stop();
        let task = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(task) = task {
            let _ = task.await;
        }
    }
    pub fn forget_previous(&self) {
        self.shared.forget_previous();
    }
    pub async fn preload(&self, query: &PlanQuery, names: &[Name], now: i64) -> Result<()> {
        let s = &self.shared;
        if !s.queue().started {
            return Ok(());
        }
        let v = s.read().await?;
        let mut q = s.queue();
        if !q.stopping {
            q.touch(query, names, s.policy);
            if q.slots[query].ready() {
                q.target(query, names, v, now, s.policy);
                s.work.notify_one();
            }
        }
        Ok(())
    }
    pub async fn get(
        &self,
        query: &PlanQuery,
        names: &[Name],
        now: i64,
        wait: Option<Duration>,
    ) -> Result<Served> {
        let s = &self.shared;
        let direct = {
            let mut q = s.queue();
            if q.stopping {
                return Err(Error::http(503, STOPPING));
            }
            if !q.started {
                q.seq += 1;
                Some(q.seq)
            } else {
                None
            }
        };
        if let Some(generation) = direct {
            let (s, query, names) = (
                s.clone(),
                query.clone(),
                ORDER
                    .into_iter()
                    .filter(|n| names.contains(n))
                    .collect::<Vec<_>>(),
            );
            return blocking(move || {
                let mut parts = BTreeMap::new();
                (s.compute)(&s.cfg, &s.pulse, &query, &names, now, &mut |e| {
                    if let Event::Part(n, p) = e {
                        parts.insert(n, Arc::new(p));
                    }
                })?;
                Ok(Served {
                    parts,
                    computed_at: now,
                    fresh: true,
                    generation,
                })
            })
            .await;
        }
        let mut rx = s.changed.subscribe();
        let start = Instant::now();
        let mut target: Option<Arc<Generation>> = None;
        loop {
            let v = s.read().await?;
            let left = {
                let mut q = s.queue();
                if q.stopping {
                    return Err(Error::http(503, STOPPING));
                }
                if let Some(g) = &target
                    && let Some(failure) = &g.output().failure
                {
                    return Err(match failure {
                        Failure::Http(status, msg) => Error::http(*status, msg.clone()),
                        Failure::StoreChanged(msg) => Error::StoreChanged(msg),
                        Failure::Internal(fault) => Error::Computed(fault.clone()),
                    });
                }
                let g = match &target {
                    Some(g) if g.seq > q.cutoff && g.current(v.all, now) => g.clone(),
                    _ => q.target(query, names, v, now, s.policy),
                };
                if let Some(result) = g.serves(names, true) {
                    return Ok(result);
                }
                target = Some(g);
                s.work.notify_one();
                let previous = q
                    .slots
                    .get(query)
                    .into_iter()
                    .flat_map(|slot| slot.results.iter().rev())
                    .filter(|g| {
                        g.seq > q.cutoff && (0..=PREVIOUS_S).contains(&now.saturating_sub(g.now))
                    })
                    .find_map(|g| g.serves(names, false));
                let limit = if previous.is_some() {
                    wait.unwrap_or(s.policy.patience)
                } else {
                    NO_RESULT
                };
                let left = limit.saturating_sub(start.elapsed());
                if left.is_zero() {
                    return previous.ok_or_else(|| {
                        Error::http(503, "No cockpit result within the time limit")
                    });
                }
                left
            };
            let _ = timeout(left, rx.changed()).await;
        }
    }
}
impl Drop for Cache {
    fn drop(&mut self) {
        self.shared.stop();
    }
}

#[cfg(test)]
mod tests;
