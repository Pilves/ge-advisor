//! Per-account arrival history, collector status and stream notifications.
//! Each subscriber tracks the last version of each topic it consumed. A burst can
//! coalesce, but a slow page never loses a topic to a bounded event queue.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};

use serde::{Deserialize, Serialize};
use tokio::sync::watch;

pub const WINDOW_S: f64 = 3600.0;
pub const LINK_PERIODS: f64 = 2.0;
pub const LINK_SLACK_S: f64 = 5.0;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Link {
    pub ok: bool,
    pub at: f64,
    pub every: i64,
    pub since: Option<i64>,
    pub read_at: Option<f64>,
    pub error: Option<String>,
    pub error_at: Option<f64>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CollectorReport {
    pub ok: bool,
    pub every: i64,
    pub read: bool,
    pub since: Option<i64>,
    pub error: Option<String>,
}

#[derive(Default, Debug)]
struct History {
    arrivals: BTreeMap<String, VecDeque<(f64, bool)>>,
    errors: BTreeMap<String, (f64, String)>,
    links: BTreeMap<String, Link>,
    changed: BTreeMap<&'static str, f64>,
}

#[derive(Clone, Copy)]
enum Topic {
    Prices,
    Bridge,
    Link,
    Ignored,
}

const TOPICS: [&str; 4] = ["prices", "bridge", "link", "ignored"];
type Versions = [u64; TOPICS.len()];

#[derive(Default, Clone, Debug)]
pub struct Pulse {
    history: Arc<Mutex<History>>,
    versions: watch::Sender<Versions>,
}

impl Pulse {
    fn history(&self) -> MutexGuard<'_, History> {
        self.history.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn notify(&self, topic: Topic) {
        self.versions.send_modify(|current| {
            let version = &mut current[topic as usize];
            *version = version.wrapping_add(1);
        });
    }

    pub fn record(&self, feed: &str, at: f64, changed: bool) {
        let topic = match feed {
            _ if !changed => Topic::Link,
            "latest" | "5m" | "1h" => Topic::Prices,
            "snapshot" | "events" | "bank" | "fu" => Topic::Bridge,
            "stream" | "timer" => Topic::Link,
            _ => {
                tracing::warn!(feed, event = "unknown_pulse_feed");
                return;
            }
        };
        {
            let mut state = self.history();
            let arrivals = state.arrivals.entry(feed.to_owned()).or_default();
            arrivals.push_back((at, changed));
            while arrivals.front().is_some_and(|(t, _)| *t < at - WINDOW_S) {
                arrivals.pop_front();
            }
            if changed {
                state.changed.insert(TOPICS[topic as usize], at);
            }
        }
        self.notify(topic);
    }

    pub fn holding_preference_changed(&self) {
        self.notify(Topic::Bridge);
    }

    pub fn ignored_items_changed(&self) {
        self.notify(Topic::Ignored);
    }

    pub fn fail(&self, feed: &str, at: f64, error: impl Into<String>) {
        self.history()
            .errors
            .insert(feed.to_owned(), (at, error.into()));
    }

    pub fn report(&self, mode: &str, at: f64, report: CollectorReport) {
        let CollectorReport {
            ok,
            every,
            read,
            since,
            error,
        } = report;
        {
            let mut state = self.history();
            let prior = state.links.get(mode);
            let link = Link {
                ok,
                at,
                every,
                since: if ok { since } else { None },
                read_at: if read {
                    Some(at)
                } else {
                    prior.and_then(|l| l.read_at)
                },
                error: if ok {
                    prior.and_then(|l| l.error.clone())
                } else {
                    error.clone()
                },
                error_at: if ok {
                    prior.and_then(|l| l.error_at)
                } else {
                    Some(at)
                },
            };
            state.links.insert(mode.to_owned(), link);
        }
        if !ok {
            self.fail(
                mode,
                at,
                error
                    .filter(|e| !e.is_empty())
                    .unwrap_or_else(|| "down".into()),
            );
        }
        self.record(mode, at, false);
    }

    pub fn arrivals(&self, feed: &str, since: f64) -> Vec<(f64, bool)> {
        self.history()
            .arrivals
            .get(feed)
            .into_iter()
            .flatten()
            .copied()
            .filter(|(at, _)| *at >= since)
            .collect()
    }

    pub fn last_error(&self, feed: &str) -> Option<(f64, String)> {
        self.history().errors.get(feed).cloned()
    }

    pub fn link(&self, mode: &str) -> Option<Link> {
        self.history().links.get(mode).cloned()
    }

    pub fn link_up(&self, mode: &str, now: f64) -> bool {
        self.history().links.get(mode).is_some_and(|link| {
            link.ok && now - link.at <= LINK_PERIODS * link.every as f64 + LINK_SLACK_S
        })
    }

    pub fn changed_at(&self, topic: &str) -> Option<f64> {
        self.history().changed.get(topic).copied()
    }

    pub fn subscribe(&self) -> Subscriber {
        let mut rx = self.versions.subscribe();
        let consumed = *rx.borrow_and_update();
        Subscriber { rx, consumed }
    }

    pub fn take(&self, subscriber: &mut Subscriber) -> BTreeSet<&'static str> {
        let latest = *subscriber.rx.borrow_and_update();
        let old = std::mem::replace(&mut subscriber.consumed, latest);
        TOPICS
            .into_iter()
            .enumerate()
            .filter_map(|(i, topic)| (old[i] != latest[i]).then_some(topic))
            .collect()
    }
}

/// Dropping a subscription automatically unregisters it, including on cancellation.
pub struct Subscriber {
    rx: watch::Receiver<Versions>,
    consumed: Versions,
}

impl Subscriber {
    /// Cancel-safe for stream timeouts. Notifications are retained until Pulse::take.
    pub async fn wake(&mut self) -> Result<(), watch::error::RecvError> {
        if *self.rx.borrow() != self.consumed {
            return Ok(());
        }
        self.rx.changed().await
    }
}
