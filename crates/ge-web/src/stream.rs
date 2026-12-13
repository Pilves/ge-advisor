//! Server-sent events. A private dashboard follows its ingester's pulse. Public
//! browsers also need a read-only watcher because their ingester is a separate process.
use crate::{AppState, Result, blocking};
use async_stream::stream;
use axum::{
    body::Body,
    extract::State,
    http::header,
    response::{IntoResponse, Response},
};
use ge_ledger::{ge_bridge, holding_watch};
use ge_store::{config::Config, db, ignore_list, pulse::Pulse};
use rusqlite::{Connection, OptionalExtension};
use serde_json::Value;
use std::{collections::BTreeSet, convert::Infallible, sync::Arc, time::Duration};
use tokio::time::{Instant, sleep, timeout};

const DEBOUNCE: Duration = Duration::from_secs(1);
const PING: Duration = Duration::from_secs(15);
const CHECK: Duration = Duration::from_secs(1);
const RETRY: &str = "retry: 3000\n\n";
const HEARTBEAT: &str = "event: ping\ndata: \n\n";

fn response(body: Body) -> Response {
    (
        [
            (header::CONTENT_TYPE, "text/event-stream; charset=utf-8"),
            (header::CACHE_CONTROL, "no-store"),
            (header::HeaderName::from_static("x-accel-buffering"), "no"),
        ],
        body,
    )
        .into_response()
}
fn sync(topics: BTreeSet<&'static str>) -> String {
    let names = topics
        .into_iter()
        .map(|s| format!("{s:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!("event: sync\ndata: [{names}]\n\n")
}
fn messages(pulse: Pulse, debounce: Duration, ping: Duration) -> Body {
    let mut sub = pulse.subscribe();
    Body::from_stream(stream! {
        yield Ok::<_,Infallible>(RETRY.to_owned());
        loop{
            match timeout(ping,sub.wake()).await{
                Err(_)=>{yield Ok(HEARTBEAT.to_owned());continue;}
                Ok(Err(_))=>break,
                Ok(Ok(()))=>{}
            }
            sleep(debounce).await;
            let topics=pulse.take(&mut sub);
            if !topics.is_empty(){yield Ok(sync(topics));}
        }
    })
}
pub(crate) async fn private(State(state): State<AppState>) -> Response {
    response(messages(state.pulse.clone(), DEBOUNCE, PING))
}
#[derive(PartialEq)]
struct Game {
    saved: i64,
    checked: i64,
    payload: String,
}
impl Game {
    fn current(&self, now: i64) -> bool {
        ge_bridge::times_current(self.saved, self.checked, now)
    }
}
#[derive(PartialEq)]
pub(crate) struct Snapshot {
    game: Option<Game>,
    other: Vec<Option<Value>>,
    preferences: Vec<(i64, String)>,
    pub(crate) ignored: BTreeSet<i64>,
}
impl Snapshot {
    pub(crate) fn read(conn: &Connection) -> Result<Self> {
        let game=conn.query_row("SELECT saved_at,checked_at,json_remove(data_json,'$.saved_at') FROM ge_bridge_snapshot WHERE id=1",[],|r|Ok(Game{saved:r.get(0)?,checked:r.get(1)?,payload:r.get(2)?})).optional()?;
        let mut other = vec![];
        for table in ["ge_bridge_event_cursor", "bank_snapshot", "fu_snapshot"] {
            other.push(
                conn.query_row(
                    &format!("SELECT * FROM {table} WHERE id=1"),
                    [],
                    db::row_value,
                )
                .optional()?,
            );
        }
        Ok(Self {
            game,
            other,
            preferences: holding_watch::saved_entries(conn)?,
            ignored: ignore_list::ids(conn)?,
        })
    }
    pub(crate) fn same_content(&self, new: &Self) -> bool {
        self.other == new.other
            && self.preferences == new.preferences
            && self.ignored == new.ignored
            && self.game.as_ref().map(|g| &g.payload) == new.game.as_ref().map(|g| &g.payload)
    }
    fn bridge_topic(&self, new: &Self, now: i64) -> Option<&'static str> {
        if self.other == new.other && self.preferences == new.preferences && self.game == new.game {
            return None;
        }
        if self.other == new.other
            && self.preferences == new.preferences
            && let (Some(a), Some(b)) = (&self.game, &new.game)
            && a.payload == b.payload
            && a.current(now) == b.current(now)
        {
            return Some("link");
        }
        Some("bridge")
    }
}
pub(crate) fn versions(c: &Connection) -> rusqlite::Result<(i64, i64)> {
    Ok((
        c.query_row("PRAGMA main.data_version", [], |r| r.get(0))?,
        c.query_row("PRAGMA market.data_version", [], |r| r.get(0))?,
    ))
}
struct Watcher {
    conn: Connection,
    versions: (i64, i64),
    snapshot: Snapshot,
}
impl Watcher {
    fn new(cfg: &Config) -> Result<Self> {
        let conn = db::account_connection(cfg)?;
        conn.execute_batch("PRAGMA query_only=ON;PRAGMA busy_timeout=100;")?;
        Ok(Self {
            versions: versions(&conn)?,
            snapshot: Snapshot::read(&conn)?,
            conn,
        })
    }
    fn update(&mut self, now: i64) -> Result<BTreeSet<&'static str>> {
        let next = versions(&self.conn)?;
        let mut topics = BTreeSet::new();
        if self.versions.0 != next.0 {
            let snapshot = Snapshot::read(&self.conn)?;
            if self.snapshot.ignored != snapshot.ignored {
                topics.insert("ignored");
            }
            if let Some(topic) = self.snapshot.bridge_topic(&snapshot, now) {
                topics.insert(topic);
            }
            self.snapshot = snapshot;
        }
        if self.versions.1 != next.1 {
            topics.insert("prices");
        }
        self.versions = next;
        Ok(topics)
    }
}
type Check = Arc<dyn Fn() -> bool + Send + Sync>;
async fn permitted(check: &Check) -> bool {
    let check = check.clone();
    tokio::task::spawn_blocking(move || check())
        .await
        .unwrap_or(false)
}

pub(crate) async fn account_messages(
    state: AppState,
    authorized: Check,
    live: Check,
) -> Result<Response> {
    let cfg = state.cfg.clone();
    let mut sub = state.pulse.subscribe();
    let mut watcher = blocking(move || Watcher::new(&cfg)).await?;
    let body = Body::from_stream(stream! {
        let mut next=Instant::now()+PING;
        yield Ok::<_,Infallible>(RETRY.to_owned());
        loop{
            let _=timeout(CHECK,sub.wake()).await;
            if !live(){break;}
            let mut topics=state.pulse.take(&mut sub);
            if Instant::now()>=next{
                if !permitted(&authorized).await{break;}
                next=Instant::now()+PING;
                yield Ok(HEARTBEAT.to_owned());
            }
            // Keep the connection alive between checks. SQLite data_version is
            // meaningful only across successive reads by that same connection.
            let now=state.now();
            let Ok((back,result))=tokio::task::spawn_blocking(move ||{
                let result=watcher.update(now);
                (watcher,result)
            }).await else{break;};
            watcher=back;
            match result{
                Ok(changes)=>topics.extend(changes),
                Err(crate::Error::Sqlite(_))=>continue,
                Err(_)=>break,
            }
            if !topics.is_empty(){
                if !live() || !permitted(&authorized).await{break;}
                yield Ok(sync(topics));
            }
        }
    });
    Ok(response(body))
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;
    #[tokio::test]
    async fn private_messages_batch_writes() {
        let pulse = Pulse::default();
        let mut stream = messages(
            pulse.clone(),
            Duration::from_millis(5),
            Duration::from_millis(30),
        );
        assert_eq!(
            stream.frame().await.unwrap().unwrap().into_data().unwrap(),
            RETRY
        );
        pulse.record("5m", 0.0, true);
        pulse.record("snapshot", 1.0, true);
        pulse.record("1h", 2.0, true);
        assert_eq!(
            stream.frame().await.unwrap().unwrap().into_data().unwrap(),
            "event: sync\ndata: [\"bridge\", \"prices\"]\n\n"
        );
        assert_eq!(
            stream.frame().await.unwrap().unwrap().into_data().unwrap(),
            HEARTBEAT
        );
    }
    #[tokio::test]
    async fn public_stream_rechecks_auth() {
        let d = tempfile::tempdir().unwrap();
        let cfg = Config {
            db_path: d.path().join("market.db"),
            ..Config::default()
        };
        db::initialize_storage(&cfg).unwrap();
        let state = AppState::new(
            cfg,
            Arc::new(|| 1.0),
            Pulse::default(),
            None,
            Some("https://example.test".into()),
            false,
        )
        .unwrap();
        let mut stream = account_messages(state.clone(), Arc::new(|| false), Arc::new(|| true))
            .await
            .unwrap()
            .into_body();
        stream.frame().await.unwrap().unwrap();
        state.pulse.record("5m", 1.0, true);
        assert!(stream.frame().await.is_none());
    }
    #[test]
    fn distinguishes_hourly_data_and_offer_heartbeats() {
        let d = tempfile::tempdir().unwrap();
        let cfg = Config {
            db_path: d.path().join("market.db"),
            ..Config::default()
        };
        db::initialize_storage(&cfg).unwrap();
        let mut w = Watcher::new(&cfg).unwrap();
        let c = db::account_connection(&cfg).unwrap();
        c.execute(
            "INSERT INTO ge_bridge_snapshot VALUES(1,1000,1000,?1)",
            [r#"{"saved_at":1000,"slots":[]}"#],
        )
        .unwrap();
        assert_eq!(w.update(1000).unwrap(), BTreeSet::from(["bridge"]));
        c.execute(
            "UPDATE ge_bridge_snapshot SET saved_at=1010, checked_at=1010, data_json=?1",
            [r#"{"saved_at":1010,"slots":[]}"#],
        )
        .unwrap();
        assert_eq!(w.update(1010).unwrap(), BTreeSet::from(["link"]));
        c.execute("UPDATE ge_bridge_snapshot SET data_json='{}'", [])
            .unwrap();
        assert_eq!(w.update(1010).unwrap(), BTreeSet::from(["bridge"]));
        db::market_connection(&cfg, false)
            .unwrap()
            .execute("INSERT INTO latest(item_id,fetched_at) VALUES(1,1010)", [])
            .unwrap();
        assert_eq!(w.update(1010).unwrap(), BTreeSet::from(["prices"]));
    }
}

#[cfg(test)]
mod isolation;
