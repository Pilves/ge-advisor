//! Shared feed deadlines for the live status strip and Data health.
//! A logged-out snapshot is a last-seen plan and has no stale deadline.
use ge_core::pynum::round_ndigits;
use ge_ledger::{Fields, ge_bridge, ge_events};
use ge_store::{
    config::Config,
    db::row_value,
    market::{self, Period},
    pulse::Pulse,
    quality,
};
use rusqlite::{Connection, OptionalExtension};
use serde::Serialize;
use serde_json::{Value, json};

use crate::Result;

pub const GRACE_S: i64 = 10;
pub const TIMER_PERIOD_S: i64 = 60;
pub const FRESH: &str = "fresh";
pub const LATE: &str = "late";
pub const STALE: &str = "stale";
pub const NONE: &str = "none";

#[derive(Clone, Debug, Serialize, Default)]
pub struct Feed {
    pub key: &'static str,
    pub synced: Option<i64>,
    pub data_at: Option<i64>,
    pub due: Option<i64>,
    pub late_at: Option<i64>,
    pub stale_at: Option<i64>,
}

impl Feed {
    fn empty(key: &'static str) -> Self {
        Self {
            key,
            ..Default::default()
        }
    }
    pub fn state(&self, now: f64) -> &'static str {
        if self.synced.is_none() {
            NONE
        } else if self.stale_at.is_some_and(|t| now > t as f64) {
            STALE
        } else if self.late_at.is_some_and(|t| now > t as f64) {
            LATE
        } else {
            FRESH
        }
    }
    fn severity(&self, now: f64) -> u8 {
        match self.state(now) {
            STALE => 3,
            LATE => 2,
            FRESH => 1,
            _ => 0,
        }
    }
}

pub fn latest_feed(last_ok: Option<i64>, poll_s: i64) -> Feed {
    let Some(last) = last_ok else {
        return Feed::empty("latest");
    };
    let due = last + poll_s;
    Feed {
        key: "latest",
        synced: last_ok,
        data_at: last_ok,
        due: Some(due),
        late_at: Some(due + GRACE_S),
        stale_at: Some(last + 3 * poll_s),
    }
}

pub fn bucket_feed(
    period: Period,
    newest: Option<i64>,
    fetched_at: Option<i64>,
    cfg: &Config,
) -> Result<Feed> {
    let key = period.as_str();
    let Some(ts) = newest else {
        return Ok(Feed::empty(key));
    };
    let due = ts + 2 * period.seconds() + quality::first_delay_s(period, cfg);
    Ok(Feed {
        key,
        synced: Some(fetched_at.unwrap_or(ts + period.seconds())),
        data_at: newest,
        due: Some(due),
        late_at: Some(due + cfg.empty_retry_s + GRACE_S),
        stale_at: Some(ts + quality::bucket_stale_after_s(key, cfg)?),
    })
}

pub fn game_feed(ge: Option<&Value>, contact: Option<i64>, every: i64) -> Feed {
    let Some(ge) = ge else {
        return Feed::empty("game");
    };
    let (checked, saved) = (ge.int("checked_at"), ge.int("saved_at"));
    let synced = checked.max(contact.unwrap_or(0));
    let due = synced + every;
    Feed {
        key: "game",
        synced: Some(synced),
        data_at: Some(saved),
        due: Some(due),
        late_at: Some(due + GRACE_S),
        stale_at: ge
            .yes("logged_in")
            .then_some(checked.min(saved) + ge_bridge::MAX_AGE),
    }
}

pub fn strip_view(prices: &[Feed; 3], game: &Feed, ge: Option<&Value>, now: f64) -> Value {
    // Five-minute prices lead ties among late or stale feeds. For an
    // all-fresh strip show the more frequent latest-trade poll's age.
    let mut shown = &prices[0];
    for candidate in &prices[1..] {
        if candidate.severity(now) > shown.severity(now) {
            shown = candidate;
        }
    }
    let state = shown.state(now);
    let fresh = matches!(state, FRESH | NONE);
    if fresh
        && let Some(poll) = prices
            .iter()
            .find(|f| f.key == "latest" && f.synced.is_some_and(|t| t != 0))
    {
        shown = poll;
    }
    let label = |key: &str| match key {
        "latest" => "Latest trades",
        "1h" => "Hourly prices",
        _ => "Prices",
    };
    let mut synced = json!({});
    let mut alerts = vec![];
    for f in prices {
        synced[f.key] = json!(f.synced);
        if f.state(now) != STALE {
            continue;
        }
        if f.key == "latest"
            && !ge.is_some_and(|s| {
                s.yes("logged_in") || s.list("slots").iter().any(|slot| slot["state"] != "EMPTY")
            })
        {
            continue;
        }
        let consequence = match f.key {
            "latest" => "offer checks use older trades",
            "1h" => "baselines lag",
            _ => "buy advice paused",
        };
        alerts.push(json!({"text":label(f.key),"since":f.data_at,"then":consequence}));
    }
    let price_entry = json!({"label":if fresh{"Prices"}else{label(shown.key)},"since":shown.data_at,"state":state,
        "late_at":prices.iter().filter_map(|f|f.late_at).min(),"stale_at":prices.iter().filter_map(|f|f.stale_at).min(),
        "synced":synced});
    let game_state = game.state(now);
    let game_entry = json!({"state":game_state,"last_contact":game.synced,"late_at":game.late_at,"stale_at":game.stale_at,
        "logged_in":ge.is_some_and(|s|s.yes("logged_in")),"saved_at":ge.map(|s|s.int("saved_at"))});
    if game_state == STALE {
        alerts.push(
            json!({"text":"Game state","since":game.data_at,"then":"offers shown as last seen"}),
        );
    }
    json!({"prices":price_entry,"game":game_entry,"alerts":alerts})
}

fn bucket(
    conn: &Connection,
    period: Period,
    now: f64,
    cfg: &Config,
    newest: Option<i64>,
) -> Result<Feed> {
    let newest = match newest {
        Some(t) => Some(t),
        None => quality::newest_usable_bucket(conn, period.as_str(), now, cfg)?,
    };
    let fetched = conn
        .prepare_cached("SELECT fetched_at FROM fetch_log WHERE endpoint=? AND ts=?")?
        .query_row((period.as_str(), newest), |r| r.get(0))
        .optional()?;
    bucket_feed(period, newest, fetched, cfg)
}

pub fn game_link(pulse: &Pulse, now: f64) -> (Option<&'static str>, i64) {
    for mode in ["stream", "timer"] {
        if pulse.link_up(mode, now)
            && let Some(link) = pulse.link(mode)
        {
            return (Some(mode), link.every);
        }
    }
    (
        None,
        pulse.link("timer").map_or(TIMER_PERIOD_S, |s| s.every),
    )
}

#[derive(Debug, Serialize)]
pub struct Feeds {
    pub prices: [Feed; 3],
    pub game: Feed,
    pub ge: Option<Value>,
    pub via: Option<&'static str>,
    pub every: i64,
    pub cursor: Option<Value>,
}

pub fn read(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    pulse: &Pulse,
    ge: Option<&Value>,
    newest_5m: Option<i64>,
) -> Result<Feeds> {
    let poll = market::get_poll_state(conn, "latest")?;
    let ge = if let Some(view) = ge {
        Some(view.clone())
    } else {
        ge_bridge::load(conn, now)?
    };
    let cursor = conn
        .query_row("SELECT * FROM ge_bridge_event_cursor", [], row_value)
        .optional()?;
    let contact = ge
        .as_ref()
        .and_then(|s| s["checked_at"].as_i64())
        .max(cursor.as_ref().and_then(|s| s["updated_at"].as_i64()));
    let (via, every) = game_link(pulse, now as f64);
    let prices = [
        bucket(conn, Period::FiveMin, now as f64, cfg, newest_5m)?,
        latest_feed(poll.and_then(|s| s.last_ok_at), cfg.latest_poll_s),
        bucket(conn, Period::OneHour, now as f64, cfg, None)?,
    ];
    Ok(Feeds {
        prices,
        game: game_feed(ge.as_ref(), contact, every),
        ge,
        via,
        every,
        cursor,
    })
}

pub fn strip(
    conn: &Connection,
    now: i64,
    cfg: &Config,
    pulse: &Pulse,
    ge: Option<&Value>,
    newest_5m: Option<i64>,
) -> Result<Value> {
    let feeds = read(conn, now, cfg, pulse, ge, newest_5m)?;
    Ok(strip_view(
        &feeds.prices,
        &feeds.game,
        feeds.ge.as_ref(),
        now as f64,
    ))
}

fn failure(conn: &Connection, pulse: &Pulse, names: &[&str]) -> Result<Value> {
    let latest = names
        .iter()
        .filter_map(|name| pulse.last_error(name))
        .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    if let Some((at, error)) = latest {
        return Ok(json!({"at":at as i64,"error":error}));
    }
    for &name in names {
        if let Some(text) = market::get_poll_state(conn, name)?
            .and_then(|p| p.last_error)
            .filter(|s| !s.is_empty())
        {
            return Ok(json!({"at":null,"error":text}));
        }
    }
    Ok(Value::Null)
}

fn fetches(conn: &Connection, period: &str, since: i64) -> Result<Vec<(f64, bool)>> {
    Ok(conn
        .prepare_cached(
            "SELECT fetched_at,n_items FROM fetch_log WHERE endpoint=? AND fetched_at>=?
        ORDER BY fetched_at",
        )?
        .query_map((period, since), |r| {
            Ok((r.get(0)?, r.get::<_, i64>(1)? > 0))
        })?
        .collect::<rusqlite::Result<_>>()?)
}

pub fn timeline_ticks(arrivals: &[(f64, bool)], since: f64, width: i64) -> Vec<(f64, bool)> {
    arrivals
        .iter()
        .filter(|(t, _)| *t >= since && *t <= since + 3600.)
        .map(|&(t, changed)| {
            (
                round_ndigits((t - since) / 3600. * width as f64, 1),
                changed,
            )
        })
        .collect()
}

pub fn pipeline(conn: &Connection, now: i64, cfg: &Config, pulse: &Pulse) -> Result<Value> {
    let feeds = read(conn, now, cfg, pulse, None, None)?;
    let since = now - 3600;
    let row = |feed: &Feed, name: &str, source: &str, cadence: String, failed: Value| {
        json!({
            "key":feed.key,"name":name,"source":source,"cadence":cadence,"feed":feed,
            "state":feed.state(now as f64),"failure":failed,
        })
    };
    let prefix = if feeds.via == Some("stream") {
        "as it changes; "
    } else {
        ""
    };
    let rows = [
        row(
            &feeds.prices[1],
            "Latest trades",
            "OSRS Wiki /latest",
            format!("every {} s", cfg.latest_poll_s),
            failure(conn, pulse, &["latest"])?,
        ),
        row(
            &feeds.prices[0],
            "5-minute prices",
            "OSRS Wiki /5m",
            format!("each bucket, {} s after it closes", cfg.first_delay_5m_s),
            failure(conn, pulse, &["5m"])?,
        ),
        row(
            &feeds.prices[2],
            "Hourly prices",
            "OSRS Wiki /1h",
            format!("each hour, {} s after it closes", cfg.first_delay_1h_s),
            failure(conn, pulse, &["1h"])?,
        ),
        row(
            &feeds.game,
            "Game state",
            "GE Bridge on bench",
            format!("{prefix}every {} s at least", feeds.every),
            failure(conn, pulse, &["stream", "timer"])?,
        ),
    ];
    let fu = conn
        .query_row("SELECT checked_at FROM fu_snapshot WHERE id=1", [], |r| {
            r.get::<_, i64>(0)
        })
        .optional()?;
    let bank = conn
        .query_row(
            "SELECT saved_at,checked_at FROM bank_snapshot WHERE id=1",
            [],
            row_value,
        )
        .optional()?;
    let last_event = conn
        .query_row(
            "SELECT t_ms / 1000 AS t,type FROM ge_bridge_events ORDER BY event_id DESC LIMIT 1",
            [],
            row_value,
        )
        .optional()?;
    let mut events = conn
        .prepare_cached("SELECT DISTINCT received_at FROM ge_bridge_events WHERE received_at>=?")?
        .query_map([since], |r| Ok((r.get::<_, f64>(0)?, true)))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let arrivals = |feed: &str| pulse.arrivals(feed, since as f64);
    events.extend(arrivals("events"));
    events.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    events.dedup();
    let timeline = [
        ("Latest trades", arrivals("latest")),
        ("5-minute prices", fetches(conn, "5m", since)?),
        ("Hourly prices", fetches(conn, "1h", since)?),
        ("Game state", arrivals("snapshot")),
        ("Game events", events),
        ("Stream", arrivals("stream")),
        ("Timer", arrivals("timer")),
    ]
    .map(|(name, data)| json!({"name":name,"ticks":timeline_ticks(&data,since as f64,600)}));
    Ok(
        json!({"now":now,"rows":rows,"via":feeds.via,"stream":pulse.link("stream"),
        "stream_up":pulse.link_up("stream",now as f64),"timer":pulse.link("timer"),"timer_up":pulse.link_up("timer",now as f64),
        "fu_checked":fu,"ge":feeds.ge,"bank":bank,"bank_stale_after":ge_bridge::BANK_CASH_MAX_AGE,
        "cursor":feeds.cursor,"ledger_current":ge_events::active(conn)?,"last_event":last_event,
        "timeline":timeline,"since":since}),
    )
}

pub fn fmt_ago(seconds: Option<f64>) -> String {
    crate::format::ago(seconds)
}
