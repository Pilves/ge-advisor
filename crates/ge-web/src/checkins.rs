//! Private manual visit plans. Market charts may be reused, but the account
//! snapshot and trial evidence are re-read for every plan and every save.

use crate::forms::Form;
use crate::query::{Parameters, Query};
use crate::{AppState, Error, Result, blocking, health};
use axum::{
    Extension, Router,
    extract::{Path, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{Html, IntoResponse, Redirect, Response},
    routing::{get, post},
};
use ge_core::{checkins::HOUR, visit_rank};
use ge_ledger::{ge_bridge, ge_events};
use ge_screen::{
    checkin_account::{self as account, Account, Policy},
    checkin_market::{self as market, Chart, Charts},
    checkin_trial::{self as trial, Term, Trial},
};
use ge_store::{db, settings};
use hmac::{Hmac, Mac};
use jiff::{
    Timestamp, ToSpan,
    tz::{TimeZone, TimeZoneDatabase},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::Sha256;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use subtle::ConstantTimeEq;

const WEIGHTS: &str = "1727079f097202740138ccb86b9e43c3c633580fa90b430224315926511bdf67";
const DEFAULT: &str = "agreement";
const RECIPE: &str = "quartile";

#[derive(Deserialize)]
#[serde(default)]
struct Options {
    layout: String,
    method: String,
    preview: String,
    sizing: String,
    prices: String,
}

impl Parameters for Options {}

impl Default for Options {
    fn default() -> Self {
        Self {
            layout: "twice".into(),
            method: DEFAULT.into(),
            preview: String::new(),
            sizing: "spare".into(),
            prices: "auto".into(),
        }
    }
}

impl Options {
    fn hours(&self) -> Result<&'static [i8]> {
        let invalid = || Error::http(422, "Choose a schedule and ranking from the list.");
        if !matches!(self.method.as_str(), "rule" | "agreement" | "learned")
            || !matches!(self.sizing.as_str(), "spare" | "single")
            || !matches!(self.prices.as_str(), "auto" | "all" | "higher")
        {
            return Err(invalid());
        }
        Ok(match self.layout.as_str() {
            "twice" => &[10, 22],
            "lunch" => &[10, 14, 22],
            "four" => &[10, 14, 18, 22],
            "earlier" => &[8, 22],
            _ => return Err(invalid()),
        })
    }

    fn amount(&self) -> Result<Option<i64>> {
        let bad = || Error::http(422, "Use a positive GP amount such as 14m.");
        if self.preview.chars().count() > 32 {
            return Err(bad());
        }
        if self.preview.is_empty() {
            return Ok(None);
        }
        Ok(Some(
            settings::parse_gp(&self.preview).map_err(|_| bad())?.get(),
        ))
    }
}

#[derive(Serialize)]
struct Schedule {
    at: i64,
    deadline: i64,
    close: i64,
    first: String,
    second: String,
    buy: i64,
    sell: i64,
    off_clock: bool,
}

/// Visit hours are local. Price evidence and the actual time between
/// visits stay in UTC, including nights on which clocks change.
fn schedule(now: i64, zone: &TimeZone, hours: &[i8]) -> ge_screen::Result<Schedule> {
    let at = now.div_euclid(HOUR) * HOUR;
    let today = Timestamp::from_second(at)?.to_zoned(zone.clone()).date();
    let tomorrow = today.tomorrow()?;
    let mut times = vec![];
    for d in 0..=2 {
        let day = today.checked_add(d.days())?;
        for &hour in hours {
            times.push(zone.to_timestamp(day.at(hour, 0, 0, 0))?.as_second());
        }
    }
    let mut future = times.iter().copied().filter(|t| t - at >= 4 * HOUR);
    let invalid = || ge_screen::Error::Corrupt("Missing future visit");
    let deadline = future.next().ok_or_else(invalid)?;
    let close = future.next().ok_or_else(invalid)?;
    let label = |ts| -> ge_screen::Result<String> {
        let local = Timestamp::from_second(ts)?.to_zoned(zone.clone());
        let prefix = if local.date() == today {
            "Today".into()
        } else if local.date() == tomorrow {
            "Tomorrow".into()
        } else {
            local.strftime("%a").to_string()
        };
        Ok(format!("{prefix} {}", local.strftime("%H:%M")))
    };
    Ok(Schedule {
        at,
        deadline,
        close,
        first: label(deadline)?,
        second: label(close)?,
        buy: (deadline - at) / HOUR,
        sell: (close - deadline) / HOUR,
        off_clock: !times.contains(&at),
    })
}

struct Visits {
    charts: Charts,
    secret: Mutex<[u8; 32]>,
    digest: String,
}

struct Snapshot {
    now: i64,
    account: Account,
    target: Value,
    trial: Option<Trial>,
    last: i64,
    count: usize,
}

fn snapshot(
    state: &AppState,
    times: &Schedule,
    zone: &TimeZone,
    hours: &[i8],
    live: bool,
    chart: Option<&Chart>,
) -> Result<Option<Snapshot>> {
    let cfg = &state.cfg;
    let conn = db::account_connection(cfg)?;
    conn.pragma_update(None, "query_only", true)?;
    let tx = conn.unchecked_transaction()?;
    let now = state.now();
    if now.div_euclid(HOUR) * HOUR != times.at {
        return Err(ge_screen::Error::Invalid(
            "The hour changed. Refresh for the new market.".into(),
        )
        .into());
    }
    let (last, count) = if let Some(chart) = chart {
        (chart.last, chart.count)
    } else {
        // Without a confirmed board, serve the paused state immediately.
        // This lets the browser resume GE Bridge sync before a chart scan.
        if account::pause_reason(&tx, ge_bridge::load(&tx, now)?.as_ref(), now)?.is_none() {
            return Ok(None);
        }
        let known = market::receipts(&tx, times.at, now, cfg)?;
        (
            *known.keys().next_back().ok_or("Missing hourly history")?,
            known.len(),
        )
    };
    if !health(&tx, now as f64, cfg)?.0 {
        return Err(
            ge_screen::Error::Invalid("Waiting for fresh price and volume feeds.".into()).into(),
        );
    }
    let deadline = |placed| schedule(placed, zone, hours).map(|times| times.deadline);
    Ok(Some(Snapshot {
        now,
        account: account::account(&tx, now, chart, RECIPE, Some(&deadline))?,
        target: account::benchmark(&tx, now, hours.len() as i64)?,
        trial: live.then(|| trial::view(&tx, now)).transpose()?,
        last,
        count,
    }))
}

struct Page {
    data: Value,
    trial: Option<Trial>,
    terms: Vec<Term>,
    now: i64,
    close: i64,
    expires: Option<i64>,
}

impl Page {
    /// Historical placements are independent of feed health. A stale board
    /// can still show the trial, but it never provides bids or a save token.
    fn trial_only(&mut self, state: &AppState) -> Result<()> {
        let conn = db::account_connection(&state.cfg)?;
        conn.pragma_update(None, "query_only", true)?;
        let tx = conn.unchecked_transaction()?;
        self.trial = Some(trial::view(&tx, self.now)?);
        self.data["target"] = json!({"event_log_current":ge_events::active(&tx)?});
        Ok(())
    }

    fn forms(&mut self, secret: &[u8; 32]) -> Result<()> {
        let Some(trial) = &self.trial else {
            return Ok(());
        };
        self.data["trial"] = serde_json::to_value(trial)?;
        if trial.plans > 0 || trial.invalid {
            let expires = self.now + trial::MAX_AGE;
            self.data["clear_expiry"] = json!(expires);
            self.data["clear_token"] =
                json!(proof(secret, "clear", &trial.version, expires, None, &[])?);
        }
        if !self.terms.is_empty()
            && let Some(expiry) = self.expires
        {
            self.data["track_count"] = json!(self.terms.len());
            // A newer purse can extend a display but cannot silently extend
            // any bid that was already registered by the player.
            let expires = self
                .terms
                .iter()
                .filter_map(|t| trial.active.get(t))
                .fold(expiry, |end, &other| end.min(other));
            self.data["expires"] = json!(expires);
            if self.terms.iter().any(|t| !trial.active.contains_key(t)) {
                self.data["save_token"] = json!(proof(
                    secret,
                    "save",
                    &trial.version,
                    expires,
                    Some(self.close),
                    &self.terms
                )?);
            }
        }
        Ok(())
    }
}

fn plan(state: &AppState, visits: &Visits, options: &Options) -> Result<Page> {
    let hours = options.hours()?;
    let preview = options.amount()?;
    let now = state.now();
    let cfg = &state.cfg;
    let zone = TimeZoneDatabase::bundled().get(&cfg.display_tz)?;
    let times = schedule(now, &zone, hours)?;
    let model = market::weights(cfg.checkin_dir.as_deref(), &visits.digest, now);
    let fallback = visit_rank::LEARNED.contains(&options.method.as_str()) && model.is_none();
    let method = if fallback {
        "rule"
    } else {
        options.method.as_str()
    };
    // Values have already been checked against the fixed choices above.
    let live_url = format!(
        "/check-ins?layout={}&method={method}&sizing={}&prices={}",
        options.layout, options.sizing, options.prices
    );
    let mut page = Page {
        now,
        trial: None,
        terms: vec![],
        expires: None,
        close: times.close,
        data: json!({
            "now":now,"layout":options.layout,"times":times,"zone":cfg.display_tz,
            "method":method,"methods":{"rule":"Price history","agreement":"History + ML","learned":"ML"},
            "sizing":options.sizing,"sizes":{"spare":"Allow resets","single":"One limit"},
            "preview":preview,"prices":options.prices,"price_options":{"auto":"Auto","all":"All prices","higher":"50 GP and up"},
            "fallback":fallback,"has_model":model.is_some(),"digest":&visits.digest[..12],
            "live_url":live_url,"slots":if settings::load_params("session").members{8}else{3},
        }),
    };
    let read = || -> Result<(Snapshot, Option<Arc<Chart>>)> {
        if preview.is_none()
            && let Some(paused) = snapshot(state, &times, &zone, hours, true, None)?
        {
            return Ok((paused, None));
        }
        // Re-open the account AFTER the slower public history scan. A bid
        // placed while it ran has already committed the player's purse.
        let chart = visits
            .charts
            .get(cfg, now, times.buy, times.sell, &[RECIPE])?;
        let current = snapshot(state, &times, &zone, hours, preview.is_none(), Some(&chart))?
            .ok_or("Missing account snapshot")?;
        Ok((current, Some(chart)))
    };
    let (snapshot, chart) = match read() {
        Ok(result) => result,
        Err(Error::Screen(ge_screen::Error::Invalid(message))) => {
            page.data["error"] = json!(message);
            return Ok(page);
        }
        Err(
            Error::Sqlite(_)
            | Error::Store(ge_store::Error::Sqlite(_))
            | Error::Ledger(ge_ledger::Error::Sqlite(_))
            | Error::Screen(
                ge_screen::Error::Sqlite(_)
                | ge_screen::Error::Store(ge_store::Error::Sqlite(_))
                | ge_screen::Error::Ledger(ge_ledger::Error::Sqlite(_)),
            ),
        ) => {
            page.data["error"] = json!("The exchange database is temporarily unavailable.");
            return Ok(page);
        }
        Err(err) => return Err(err),
    };
    page.now = snapshot.now;
    page.trial = snapshot.trial;
    page.data["now"] = json!(page.now);
    page.data["account"] = serde_json::to_value(&snapshot.account)?;
    page.data["target"] = snapshot.target;
    page.data["chart"] = json!({"last":snapshot.last,"count":snapshot.count});
    if let Some(chart) = chart {
        let skip_cheap = options.prices == "higher"
            || (options.prices == "auto" && page.trial.as_ref().is_some_and(|t| t.step_down));
        let policy = Policy {
            method,
            model: model.as_ref(),
            preview,
            sizing: &options.sizing,
            seconds: times.buy * HOUR,
            skip_cheap,
        };
        let picks = account::buy_plan(&chart, &snapshot.account, policy)?;
        let spent = i64::try_from(picks.iter().map(|p| p.cost()).sum::<i128>())
            .map_err(|_| Error::Overflow)?;
        let expanded = picks.iter().any(|p| p.qty > p.limit);
        let items: BTreeMap<_, _> = snapshot
            .account
            .tasks
            .iter()
            .map(|t| t.item)
            .chain(picks.iter().map(|o| o.ticket().item_id))
            .filter_map(|id| chart.items.get(&id).map(|item| (id, item)))
            .collect();
        page.data["chart"]["items"] = serde_json::to_value(items)?;
        page.data["picks"] = Value::Array(
            picks
                .iter()
                .map(|p| json!({"ticket":p.ticket(),"cost":p.cost(),"qty":p.qty,"limit":p.limit}))
                .collect(),
        );
        page.data["spent"] = json!(spent);
        page.data["skip_cheap"] = json!(skip_cheap);
        page.data["expanded"] = json!(expanded);
        if preview.is_none() {
            let expiry = page.now + trial::MAX_AGE;
            page.expires = Some(
                expiry
                    .min(chart.at + HOUR)
                    .min(snapshot.account.expires.unwrap_or(expiry)),
            );
            if !skip_cheap
                && options.layout == "twice"
                && method == DEFAULT
                && options.sizing == "spare"
                && page.trial.as_ref().is_some_and(|t| t.can_save)
            {
                page.terms = trial::suggestions(&picks);
            }
        }
        page.data["expires"] = json!(page.expires);
    }
    Ok(page)
}

fn proof(
    secret: &[u8; 32],
    action: &str,
    version: &str,
    expires: i64,
    deadline: Option<i64>,
    terms: &[Term],
) -> Result<String> {
    let payload = serde_json::to_vec(&(action, version, expires, deadline, terms))?;
    let mut mac = Hmac::<Sha256>::new_from_slice(secret).expect("fixed HMAC key");
    mac.update(&payload);
    Ok(format!("{:x}", mac.finalize().into_bytes()))
}

fn private(mut response: Response, trial: bool) -> Response {
    let headers = response.headers_mut();
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("private, no-store"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static(if trial { "same-origin" } else { "no-referrer" }),
    );
    response
}

fn stale() -> Response {
    private((StatusCode::CONFLICT,Html("No trial data changed. The plan expired or changed. <a href=\"/check-ins\">Refresh Check-ins</a> and try again.")).into_response(),false)
}

fn same_origin(state: &AppState, headers: &HeaderMap) -> bool {
    let mut origins = headers.get_all(header::ORIGIN).iter();
    let Some(origin) = origins.next().and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let site = headers.get("sec-fetch-site").and_then(|v| v.to_str().ok());
    if site == Some("cross-site") || origins.next().is_some() {
        return false;
    }
    let base = state.base(headers);
    origin == base
        || (site == Some("same-origin")
            && base
                .strip_prefix("http://")
                .is_some_and(|host| origin == format!("https://{host}")))
}

async fn check_ins(
    State(state): State<AppState>,
    Extension(visits): Extension<Arc<Visits>>,
    headers: HeaderMap,
    Query(options): Query<Options>,
) -> Result<Response> {
    blocking(move || {
        let secret = *visits.secret.lock().unwrap_or_else(|e| e.into_inner());
        let mut page = plan(&state, &visits, &options)?;
        let paused = page.data.get("error").is_some();
        if paused && options.preview.is_empty() {
            // If the account database is offline too, the feed error still
            // renders and no account-specific form can be created.
            let _ = page.trial_only(&state);
        }
        page.forms(&secret)?;
        let mut response = state.render(&headers, "checkins.html", page.data)?;
        if paused {
            *response.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
        }
        Ok(private(response, page.trial.is_some()))
    })
    .await
}

#[derive(Deserialize)]
struct TrialForm {
    expires: i64,
    token: String,
}

async fn trial_action(
    State(state): State<AppState>,
    Extension(visits): Extension<Arc<Visits>>,
    Path(action): Path<String>,
    headers: HeaderMap,
    form: Result<Form<TrialForm>>,
) -> Result<Response> {
    let Form(form) = form.map_err(|_| Error::http(422, "Invalid trial form."))?;
    if form.token.chars().count() > 64 {
        return Err(Error::http(422, "Invalid trial form."));
    }
    if !same_origin(&state, &headers) {
        return Err(Error::http(403, "Use this account's Check-ins page."));
    }
    blocking(move || {
        let now = state.now();
        let expires = form.expires;
        if expires <= now || expires > now + trial::MAX_AGE {
            return Ok(stale());
        }
        let matches =
            |expected: String| bool::from(form.token.as_bytes().ct_eq(expected.as_bytes()));
        let destination = match action.as_str() {
            "save" => {
                // Only the rebuilt default live plan supplies item, price,
                // deadline and quantity. The form carries no order data.
                let page = plan(&state, &visits, &Options::default())?;
                let (Some(trial), Some(end)) = (page.trial, page.expires) else {
                    return Ok(stale());
                };
                let secret = visits.secret.lock().unwrap_or_else(|e| e.into_inner());
                if page.terms.is_empty()
                    || !matches(proof(
                        &secret,
                        "save",
                        &trial.version,
                        expires,
                        Some(page.close),
                        &page.terms,
                    )?)
                {
                    return Ok(stale());
                }
                let conn = db::account_connection(&state.cfg)?;
                if !trial::save(
                    &conn,
                    state.now(),
                    end.min(expires),
                    page.close,
                    &page.terms,
                    &trial.version,
                )? {
                    return Ok(stale());
                }
                "/check-ins#offers"
            }
            "clear" => {
                // Serialize key rotation with signed writes, including the
                // transition back to the original empty trial version.
                let mut secret = visits.secret.lock().unwrap_or_else(|e| e.into_inner());
                let conn = db::account_connection(&state.cfg)?;
                let version = trial::view(&conn, now)?.version;
                if !matches(proof(&secret, "clear", &version, expires, None, &[])?)
                    || !trial::clear(&conn, &version)?
                {
                    return Ok(stale());
                }
                *secret = rand::random();
                "/check-ins"
            }
            _ => return Err(Error::http(404, "Unknown trial action")),
        };
        Ok(private(Redirect::to(destination).into_response(), false))
    })
    .await
}

fn with_weights(digest: String) -> Router<AppState> {
    let visits = Visits {
        charts: Charts::default(),
        secret: Mutex::new(rand::random()),
        digest,
    };
    Router::new()
        .route("/check-ins", get(check_ins))
        .route("/check-ins/trial/{action}", post(trial_action))
        .layer(Extension(Arc::new(visits)))
}

pub(crate) fn routes() -> Router<AppState> {
    with_weights(WEIGHTS.into())
}

#[cfg(test)]
mod tests;
