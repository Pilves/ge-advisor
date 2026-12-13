use super::*;
use crate::forms::Form;
use crate::query::{Parameters, Query};
use crate::{AppState, blocking};
use axum::{
    Router,
    extract::{Path, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Redirect, Response},
    routing::{get, post},
};
use std::time::Duration;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/", get(page))
        .route("/flip", get(page))
        .route("/overnight", get(overnight))
        .route("/flip/preload/overnight", get(preload))
        .route("/flip/section/{name}", get(section))
        .route("/flip/conversions/{action}", post(preference))
        .route("/flip/alerts", post(alerts))
}

#[derive(Default, Deserialize)]
struct RequestQuery {
    budget: Option<String>,
    slots: Option<String>,
    mode: Option<String>,
    sell_hour: Option<i64>,
    started: Option<i64>,
    open: Option<String>,
    wait: Option<String>,
}
impl Parameters for RequestQuery {
    fn check(query: &mut crate::query::Fields) {
        query.integer("started", Some(0), None);
        query.integer("sell_hour", Some(0), Some(23));
    }
}
impl RequestQuery {
    fn plan(&self, night: bool) -> PlanQuery {
        let mode = if night {
            Some("night".into())
        } else {
            self.mode
                .clone()
                .filter(|s| matches!(s.as_str(), "night" | "morning"))
        };
        let sell_hour = self
            .sell_hour
            .filter(|&h| mode.as_deref() == Some("night") && h != Params::overnight().play_start_h);
        PlanQuery {
            budget: self.budget.clone().filter(|s| !s.is_empty()),
            slots: self.slots.clone().filter(|s| !s.is_empty()),
            mode,
            sell_hour,
            started: None,
        }
    }
}

fn begin(q: &mut PlanQuery, started: Option<i64>, now: i64) -> Result<()> {
    if q.mode.as_deref() == Some("night") {
        if started.is_some_and(|s| s > now) {
            return Err(Error::http(
                422,
                "The eight-hour plan must start at or before now",
            ));
        }
        q.started = Some(started.unwrap_or(now));
    }
    Ok(())
}

async fn page(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(args): Query<RequestQuery>,
) -> Result<Response> {
    let now = state.now();
    let mut q = args.plan(false);
    begin(&mut q, args.started, now)?;
    if q.started.is_some() && args.started.is_none() {
        return Ok(Redirect::to(&format!("/flip{}", q.qs())).into_response());
    }
    let (sections, offered): (&[&str], &[&str]) = match q.mode.as_deref() {
        Some("night") => (&["strip", "night"], &["night"]),
        Some("morning") => (&["strip", "morning"], &["morning"]),
        _ => (
            &["strip", "sell", "daylow", "buy", "bank"],
            &["sell", "buy", "daylow", "bank"],
        ),
    };
    q.amounts(&Params::session())?;
    let mut names = sections.to_vec();
    names.push("page");
    let served = state.cache.get(&q, &names, now, None).await?;
    blocking(move||{
        let mut ctx=guard::served_context(&state,&served,sections,now,&q,true)?;
        extend(&mut ctx,json!({"night_mode":q.mode.as_deref()==Some("night"),"morning_mode":q.mode.as_deref()==Some("morning"),
            "open_overnight":args.open.as_deref()==Some("overnight"),"preload_overnight":state.cache.started(),
            "slot_alerts":settings::slot_alerts(&db::account_connection(&state.cfg)?)?}));
        let response=state.render(&headers,"flip.html",ctx.clone())?;
        Ok(records::after_send(response,state,&served,offered,&ctx,now))
    }).await
}

async fn section(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(name): Path<String>,
    Query(args): Query<RequestQuery>,
) -> Result<Response> {
    let name = ORDER
        .into_iter()
        .find(|&n| n != "page" && n == name)
        .ok_or_else(|| Error::http(404, "unknown section"))?;
    let now = state.now();
    let mut q = args.plan(name == "night");
    begin(&mut q, args.started, now)?;
    q.amounts(&Params::session())?;
    let wait = args
        .wait
        .as_deref()
        .is_some_and(|w| !w.is_empty())
        .then_some(Duration::from_secs(2));
    let served = state.cache.get(&q, &[name], now, wait).await?;
    blocking(move || {
        let mut ctx = guard::served_context(&state, &served, &[name], now, &q, false)?;
        if !served.fresh && !ctx.yes("pending_changed") {
            let qs = q.qs();
            let sep = if qs.is_empty() { '?' } else { '&' };
            let url = format!("/flip/section/{name}{qs}{sep}wait=1");
            return Ok((
                StatusCode::NO_CONTENT,
                [
                    ("x-cockpit-wait", url.as_str()),
                    ("cache-control", "no-store"),
                ],
            )
                .into_response());
        }
        ctx["section_only"] = json!(true);
        let response = state.render(&headers, &format!("_flip_{name}.html"), ctx.clone())?;
        Ok(records::after_send(
            response,
            state,
            &served,
            &[name],
            &ctx,
            now,
        ))
    })
    .await
}

#[derive(Deserialize)]
struct Cash {
    budget: Option<String>,
    slots: Option<String>,
}
impl Parameters for Cash {}
impl Cash {
    fn plan(self) -> PlanQuery {
        PlanQuery {
            budget: self.budget.filter(|v| !v.is_empty()),
            slots: self.slots.filter(|v| !v.is_empty()),
            ..Default::default()
        }
    }
}
async fn overnight(Query(cash): Query<Cash>) -> Redirect {
    let qs = cash.plan().qs();
    let sep = if qs.is_empty() { '?' } else { '&' };
    Redirect::to(&format!("/flip{qs}{sep}open=overnight#overnight"))
}
async fn preload(State(state): State<AppState>, Query(cash): Query<Cash>) -> Result<Response> {
    state
        .cache
        .preload(&cash.plan(), &["overnight"], state.now())
        .await?;
    Ok((
        StatusCode::NO_CONTENT,
        [(header::CACHE_CONTROL, "no-store")],
    )
        .into_response())
}

fn same_site(state: &AppState, headers: &HeaderMap) -> Result<()> {
    if !state.same_site(headers) {
        return Err(Error::http(403, "must be submitted from this site"));
    }
    Ok(())
}
#[derive(Deserialize)]
struct Preference {
    key: String,
}
async fn preference(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(action): Path<String>,
    Form(f): Form<Preference>,
) -> Result<Response> {
    same_site(&state, &headers)?;
    if !matches!(action.as_str(), "hide" | "show")
        || !reference_data::load_conversions()
            .iter()
            .any(|c| c.key == f.key)
    {
        return Err(Error::http(404, "unknown conversion preference"));
    }
    blocking(move || {
        settings::set_conversion_hidden(
            &db::account_connection(&state.cfg)?,
            &f.key,
            action == "hide",
        )?;
        if headers.get("hx-request").is_some_and(|v| v == "true") {
            Ok((
                StatusCode::NO_CONTENT,
                [("hx-trigger", "conversion-changed")],
            )
                .into_response())
        } else {
            Ok(Redirect::to("/flip#buy").into_response())
        }
    })
    .await
}
#[derive(Deserialize)]
struct Alert {
    on: String,
}
async fn alerts(
    State(state): State<AppState>,
    headers: HeaderMap,
    Form(f): Form<Alert>,
) -> Result<StatusCode> {
    same_site(&state, &headers)?;
    let on = match f.on.to_ascii_lowercase().as_str() {
        "on" | "yes" | "y" | "1" | "true" | "t" => true,
        "off" | "no" | "n" | "0" | "false" | "f" => false,
        _ => return Err(Error::http(422, "Invalid alert preference")),
    };
    blocking(move || {
        settings::set_slot_alerts(&db::account_connection(&state.cfg)?, on)?;
        Ok(StatusCode::NO_CONTENT)
    })
    .await
}
