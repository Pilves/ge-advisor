use crate::forms::Form;
use crate::query::Query;
use crate::{
    AppState, Error, Result, blocking,
    navigation::{MarketQuery, item_return, market_return_context},
    selloff_outlook,
};
use axum::{
    Router,
    extract::{Path, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Redirect, Response},
    routing::{get, post},
};
use ge_store::{db, ignore_list, prices, reference_data};
use rusqlite::{OptionalExtension, TransactionBehavior, params};
use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeMap;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/market", get(market))
        .route("/market/selloffs", get(selloffs))
        .route("/watchlist/{item_id}", post(watch))
        .route("/ignored", get(ignored))
        .route("/ignored/{item_id}/{action}", post(change))
}

fn render(
    state: &AppState,
    headers: &HeaderMap,
    q: MarketQuery,
    error: Option<(&str, i64, &str)>,
) -> Result<Response> {
    let now = state.now();
    let mut result = prices::browse(
        &db::account_connection(&state.cfg)?,
        now,
        &state.cfg,
        reference_data::load_tax_exempt(),
        prices::Search {
            query: &q.q,
            watched: q.view == "watchlist",
            access: &q.access,
            sort: &q.sort,
            page: q.page.max(1) as usize,
        },
    )?;
    let fields = json!({"q":q.q,"view":q.view,"access":q.access,"sort":q.sort,"now":now,
        "error":error.map(|e|e.0),"error_item_id":error.map(|e|e.1),"target_value":error.map_or("",|e|e.2)});
    result
        .as_object_mut()
        .unwrap()
        .extend(fields.as_object().unwrap().clone());
    let mut r = state.render(headers, "market.html", result)?;
    if error.is_some() {
        *r.status_mut() = StatusCode::UNPROCESSABLE_ENTITY;
    }
    Ok(r)
}

async fn market(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(mut q): Query<MarketQuery>,
) -> Result<Response> {
    q.normalize();
    blocking(move || render(&state, &headers, q, None)).await
}
async fn selloffs(State(state): State<AppState>, headers: HeaderMap) -> Result<Response> {
    blocking(move || {
        let now = state.now();
        let outlook = selloff_outlook::read_outlook(&state.cfg.db_path, now);
        let mut names = BTreeMap::<i32, String>::new();
        if let Some(o) = &outlook
            && !o.rows.is_empty()
        {
            let ids = o
                .rows
                .iter()
                .map(|r| r.levels.item_id)
                .chain(o.early_watch.iter().map(|e| e.levels.item_id))
                .collect::<Vec<_>>();
            let c = db::market_connection(&state.cfg, true)?;
            let mut stmt = c.prepare(
                "SELECT item_id,name FROM items WHERE item_id IN (SELECT value FROM json_each(?))",
            )?;
            for row in stmt.query_map([serde_json::to_string(&ids)?], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })? {
                let (id, name) = row?;
                names.insert(id, name);
            }
        }
        let next_check = selloff_outlook::next_check(now, outlook.as_ref());
        let mut r = state.render(
            &headers,
            "selloff_outlook.html",
            json!({"outlook":outlook,"names":names,"now":now,"next_check":next_check}),
        )?;
        r.headers_mut()
            .insert(header::CACHE_CONTROL, "private, no-store".parse().unwrap());
        Ok(r)
    })
    .await
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct WatchForm {
    action: Option<String>,
    target_margin: String,
    return_to: Option<String>,
}
async fn watch(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    Form(form): Form<WatchForm>,
) -> Result<Response> {
    if !state.same_site(&headers) {
        return Err(Error::http(
            403,
            "Watchlist changes must be submitted from this site",
        ));
    }
    blocking(move ||{
        const FALLBACK:&str="/market?view=watchlist";
        let action=form.action.as_deref().unwrap_or("save");
        let text=form.target_margin.trim();
        let return_to=form.return_to.as_deref().unwrap_or(FALLBACK);
        let invalid=|why:&str|render(&state,&headers,market_return_context(return_to),Some((why,id,text)));
        if !matches!(action,"add"|"save"|"remove"){return invalid("Choose a valid watchlist action.");}
        let mut target=None;
        if action=="save" && !text.is_empty(){
            target=text.parse::<i64>().ok().filter(|v|(1..=9_000_000_000_000_000).contains(v));
            if target.is_none(){return invalid("The spread target must be a positive whole number of GP, or blank to clear it.");}
        }
        let mut conn=db::account_connection(&state.cfg)?;
        let txn=conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if !txn.query_row("SELECT EXISTS(SELECT 1 FROM items WHERE item_id=?)",[id],|r|r.get::<_,bool>(0))?{
            return Err(Error::http(404,"Unknown item"));
        }
        match action{
            "remove"=>txn.execute("DELETE FROM watchlist WHERE item_id=?",[id])?,
            "add"=>txn.execute("INSERT INTO watchlist(item_id,created_at) VALUES(?,?) ON CONFLICT(item_id) DO NOTHING",[id,state.now()])?,
            _=>txn.execute("INSERT INTO watchlist(item_id,target_margin,created_at) VALUES(?,?,?) ON CONFLICT(item_id) DO UPDATE SET target_margin=excluded.target_margin",params![id,target,state.now()])?
        };
        txn.commit()?;
        let location=if return_to=="/market" || return_to.starts_with("/market?"){
            return_to.to_string()
        }else{item_return(id,return_to).unwrap_or_else(||FALLBACK.into())};
        Ok(Redirect::to(&location).into_response())
    }).await
}

async fn ignored(State(state): State<AppState>, headers: HeaderMap) -> Result<Response> {
    blocking(move || {
        let view = ignore_list::view(&db::account_connection(&state.cfg)?, state.now())?;
        state.render(
            &headers,
            "_ignore.html",
            json!({"fragment":"list","ignored":view}),
        )
    })
    .await
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Hints {
    height: String,
    top: String,
    span: String,
    return_to: String,
}
fn size(s: &str, most: i64) -> Option<i64> {
    let s = s.trim();
    if s.len() > 5 || !s.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    s.parse().ok().filter(|v| (1..=most).contains(v))
}
async fn change(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path((id, action)): Path<(i64, String)>,
    Form(hints): Form<Hints>,
) -> Result<Response> {
    if !state.same_site(&headers) {
        return Err(Error::http(
            403,
            "Ignore list changes must be submitted from this site",
        ));
    }
    let missing = || Error::http(404, "unknown item");
    if !(1..=i32::MAX as i64).contains(&id) || !matches!(action.as_str(), "add" | "remove") {
        return Err(missing());
    }
    blocking(move ||{
        let c=db::account_connection(&state.cfg)?;
        let name=c.query_row("SELECT name FROM items WHERE item_id=?",[id],|r|r.get::<_,String>(0)).optional()?;
        let add=action=="add";
        let changed=if add{
            if name.is_none(){return Err(missing());}
            ignore_list::add(&c,id,state.now())?
        }else{
            let removed=ignore_list::remove(&c,id)?;
            if name.is_none() && !removed{return Err(missing());}
            removed
        };
        if changed{state.forget_previous();state.pulse.ignored_items_changed();}
        let back=name.as_ref().and_then(|_|item_return(id,&hints.return_to));
        if headers.get("hx-request").is_none_or(|v|v!="true"){return Ok(Redirect::to(back.as_deref().unwrap_or("/flip")).into_response())}
        let name=name.unwrap_or_else(||format!("Item {id}"));
        if let Some(path)=back{
            return state.render(&headers,"_ignore.html",json!({"fragment":"item","item_id":id,"name":name,"ignored":add,"return_to":path}));
        }
        let height=size(&hints.height,4000);
        let top=height.filter(|h|*h>40).zip(size(&hints.top,4000)).map(|(h,t)|t.min(h-40));
        let mut r=state.render(&headers,"_ignore.html",json!({"fragment":action,"item_id":id,"name":name,"height":height,"top":top,"span":size(&hints.span,99)}))?;
        r.headers_mut().insert("hx-trigger-after-settle",r#"{"ignore-changed": ""}"#.parse().unwrap());
        Ok(r)
    }).await
}
