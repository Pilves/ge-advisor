//! Item detail, sibling price ratios, and calibration reports.
use crate::query::{Parameters, Query};
use crate::{AppState, Error, Result, blocking, cockpit, navigation, trade_log};
use axum::{
    Router,
    extract::{Path, State},
    http::HeaderMap,
    response::Response,
    routing::get,
};
use ge_core::pynum::round_ndigits;
use ge_ledger::{bid_test, calibration, shadow_scores};
use ge_screen::{ml_live, screener};
use ge_store::{db, ignore_list, reference_data, settings};
use rusqlite::OptionalExtension;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/items/{item_id}", get(item_page))
        .route("/calibration", get(calibration_page))
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct ItemQuery {
    mode: Option<String>,
    back: String,
}

impl Parameters for ItemQuery {}

async fn item_page(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<ItemQuery>,
) -> Result<Response> {
    let item_id = id
        .parse::<i64>()
        .ok()
        .filter(|_| id.bytes().all(|c| c.is_ascii_digit()))
        .ok_or_else(|| Error::http(404, "Not Found"))?;
    let mode = query.mode.unwrap_or_else(|| "session".to_owned());
    if !matches!(mode.as_str(), "session" | "overnight") {
        return Err(Error::http(400, "unknown mode"));
    }
    blocking(move || {
        let now = state.now();
        let cfg = &state.cfg;
        let conn = db::account_connection(cfg)?;
        let tx = conn.unchecked_transaction()?;
        let name: String = tx
            .query_row("SELECT name FROM items WHERE item_id=?", [item_id], |row| {
                row.get(0)
            })
            .optional()?
            .ok_or_else(|| Error::http(404, "unknown item"))?;
        let params = settings::load_params(&mode);
        let ctx = if mode == "session" {
            cockpit::context(&tx, now, cfg)?
        } else {
            trade_log::plan_context(
                &tx,
                now,
                cfg,
                reference_data::load_tax_exempt(),
                &params,
                &mode,
                None,
                None,
                None,
            )?
            .0
        };
        // Ignored items can still be inspected and restored from this page.
        let (ranked, meta) =
            screener::run_screen(&tx, now, cfg, &params, &ctx, &mode, &BTreeSet::new())?;
        let candidate = ranked.into_iter().find(|c| c.item_id == item_id);
        let baseline = screener::load_baseline(&tx, &[item_id], now, cfg, &params)?;
        let relative = screener::relative_value(&tx, now, cfg)?;
        let siblings = sibling_views(&relative, item_id);
        let watched = tx
            .prepare_cached("SELECT 1 FROM watchlist WHERE item_id=?")?
            .exists([item_id])?;
        let ignored = ignore_list::ids(&tx)?.contains(&item_id);
        tx.commit()?;
        let (back_url, back_label, active_page) = navigation::item_origin(&query.back, &mode);
        state.render(
            &headers,
            "item.html",
            json!({
                "name":name,
                "candidate":candidate,
                "params":params,
                "baseline":baseline[&item_id],
                "mode":mode,
                "active_page":active_page,
                "back_url":back_url,
                "back_label":back_label,
                "market_stale":meta.get("stale")==Some(&Value::Bool(true)),
                "watched":watched,
                "ignored":ignored,
                "item_id":item_id,
                "siblings":siblings,
                "tz":cfg.display_tz,
            }),
        )
    })
    .await
}

/// Report each tested pair from the selected item's side. Reversing the
/// pair changes the sign of its log ratio, mean and z, leaving sd alone.
fn sibling_views(relative: &screener::Relative, item_id: i64) -> Vec<Value> {
    let items: BTreeMap<_, _> = reference_data::load_item_families()
        .iter()
        .flat_map(|f| &f.items)
        .map(|i| (i.item_id, i))
        .collect();
    let mut out = Vec::new();
    for spread in &relative.spreads {
        let pair = spread.pair;
        let (sign, partner) = if pair.a == item_id {
            (1.0, pair.b)
        } else if pair.b == item_id {
            (-1.0, pair.a)
        } else {
            continue;
        };
        let values: Vec<_> = spread.values.iter().map(|v| v.map(|v| sign * v)).collect();
        let mean = spread.mean.map(|m| sign * m);
        let price = |id| relative.mids.get(&id).map(|p| p / items[&id].doses as f64);
        out.push(json!({
            "partner":items[&partner],
            "per_dose":pair.doses_a!=1 || pair.doses_b!=1,
            "own_price":price(item_id),
            "partner_price":price(partner),
            "z":spread.z.map(|z|sign*z),
            "ratio":values.last().copied().flatten().map(f64::exp),
            "usual":mean.map(f64::exp),
            "chart":ratio_chart(&values,mean,spread.sd),
        }));
    }
    out
}

/// SVG coordinates in the 240 by 60 view box. Preserve gaps instead of
/// drawing across missing hours, and include both band edges in the scale.
fn ratio_chart(values: &[Option<f64>], mean: Option<f64>, sd: Option<f64>) -> Value {
    let mut finite = values.iter().flatten().copied();
    let (Some(a), Some(b)) = (finite.next(), finite.next()) else {
        return json!({});
    };
    let band = mean.zip(sd).map(|(m, s)| [m - 2.0 * s, m + 2.0 * s]);
    let (mut low, mut high) = finite
        .chain(band.into_iter().flatten())
        .fold((a.min(b), a.max(b)), |(lo, hi), v| (lo.min(v), hi.max(v)));
    let pad = if high == low {
        0.001
    } else {
        (high - low) * 0.08
    };
    low -= pad;
    high += pad;
    let x = |i: usize| round_ndigits(i as f64 / (values.len() - 1) as f64 * 240.0, 1);
    let y = |v: f64| round_ndigits(60.0 - (v - low) / (high - low) * 60.0, 1);
    let mut segments = Vec::new();
    let mut current = Vec::new();
    let mut last = None;
    for (i, &v) in values.iter().chain(std::iter::once(&None)).enumerate() {
        if let Some(v) = v {
            let (x, y) = (x(i), y(v));
            current.push(format!("{x:.1},{y:.1}"));
            last = Some((x, y));
        } else {
            if current.len() > 1 {
                segments.push(current.join(" "));
            }
            current.clear();
        }
    }
    json!({
        "segments":segments,
        "mean_y":mean.map(y),
        "band":band.map(|[lo,hi]|(y(hi),y(lo))),
        "last":last,
    })
}

async fn calibration_page(State(state): State<AppState>, headers: HeaderMap) -> Result<Response> {
    blocking(move || {
        let now = state.now();
        let cfg = &state.cfg;
        let conn = db::account_connection(cfg)?;
        let params = settings::load_params("session");
        let (_, summaries) = calibration::capture_estimates(&conn, now, cfg, &params)?;
        let test = bid_test::status(&conn, now, params.bid_experiment)?;
        let outcomes = if test["total"].as_u64().unwrap_or(0) > 0 {
            Some(bid_test::load(&conn, now, cfg)?)
        } else {
            None
        };
        let conclusions = outcomes.as_ref().map(bid_test::conclusions);
        let shadow = shadow_scores::panel(&conn, now)?;
        let ml_record = ml_live::record(&conn, now)?;
        state.render(
            &headers,
            "calibration.html",
            json!({
                "test":test,
                "outcomes":outcomes,
                "conclusions":conclusions,
                "bid_test":bid_test::template_context(),
                "shadow":shadow,
                "ml_record":ml_record,
                "summaries":summaries,
                "kappa":params.kappa,
                "min_offers":calibration::CAPTURE_MIN_OFFERS,
                "prior_strength":calibration::CAPTURE_PRIOR_STRENGTH,
                "band_edges":calibration::BAND_EDGES,
            }),
        )
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use ge_core::indicators::{Pair, Spread};

    #[test]
    fn both_legs_read_the_same_chart_with_inverse_ratios() {
        let relative = screener::Relative {
            spreads: vec![Spread {
                pair: Pair {
                    a: 139,
                    b: 2434,
                    doses_a: 3,
                    doses_b: 4,
                },
                hours: vec![0, 1, 2, 3],
                values: vec![Some(0.02), None, Some(0.), Some(-0.04)],
                mean: Some(0.01),
                sd: Some(0.02),
                z: Some(-2.5),
            }],
            values: Default::default(),
            mids: BTreeMap::from([(139, 2850.), (2434, 4000.)]),
        };
        let a = &sibling_views(&relative, 139)[0];
        let b = &sibling_views(&relative, 2434)[0];
        assert_eq!(a["partner"]["item_id"], 2434);
        assert_eq!(a["own_price"], 950.);
        assert_eq!(a["partner_price"], 1000.);
        assert_eq!(a["z"], -2.5);
        assert_eq!(a["ratio"], (-0.04f64).exp());
        assert_eq!(b["ratio"], 0.04f64.exp());
        assert_eq!(b["z"], 2.5);
        assert!(sibling_views(&relative, 4151).is_empty());
    }

    #[test]
    fn ratio_chart_separates_missing_data_and_preserves_a_flat_series() {
        let c = ratio_chart(
            &[Some(0.02), Some(0.01), None, Some(0.), Some(-0.04)],
            Some(0.),
            Some(0.01),
        );
        assert_eq!(c["segments"].as_array().unwrap().len(), 2);
        assert!(c["band"][0].as_f64().unwrap() < c["mean_y"].as_f64().unwrap());
        assert!(c["mean_y"].as_f64().unwrap() < c["band"][1].as_f64().unwrap());
        assert_eq!(c["last"][0], 240.);
        assert_eq!(ratio_chart(&[None, Some(0.01)], None, None), json!({}));
        let flat = ratio_chart(&[Some(0.), Some(0.), None], None, None);
        assert_eq!(flat["segments"], json!(["0.0,30.0 120.0,30.0"]));
        assert_eq!(flat["last"], json!([120., 30.]));
    }
}
