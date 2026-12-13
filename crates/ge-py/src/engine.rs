//! Stateful Python arguments are returned separately from the computed result
//! so that the adapter can update the caller's own collections.
use crate::Arguments;
use ge_core::model::{Bucket, Candidate, ItemData, Numbers};
use ge_core::{
    day_range, features, fill, filters, max_order, overnight, overnight_rule, positions, risk,
    score,
};
use pyo3::{exceptions::PyValueError, intern, prelude::*, types::PyDict};
use std::collections::BTreeSet;

// A study can pass hundreds of hourly buckets per item. Read the frozen
// dataclasses directly and keep research volumes at binary64 precision.
fn buckets(rows: &Bound<'_, PyAny>) -> PyResult<Vec<Bucket>> {
    let py = rows.py();
    rows.try_iter()?
        .map(|row| {
            let row = row?;
            Ok(Bucket {
                ts: row.getattr(intern!(py, "ts"))?.extract()?,
                avg_high: row.getattr(intern!(py, "avg_high"))?.extract()?,
                high_vol: row.getattr(intern!(py, "high_vol"))?.extract()?,
                avg_low: row.getattr(intern!(py, "avg_low"))?.extract()?,
                low_vol: row.getattr(intern!(py, "low_vol"))?.extract()?,
            })
        })
        .collect()
}

fn timestamps<T: FromIterator<i64>>(values: &Bound<'_, PyAny>) -> PyResult<T> {
    values.try_iter()?.map(|t| t?.extract()).collect()
}

impl Arguments<'_, '_> {
    fn item(&self, index: usize) -> PyResult<ItemData> {
        let row = self.0.get_item(index)?;
        if row.is_instance_of::<PyDict>() {
            return self.get(index);
        }
        let known = row.getattr("baseline_ts")?;
        Ok(ItemData {
            item_id: row.getattr("item_id")?.extract()?,
            name: row.getattr("name")?.extract()?,
            buy_limit: row.getattr("buy_limit")?.extract()?,
            exempt: row.getattr("exempt")?.is_truthy()?,
            recent_ts: timestamps(&row.getattr("recent_ts")?)?,
            recent: buckets(&row.getattr("recent")?)?,
            limit_used: row.getattr("limit_used")?.extract()?,
            baseline: buckets(&row.getattr("baseline")?)?,
            baseline_ts: (!known.is_none()).then(|| timestamps(&known)).transpose()?,
            latest: pythonize::depythonize(&row.getattr("latest")?)?,
            capture: row.getattr("capture")?.extract()?,
            kappa: row.getattr("kappa")?.extract()?,
            members: row.getattr("members")?.is_truthy()?,
            active_buy: row.getattr("active_buy")?.is_truthy()?,
            held_inventory: row.getattr("held_inventory")?.is_truthy()?,
            buy_limit_group: row.getattr("buy_limit_group")?.extract()?,
            limit_reset_at: row.getattr("limit_reset_at")?.extract()?,
        })
    }
}

pub(crate) fn call<'py>(name: &str, a: &Arguments<'_, 'py>) -> PyResult<Bound<'py, PyAny>> {
    match name {
        "score.recent_stage" => {
            let mut numbers = Numbers::new();
            let mut flags = Vec::new();
            let result = score::recent_stage(
                &a.item(0)?,
                &a.get(1)?,
                &mut numbers,
                Some(&mut flags),
                a.get(2)?,
            );
            a.output((result, numbers, flags))
        }
        "score.baseline_stage" => {
            let mut numbers = Numbers::new();
            let mut flags = Vec::new();
            let result = score::baseline_stage(
                &a.item(0)?,
                &a.get(1)?,
                &a.get(2)?,
                &mut numbers,
                Some(&mut flags),
            );
            a.output((result, numbers, flags))
        }
        "day_range.day_range" => a.output(day_range::day_range(
            &a.get(0)?,
            &a.get(1)?,
            &a.get::<Vec<Bucket>>(2)?,
            a.get(3)?,
        )),
        "features.mad_sigma" => a.output(features::mad_sigma(&a.get::<Vec<f64>>(0)?)),
        "features.two_sided" => a.output(features::two_sided(&a.get(0)?)),
        "features.lows" => a.output(features::lows(&a.get::<Vec<Bucket>>(0)?)),
        "features.highs" => a.output(features::highs(&a.get::<Vec<Bucket>>(0)?)),
        "features.mids" => a.output(features::mids(&a.get::<Vec<Bucket>>(0)?)),
        "features.spreads" => a.output(features::spreads(&a.get::<Vec<Bucket>>(0)?)),
        "features.persistent_count" => a.output(features::persistent_count(
            &a.get::<Vec<i64>>(0)?,
            &a.get::<Vec<Bucket>>(1)?,
            a.get(2)?,
        )),
        "features.hourly_volume" => a.output(features::hourly_volume(
            &a.get::<Vec<Bucket>>(0)?,
            a.get(1)?,
        )),
        "features.side_hourly_volumes" => a.output(features::side_hourly_volumes(
            &a.get::<Vec<Bucket>>(0)?,
            a.get(1)?,
        )),
        "features.median_hourly_volume" => a.output(features::median_hourly_volume(
            &a.get::<Vec<Bucket>>(0)?,
            a.get::<Option<BTreeSet<i64>>>(1)?.as_ref(),
        )),
        "features.median_hourly_side_volumes" => a.output(features::median_hourly_side_volumes(
            &a.get::<Vec<Bucket>>(0)?,
            a.get::<Option<BTreeSet<i64>>>(1)?.as_ref(),
        )),
        "features.vw_spread" => a.output(features::vw_spread(&a.get::<Vec<Bucket>>(0)?)),
        "features.log_returns" => a.output(features::log_returns(&a.get::<Vec<Bucket>>(0)?)),
        "features.local_hour" => a.output(features::local_hour(a.get(0)?, &a.get::<String>(1)?)),
        "features.tod_profile" => a.output(features::tod_profile(
            &a.get::<Vec<Bucket>>(0)?,
            &a.get::<String>(1)?,
            a.get(2)?,
            a.get::<Option<BTreeSet<i64>>>(3)?.as_ref(),
        )),
        "fill.touch_capture" => a.output(fill::touch_capture(a.get(0)?)),
        "fill.touch_volume" => a.output(fill::touch_volume(
            &a.get::<Vec<Bucket>>(0)?,
            a.get(1)?,
            a.get(2)?,
        )),
        "fill.crossing_volume" => a.output(fill::crossing_volume(
            &a.get::<Vec<Bucket>>(0)?,
            a.get(1)?,
            a.get(2)?,
        )),
        "fill.window_weight" => a.output(fill::window_weight(
            &a.get::<Vec<i64>>(0)?,
            &a.get::<Vec<f64>>(1)?,
            &a.get::<String>(2)?,
        )),
        "fill.future_hours" => a.output(
            fill::future_hours(a.get(0)?, a.get(1)?, &a.get::<String>(2)?)
                .map_err(PyValueError::new_err)?,
        ),
        "fill.future_weight" => a.output(
            fill::future_weight(
                a.get(0)?,
                a.get(1)?,
                &a.get::<Vec<f64>>(2)?,
                &a.get::<String>(3)?,
            )
            .map_err(PyValueError::new_err)?,
        ),
        "fill.tod_ratio" => a.output(
            fill::tod_ratio(
                &a.get::<Vec<i64>>(0)?,
                a.get(1)?,
                a.get(2)?,
                &a.get::<Vec<f64>>(3)?,
                &a.get::<String>(4)?,
            )
            .map_err(PyValueError::new_err)?,
        ),
        "fill.flow_blend" => a.output(fill::flow_blend(a.get(0)?, a.get(1)?, a.get(2)?)),
        "filters.resale_supported" => a.output(filters::resale_supported(a.get(0)?)),
        "filters.baseline_coverage" => {
            a.output(filters::baseline_coverage(a.get(0)?, a.get(1)?, a.get(2)?))
        }
        "filters.persistence" => a.output(filters::persistence(a.get(0)?, a.get(1)?, &a.get(2)?)),
        "filters.persistence_gate" => {
            a.output(filters::persistence_gate(a.get(0)?, a.get(1)?, &a.get(2)?))
        }
        "filters.recent_coverage" => a.output(filters::recent_coverage(&a.get::<Vec<i64>>(0)?)),
        "filters.unit_profit_floor" => a.output(filters::unit_profit_floor(a.get(0)?, a.get(1)?)),
        "filters.quotes" => a.output(filters::quotes(a.get(0)?, a.get(1)?, a.get(2)?, a.get(3)?)),
        "filters.history" => a.output(filters::history(a.get(0)?, &a.get(1)?)),
        "filters.price_anomaly" => a.output(filters::price_anomaly(a.get(0)?, &a.get(1)?)),
        "filters.volume_spike" => a.output(filters::volume_spike(a.get(0)?, &a.get(1)?)),
        "filters.spread_spike" => a.output(filters::spread_spike(a.get(0)?, &a.get(1)?)),
        "filters.returns_count" => a.output(filters::returns_count(a.get(0)?, a.get(1)?)),
        "filters.sellers_dominated" => {
            a.output(filters::sellers_dominated(&a.get::<Vec<Bucket>>(0)?))
        }
        "filters.five_minute_variance" => {
            a.output(filters::five_minute_variance(&a.get::<Vec<Bucket>>(0)?))
        }
        "filters.edge_under_move" => a.output(filters::edge_under_move(
            &a.get::<Vec<Bucket>>(0)?,
            a.get(1)?,
            a.get(2)?,
        )),
        "filters.market_moved" => a.output(filters::market_moved(
            a.get(0)?,
            a.get(1)?,
            a.get(2)?,
            a.get(3)?,
        )),
        "max_order.selection_key" => a.output(max_order::selection_key(&a.get(0)?)),
        "max_order.plan_slots" => a.output(max_order::plan_slots(&a.get(0)?, &a.get(1)?)),
        "max_order.slot_cash" => a.output(max_order::slot_cash(&a.get(0)?, &a.get(1)?)),
        "max_order.slot_numbers" => a.output(
            max_order::slot_numbers(&a.item(0)?, a.get(1)?, &a.get(2)?, &a.get(3)?)
                .map_err(PyValueError::new_err)?,
        ),
        "max_order.handoff" => a.output(max_order::handoff(
            a.get(0)?,
            a.get(1)?,
            a.get(2)?,
            &a.get::<String>(3)?,
            a.get(4)?,
        )),
        "max_order.ep2" => a.output(max_order::ep2(a.get(0)?, a.get(1)?, a.get(2)?, a.get(3)?)),
        "max_order.leg_time_h" => a.output(max_order::leg_time_h(a.get(0)?, a.get(1)?)),
        "max_order.size_numbers" => a.output(
            max_order::size_numbers(&a.get(0)?, a.get(1)?, &a.get(2)?)
                .map_err(PyValueError::new_err)?,
        ),
        "max_order.resize" => a.output(max_order::resize(
            &a.get(0)?,
            a.get(1)?,
            &a.get::<String>(2)?,
            &a.get(3)?,
        )),
        "max_order.rank_ep" => a.output(max_order::rank_ep(&a.get(0)?)),
        "max_order.rank_key" => a.output(max_order::rank_key(&a.get(0)?)),
        "max_order.session_qty_cap" => a.output(max_order::session_qty_cap(&a.get(0)?)),
        "max_order.water_fill" => a.output(max_order::water_fill(
            &a.get::<Vec<Candidate>>(0)?,
            a.get(1)?,
        )),
        "max_order.top_offers" => a.output(max_order::top_offers(
            &a.get::<Vec<Candidate>>(0)?,
            a.get(1)?,
        )),
        "max_order.plan" => a.output(max_order::plan_owned(
            a.get(0)?,
            &a.get(1)?,
            &a.get(2)?,
            a.get(3)?,
        )),
        "max_order.volume_flips" => a.output(max_order::volume_flips(
            &a.get::<Vec<Candidate>>(0)?,
            &a.get(1)?,
            &a.get(2)?,
            a.get(3)?,
        )),
        "overnight.window_hours" => a.output(overnight::window_hours(a.get(0)?, a.get(1)?)),
        "overnight.execution_schedule" => a.output(
            overnight::execution_schedule(
                a.get(0)?,
                a.get(1)?,
                a.get(2)?,
                a.get(3)?,
                &a.get::<String>(4)?,
            )
            .map_err(PyValueError::new_err)?,
        ),
        "overnight_rule.net" => a.output(overnight_rule::net(a.get(0)?, a.get(1)?)),
        "overnight_rule.horizon_limit_qty" => a.output(overnight_rule::horizon_limit_qty(
            a.get(0)?,
            a.get(1)?,
            a.get(2)?,
            a.get(3)?,
            a.get(4)?,
        )),
        "overnight_rule.night_bought" => a.output(overnight_rule::night_bought(
            &a.get(0)?,
            &a.get::<Vec<i64>>(1)?,
            a.get(2)?,
            a.get(3)?,
            a.get(4)?,
            a.get(5)?,
            a.get(6)?,
        )),
        "overnight_rule.night_pnl" => a.output(overnight_rule::night_pnl(
            &a.get(0)?,
            a.get(1)?,
            a.get(2)?,
            &a.get::<Vec<i64>>(3)?,
            &a.get::<Vec<i64>>(4)?,
            &a.get(5)?,
            a.get(6)?,
            a.get(7)?,
            a.get(8)?,
            a.get(9)?,
            a.get(10)?,
        )),
        "overnight_rule.usable_nights" => a.output(overnight_rule::usable_nights(
            a.get(0)?,
            &a.get(1)?,
            &a.get::<String>(2)?,
            &a.get(3)?,
        )),
        "overnight_rule.evaluate" => a.output(overnight_rule::evaluate(
            &a.item(0)?,
            &a.get(1)?,
            &a.get(2)?,
            a.get(3)?,
        )),
        "overnight_rule.plan" => a.output(overnight_rule::plan_owned(
            a.get(0)?,
            &a.get(1)?,
            &a.get(2)?,
            a.get(3)?,
        )),
        "positions.cut_check" => a.output(positions::cut_check(
            a.get(0)?,
            a.get(1)?,
            a.get(2)?,
            a.get(3)?,
            a.get(4)?,
            &a.get(5)?,
        )),
        "positions.recent_prices" => a.output(positions::recent_prices(
            &a.get::<Vec<Bucket>>(0)?,
            &a.get::<String>(1)?,
            a.get(2)?,
            a.get(3)?,
        )),
        "positions.market_ask" => {
            a.output(positions::market_ask(&a.get::<Vec<Bucket>>(0)?, a.get(1)?))
        }
        "positions.advise_position" => a.output(positions::advise_position(
            a.get(0)?,
            a.get(1)?,
            a.get(2)?,
            a.get(3)?,
            &a.get::<Vec<Bucket>>(4)?,
            &a.get(5)?,
            a.get(6)?,
        )),
        "positions.probable_fill" => {
            a.output(positions::probable_fill(a.get(0)?, a.get(1)?, a.get(2)?))
        }
        "risk.exit_scenario" => a.output(risk::exit_scenario(&a.item(0)?, a.get(1)?)),
        "score.session_quotes" => a.output(score::session_quotes(&a.get::<Vec<Bucket>>(0)?)),
        "score.in_update_window" => {
            a.output(score::in_update_window(a.get(0)?, a.get(1)?, &a.get(2)?))
        }
        "score.fresh_quote" => a.output(score::fresh_quote(
            &a.item(0)?,
            a.get(1)?,
            a.get(2)?,
            a.get(3)?,
            a.get(4)?,
            a.get(5)?,
        )),
        "score.supported_exit" => a.output(score::supported_exit(a.get(0)?, a.get(1)?, a.get(2)?)),
        "score.pinned" => a.output(score::pinned(&a.get::<Vec<Bucket>>(0)?)),
        "score.join_quote" => a.output(score::join_quote(
            &a.item(0)?,
            &a.get(1)?,
            &a.get(2)?,
            a.get(3)?,
            a.get(4)?,
        )),
        "score.prefilter" => a.output(score::prefilter(&a.item(0)?, &a.get(1)?, a.get(2)?)),
        "score.evaluate" => a.output(score::evaluate(&a.item(0)?, &a.get(1)?, &a.get(2)?)),
        "score.evaluate_with_options" => a.output(score::evaluate_with_options(
            &a.item(0)?,
            &a.get(1)?,
            &a.get(2)?,
            &a.get(3)?,
        )),
        "score.rank_at_capacity" => a.output(max_order::rank_at_capacity_owned(
            a.get(0)?,
            &a.get(1)?,
            &a.get(2)?,
        )),
        "score.rank_plan" => a.output(score::rank_plan_owned(
            a.get(0)?,
            &a.get(1)?,
            &a.get(2)?,
            a.get(3)?,
            &a.get::<String>(4)?,
        )),
        _ => Err(PyValueError::new_err(format!(
            "Unknown engine operation {name}"
        ))),
    }
}
