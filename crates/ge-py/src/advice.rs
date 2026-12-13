//! Native adapters for the advisory calls, reference statistics and model scores.
use crate::Arguments;
use ge_core::{
    end_of_session, idle_slots, indicators,
    indicators::{Pair, Spread},
    ml_slot,
    model::{Bucket, Candidate},
    overnight_signals, placement, shadow, start_of_day, verdict,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use serde_json::Value;
use std::collections::BTreeSet;
pub(crate) fn call<'py>(name: &str, a: &Arguments<'_, 'py>) -> PyResult<Bound<'py, PyAny>> {
    match name {
        "end_of_session.freed_gp" => a.output(
            end_of_session::freed_gp(a.get(0)?, a.get(1)?, a.get(2)?, a.get(3)?)
                .map_err(PyValueError::new_err)?,
        ),
        "end_of_session.cancel_cash" => a.output(
            end_of_session::cancel_cash(a.get(0)?, a.get(1)?, a.get(2)?, a.get(3)?, a.get(4)?)
                .map_err(PyValueError::new_err)?,
        ),
        "end_of_session.open_buy_call" => a.output(
            end_of_session::open_buy_call(
                a.get(0)?,
                a.get(1)?,
                a.get(2)?,
                a.get(3)?,
                a.get(4)?,
                a.get(5)?,
                a.get(6)?,
            )
            .map_err(PyValueError::new_err)?,
        ),
        "end_of_session.budget" => a.output(
            end_of_session::budget(
                a.get(0)?,
                &a.get::<Vec<i64>>(1)?,
                &a.get::<Vec<i64>>(2)?,
                a.get(3)?,
                a.get(4)?,
                a.get(5)?,
                a.get(6)?,
            )
            .map_err(PyValueError::new_err)?,
        ),
        "end_of_session.session_budget" => a.output(
            end_of_session::session_budget(
                a.get(0)?,
                a.get(1)?,
                &a.get::<Vec<(i64, i64, i64)>>(2)?,
            )
            .map_err(PyValueError::new_err)?,
        ),
        "end_of_session.fit" => a.output(end_of_session::fit(
            &a.get::<Vec<i64>>(0)?,
            a.get(1)?,
            a.get(2)?,
        )),
        "end_of_session.night_range" => a.output(end_of_session::night_range(
            &a.get::<Vec<i64>>(0)?,
            &a.get::<Vec<i64>>(1)?,
        )),
        "start_of_day.last_night" => a.output(start_of_day::last_night(
            &a.get::<Vec<(i64, String)>>(0)?,
            a.get(1)?,
        )),
        "start_of_day.due" => a.output(start_of_day::due(
            a.get(0)?,
            a.get(1)?,
            a.get(2)?,
            a.get(3)?,
        )),
        "start_of_day.open_bid_call" => a.output(
            start_of_day::open_bid_call(
                a.get(0)?,
                a.get(1)?,
                a.get(2)?,
                a.get(3)?,
                a.get(4)?,
                a.get(5)?,
                a.get(6)?,
            )
            .map_err(PyValueError::new_err)?,
        ),
        "start_of_day.night_result" => a.output(
            start_of_day::night_result(&a.get::<Vec<Value>>(0)?, a.get(1)?)
                .map_err(PyValueError::new_err)?,
        ),
        "idle_slots.empty_for" => a.output(idle_slots::empty_for(
            &a.get::<Vec<(i64, String, Option<i64>)>>(0)?,
            &a.get::<Vec<i64>>(1)?,
            a.get(2)?,
        )),
        "idle_slots.idle_line" => a.output(idle_slots::idle_line(
            &a.get(0)?,
            a.get(1)?,
            a.get(2)?,
            a.get(3)?,
        )),
        "verdict.fund_bid_raise" => a.output(
            verdict::fund_bid_raise(&a.get(0)?, a.get(1)?, a.get(2)?, a.get(3)?)
                .map_err(PyValueError::new_err)?,
        ),
        "verdict.trades" => a.output({
            let side: String = a.get(2)?;
            if !matches!(side.as_str(), "buy" | "sell") {
                return Err(PyValueError::new_err(format!(
                    "side must be 'buy' or 'sell', got '{side}'"
                )));
            }
            verdict::trades(&a.get::<Vec<Bucket>>(0)?, a.get(1)?, &side, a.get(3)?)
        }),
        "verdict.is_finished" => a.output(verdict::is_finished(
            &a.get::<String>(0)?,
            a.get(1)?,
            a.get(2)?,
        )),
        "verdict.list_price" => a.output(verdict::list_price(
            &a.get::<Vec<Bucket>>(0)?,
            a.get(1)?,
            a.get(2)?,
        )),
        "verdict.buy_exit" => a.output(verdict::buy_exit(
            &a.get::<Vec<Bucket>>(0)?,
            a.get(1)?,
            a.get(2)?,
            a.get(3)?,
        )),
        "verdict.floor_gp" => a.output(verdict::floor_gp(a.get(0)?, &a.get(1)?)),
        "verdict.slot_call" => {
            a.output(verdict::slot_call(&a.get(0)?).map_err(PyValueError::new_err)?)
        }
        "verdict.hold_step" => a.output(verdict::hold_step(&a.get(0)?, a.get(1)?, a.get(2)?)),
        "verdict.life_ends_at" => a.output(verdict::life_ends_at(
            a.get(0)?,
            &a.get(1)?,
            a.get(2)?,
            a.get(3)?,
            a.get(4)?,
        )),
        "verdict.held_call" => a.output(
            verdict::held_call(
                a.get(0)?,
                a.get(1)?,
                a.get(2)?,
                &a.get::<Vec<Bucket>>(3)?,
                a.get(4)?,
                a.get(5)?,
                a.get(6)?,
                &a.get(7)?,
                a.get(8)?,
            )
            .map_err(PyValueError::new_err)?,
        ),
        "verdict.relist_call" => a.output(
            verdict::relist_call(
                a.get(0)?,
                a.get(1)?,
                a.get(2)?,
                a.get(3)?,
                a.get(4)?,
                &a.get::<Vec<Bucket>>(5)?,
                a.get(6)?,
                a.get(7)?,
            )
            .map_err(PyValueError::new_err)?,
        ),
        "verdict.last_reach" => a.output(verdict::last_reach(
            a.get(0)?,
            a.get(1)?,
            a.get(2)?,
            &a.get::<Vec<Bucket>>(3)?,
            a.get(4)?,
        )),
        "verdict.sale_tax_bounds" => a.output(
            verdict::sale_tax_bounds(a.get(0)?, a.get(1)?, a.get(2)?, a.get(3)?)
                .map_err(PyValueError::new_err)?,
        ),
        "indicators.newest_hour" => a.output(indicators::newest_hour(
            a.get(0)?,
            a.get::<Option<BTreeSet<i64>>>(1)?.as_ref(),
        )),
        "indicators.mids" => a.output(indicators::mids(
            &a.get::<Vec<Bucket>>(0)?,
            a.get::<Option<BTreeSet<i64>>>(1)?.as_ref(),
        )),
        "indicators.carried" => a.output(indicators::carried(&a.get(0)?, &a.get::<Vec<i64>>(1)?)),
        "indicators.spreads" => a.output(indicators::spreads(
            &a.get(0)?,
            &a.get::<Vec<Pair>>(1)?,
            a.get(2)?,
            a.get::<Option<BTreeSet<i64>>>(3)?.as_ref(),
        )),
        "indicators.relative_z" => a.output(indicators::relative_z(
            &a.get(0)?,
            &a.get::<Vec<Pair>>(1)?,
            a.get(2)?,
            a.get::<Option<BTreeSet<i64>>>(3)?.as_ref(),
        )),
        "indicators.most_extreme" => a.output(indicators::most_extreme(&a.get::<Vec<Spread>>(0)?)),
        "indicators.tag" => a.output(indicators::tag(
            &a.get(0)?,
            &a.get::<String>(1)?,
            &a.get::<String>(2)?,
        )),
        "placement.arm_bids" => a.output(placement::arm_bids(a.get(0)?)),
        "placement.arm_for" => a.output(placement::arm_for(a.get(0)?, a.get(1)?)),
        "placement.liquid" => a.output(placement::liquid(&a.get(0)?)),
        "placement.choose" => {
            a.output({
                let passes = a.0.get_item(4)?;
                let mut error = None;
                let result =
                    placement::choose(a.get(0)?, a.get(1)?, &a.get(2)?, a.get(3)?, |bid| {
                        match passes.call1((bid,)).and_then(|v| v.is_truthy()) {
                            Ok(b) => b,
                            Err(e) => {
                                error = Some(e);
                                false
                            }
                        }
                    });
                if let Some(err) = error {
                    return Err(err);
                }
                result
            })
        }
        "placement.quote_passes" => a.output(placement::quote_passes(
            a.get(0)?,
            a.get(1)?,
            a.get(2)?,
            a.get(3)?,
        )(a.get(4)?)),
        "placement.with_arm" => a.output(
            placement::with_arm(&a.get(0)?, &a.get(1)?, a.get(2)?)
                .map_err(PyValueError::new_err)?,
        ),
        "placement.flip_with_arm" => a.output(
            placement::flip_with_arm(&a.get(0)?, &a.get(1)?, a.get(2)?)
                .map_err(PyValueError::new_err)?,
        ),
        "shadow.five_starts" => a.output(shadow::five_starts(a.get(0)?)),
        "shadow.hour_starts" => a.output(shadow::hour_starts(a.get(0)?)),
        "shadow.diff_std" => a.output(shadow::diff_std(&a.get::<Vec<Option<f64>>>(0)?)),
        "shadow.market_features" => {
            a.output(shadow::market_features(a.get(0)?, &a.get(1)?, &a.get(2)?))
        }
        "shadow.bid_features" => a.output(shadow::bid_features(
            a.get(0)?,
            &a.get(1)?,
            &a.get(2)?,
            a.get(3)?,
            a.get(4)?,
        )),
        "shadow.parse_points" => {
            a.output(shadow::parse_points(&a.get(0)?).map_err(PyValueError::new_err)?)
        }
        "shadow.parse_logistic" => {
            a.output(shadow::parse_logistic(&a.get(0)?).map_err(PyValueError::new_err)?)
        }
        "shadow.points_score" => a.output(shadow::points_score(&a.get(0)?, &a.get(1)?)),
        "shadow.probability" => a.output(shadow::probability(&a.get(0)?, &a.get(1)?)),
        "shadow.a8_features" => a.output(shadow::a8_features(
            &a.get(0)?,
            &a.get(1)?,
            a.get(2)?,
            a.get(3)?,
            a.get(4)?,
            a.get(5)?,
            a.get(6)?,
        )),
        "shadow.row_scores" => a.output(shadow::row_scores(
            &a.get(0)?,
            a.get(1)?,
            &a.get(2)?,
            &a.get(3)?,
            &a.get::<String>(4)?,
            a.get(5)?,
            &a.get(6)?,
        )),
        "overnight_signals.dip_at" => {
            a.output(overnight_signals::dip_at(&a.get(0)?, &a.get(1)?, a.get(2)?))
        }
        "overnight_signals.dip" => {
            a.output(overnight_signals::dip(&a.get(0)?, &a.get(1)?, a.get(2)?))
        }
        "overnight_signals.worth_showing" => a.output(overnight_signals::worth_showing(
            a.get(0)?,
            a.get(1)?,
            a.get(2)?,
            a.get(3)?,
        )),
        "overnight_signals.held_call" => a.output(overnight_signals::held_call(
            &a.get(0)?,
            &a.get(1)?,
            a.get(2)?,
            a.get(3)?,
            a.get(4)?,
        )),
        "ml_slot.ranker" => a.output(ml_slot::ranker(&a.get(0)?)),
        "ml_slot.features" => {
            a.output(ml_slot::features(&a.get(0)?).map_err(PyValueError::new_err)?)
        }
        "ml_slot.prediction" => a.output(
            ml_slot::prediction(&a.get(0)?, &a.get::<Vec<f64>>(1)?)
                .map_err(PyValueError::new_err)?,
        ),
        "ml_slot.score" => a.output(ml_slot::score(&a.get(0)?, &a.get(1)?)),
        "ml_slot.ticket" => a.output(ml_slot::ticket(&a.get(0)?, a.get(1)?)),
        "ml_slot.plan" => a.output(ml_slot::plan(
            &a.get(0)?,
            &a.get::<Vec<Candidate>>(1)?,
            &a.get(2)?,
            a.get(3)?,
            a.get(4)?,
            a.get(5)?,
        )),
        "ml_slot.next_up" => a.output(ml_slot::next_up(
            &a.get(0)?,
            &a.get::<Vec<Candidate>>(1)?,
            a.get(2)?,
            a.get(3)?,
        )),
        "ml_slot.unselected" => a.output(ml_slot::unselected(&a.get(0)?, &a.get(1)?)),
        _ => Err(PyValueError::new_err(format!(
            "Unknown engine operation {name}"
        ))),
    }
}
