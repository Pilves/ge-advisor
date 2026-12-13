//! Conversions for the manual visit planner. All scoring, funding and
//! sizing rules are shared with the native screen.
use crate::Arguments;
use ge_core::{
    checkins::{self, Bar, Market, Ticket},
    visit_rank::{self, Choice},
    visit_sizes,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use serde::Serialize;
use serde_json::Value;

pub(crate) fn call<'py>(name: &str, a: &Arguments<'_, 'py>) -> PyResult<Bound<'py, PyAny>> {
    fn result<'py, T: Serialize>(
        a: &Arguments<'_, 'py>,
        value: checkins::Result<T>,
    ) -> PyResult<Bound<'py, PyAny>> {
        a.output(value.map_err(PyValueError::new_err)?)
    }
    // PyO3 accepts bool when extracting i64. The Python boundary requires
    // real integers for capital, slots, and time to the next visit.
    let integer = |i, msg: &'static str| {
        a.get::<Value>(i)?
            .as_i64()
            .ok_or_else(|| PyValueError::new_err(msg))
    };
    let cash = || integer(1, "Invalid cash or slot count");
    let free = || integer(2, "Invalid cash or slot count");
    let model = |i| visit_rank::validate(&a.get(i)?).map_err(PyValueError::new_err);
    match name {
        "checkins.percentile" | "checkins.middle" => {
            let xs: Vec<i64> = a.get(0)?;
            let n = if name == "checkins.middle" {
                50
            } else {
                a.get(1)?
            };
            if xs.is_empty() || n > 100 {
                return Err(PyValueError::new_err("Invalid percentile"));
            }
            if name == "checkins.middle" {
                a.output(checkins::middle(xs))
            } else {
                a.output(checkins::percentile(&xs, n))
            }
        }
        "checkins.prices" => result(
            a,
            checkins::prices(&a.get::<Vec<Bar>>(0)?, a.get(1)?, &a.get::<String>(2)?),
        ),
        "checkins.reprice" => result(
            a,
            checkins::reprice(
                &a.get::<Vec<Bar>>(0)?,
                a.get(1)?,
                &a.get::<String>(2)?,
                a.get(3)?,
                a.get(4)?,
                a.get(5)?,
            ),
        ),
        "checkins.passage" => result(
            a,
            checkins::passage(
                &a.get::<Vec<Bar>>(0)?,
                a.get(1)?,
                a.get(2)?,
                a.get(3)?,
                a.get(4)?,
                &a.get::<String>(5)?,
            ),
        ),
        "checkins.screen" => {
            let recipes: Vec<String> = a.get(7)?;
            let recipes: Vec<_> = recipes.iter().map(String::as_str).collect();
            result(
                a,
                checkins::screen(
                    a.get(0)?,
                    a.get(1)?,
                    a.get(2)?,
                    a.get(3)?,
                    &a.get::<Vec<Bar>>(4)?,
                    a.get(5)?,
                    a.get(6)?,
                    &recipes,
                ),
            )
        }
        "checkins.ticket" => result(a, checkins::ticket(&a.get(0)?, a.get(1)?)),
        "visit_rank.number" => a.output(a.get::<Value>(0)?.is_number()),
        "visit_rank.validate" => {
            model(0)?;
            a.output(())
        }
        "visit_rank.predict" => {
            let head = visit_rank::Head::parse(&a.get(0)?).map_err(PyValueError::new_err)?;
            result(a, visit_rank::predict(&head, &a.get::<Vec<f64>>(1)?))
        }
        "visit_rank.estimate" => result(a, visit_rank::estimate(&a.get(0)?, &model(1)?)),
        "visit_rank.rate" => result(
            a,
            visit_rank::rate(&a.get(0)?, &a.get::<String>(1)?, a.get(2)?),
        ),
        "visit_rank.tickets" => result(
            a,
            visit_rank::tickets(
                &a.get::<Vec<Market>>(0)?,
                integer(1, "Use positive capital")?,
            ),
        ),
        "visit_rank.ordering" => {
            let row: Choice = a.get(0)?;
            let x = row.ticket;
            a.output((-row.score, x.cost(), x.item_id, x.recipe, x.qty))
        }
        "visit_rank.ranked" => {
            let method: String = a.get(1)?;
            let policy = visit_rank::LEARNED
                .contains(&method.as_str())
                .then(|| model(2))
                .transpose()?;
            result(
                a,
                visit_rank::ranked(a.get::<Vec<Ticket>>(0)?, &method, policy.as_ref()),
            )
        }
        "visit_rank.fund" => result(
            a,
            visit_rank::fund(
                &a.get::<Vec<Choice>>(0)?,
                cash()?,
                free()?,
                &a.get(3)?,
                &a.get(4)?,
            ),
        ),
        "visit_sizes.windows" => result(
            a,
            visit_sizes::windows(integer(0, "A future visit is required")?),
        ),
        "visit_sizes.capacities" => result(
            a,
            visit_sizes::capacities(
                &a.get::<Vec<Market>>(0)?,
                integer(1, "Invalid sizing policy")?,
                integer(2, "A future visit is required")?,
                &a.get::<String>(3)?,
            ),
        ),
        "visit_sizes.allocate" => result(
            a,
            visit_sizes::allocate(
                &a.get::<Vec<Choice>>(0)?,
                cash()?,
                free()?,
                &a.get(3)?,
                &a.get(4)?,
                &a.get(5)?,
                &a.get::<String>(6)?,
            ),
        ),
        _ => Err(PyValueError::new_err(format!(
            "Unknown check-in operation {name}"
        ))),
    }
}
