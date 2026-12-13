//! Exact quantities cross the Python boundary as integers or reduced
//! fractions in text form. All pricing and inference stays in ge-core.
use crate::Arguments;
use ge_core::conversions::{self as cv, Qty, Quote, Reading, Series};
use pyo3::{
    exceptions::{PyIndexError, PyOverflowError, PyValueError},
    prelude::*,
};

pub(crate) fn call<'py>(name: &str, a: &Arguments<'_, 'py>) -> PyResult<Bound<'py, PyAny>> {
    let size = |n: Option<i64>| {
        n.ok_or_else(|| PyOverflowError::new_err("quantity outside the supported range"))
    };
    match name {
        "conversions.quote" => a.output(cv::quote(&a.get(0)?, &a.get(1)?, a.get(2)?, &a.get(3)?)),
        "conversions.median" => a.output(
            cv::median(&a.get::<Vec<Qty>>(0)?)
                .ok_or_else(|| PyIndexError::new_err("list index out of range"))?,
        ),
        "conversions.percentile" => a.output(
            cv::percentile(&a.get::<Vec<Qty>>(0)?, a.get(1)?)
                .ok_or_else(|| PyIndexError::new_err("list index out of range"))?,
        ),
        "conversions.volume_ok" => a.output(cv::volume_ok(&a.get(0)?, &a.get(1)?, a.get(2)?)),
        "conversions.caps" => a.output(cv::caps(&a.get(0)?, &a.get(1)?, a.get(2)?, &a.get(3)?)),
        "conversions.readings" => a.output(cv::readings(
            &a.get(0)?,
            &a.get::<Series>(1)?,
            a.get(2)?,
            &a.get(3)?,
            &a.get(4)?,
        )),
        "conversions.can_reach_floor" => {
            a.output(cv::can_reach_floor(a.get::<Option<Quote>>(0)?.as_ref()))
        }
        "conversions.position_actions" => {
            a.output(size(cv::position_actions(&a.get(0)?, a.get(1)?))?)
        }
        "conversions.fires" => {
            a.output(cv::fires(a.get::<Option<Reading>>(0)?.as_ref(), a.get(1)?))
        }
        "conversions.unusual" => a.output(cv::unusual(
            a.get::<Option<Reading>>(0)?.as_ref(),
            a.get::<Option<Reading>>(1)?.as_ref(),
            a.get(2)?,
        )),
        "conversions.actions_allowed" => a.output(size(cv::actions_allowed(
            &a.get(0)?,
            &a.get(1)?,
            a.get(2)?,
            &a.get(3)?,
        ))?),
        "conversions.affordable_batch" => a.output(
            cv::affordable_batch(&a.get(0)?, &a.get(1)?, a.get(2)?, a.get(3)?)
                .ok_or_else(|| PyValueError::new_err("input and consumable price count differs"))?,
        ),
        _ => Err(PyValueError::new_err(format!(
            "Unknown conversion operation {name}"
        ))),
    }
}
