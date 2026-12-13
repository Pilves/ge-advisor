//! CPython stable-ABI entry points. Structured arguments use the same serde
//! contracts as the native screens. No formulas are reimplemented here.
use ge_core::{model::Gp, tax as money};
use pyo3::{
    exceptions::{PyOverflowError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyInt, PyTuple},
};
use serde::{Serialize, de::DeserializeOwned};

mod advice;
mod checkins;
mod conversions;
mod engine;

fn extract_exempt(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    value.is_truthy()
}

fn gp(value: &Bound<'_, PyAny>, name: &str) -> PyResult<i64> {
    if value.is_instance_of::<PyBool>() || !value.is_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be int gp, got {}",
            value.get_type().name()?
        )));
    }
    let raw = value.extract::<i64>()?;
    Gp::try_from(raw)
        .map(Gp::get)
        .map_err(|_| PyValueError::new_err(format!("{name} must be >= 0, got {raw}")))
}

#[pyfunction(signature=(price,exempt=false))]
fn tax(
    price: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_exempt)] exempt: bool,
) -> PyResult<i64> {
    Ok(money::tax(gp(price, "price")?, exempt))
}
#[pyfunction(signature=(price,exempt=false))]
fn net_proceeds(
    price: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_exempt)] exempt: bool,
) -> PyResult<i64> {
    Ok(money::net_proceeds(gp(price, "price")?, exempt))
}
#[pyfunction(signature=(cost,exempt=false))]
fn break_even_ask(
    cost: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_exempt)] exempt: bool,
) -> PyResult<i64> {
    money::checked_break_even_ask(gp(cost, "cost")?, exempt)
        .ok_or_else(|| PyOverflowError::new_err("break-even ask outside i64"))
}
#[pyfunction(signature=(bid,ask,exempt=false))]
fn unit_profit(
    bid: &Bound<'_, PyAny>,
    ask: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_exempt)] exempt: bool,
) -> PyResult<i64> {
    Ok(money::unit_profit(gp(bid, "bid")?, gp(ask, "ask")?, exempt))
}
#[pyfunction(signature=(ask,exempt=false))]
fn off_round_ask(
    ask: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = extract_exempt)] exempt: bool,
) -> PyResult<i64> {
    Ok(money::off_round_ask(gp(ask, "ask")?, exempt))
}

struct Arguments<'a, 'py>(&'a Bound<'py, PyTuple>);

impl<'py> Arguments<'_, 'py> {
    fn get<T: DeserializeOwned>(&self, index: usize) -> PyResult<T> {
        Ok(pythonize::depythonize(&self.0.get_item(index)?)?)
    }
    fn output<T: Serialize>(&self, x: T) -> PyResult<Bound<'py, PyAny>> {
        Ok(pythonize::pythonize(self.0.py(), &x)?)
    }
}

#[pyfunction(signature=(name,*args))]
fn call<'py>(name: &str, args: &Bound<'py, PyTuple>) -> PyResult<Bound<'py, PyAny>> {
    let args = Arguments(args);
    match name.split('.').next() {
        Some("conversions") => conversions::call(name, &args),
        Some("checkins" | "visit_rank" | "visit_sizes") => checkins::call(name, &args),
        Some(
            "end_of_session" | "start_of_day" | "idle_slots" | "verdict" | "indicators"
            | "placement" | "shadow" | "overnight_signals" | "ml_slot",
        ) => advice::call(name, &args),
        _ => engine::call(name, &args),
    }
}

#[pymodule]
fn _ge(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tax, m)?)?;
    m.add_function(wrap_pyfunction!(net_proceeds, m)?)?;
    m.add_function(wrap_pyfunction!(break_even_ask, m)?)?;
    m.add_function(wrap_pyfunction!(unit_profit, m)?)?;
    m.add_function(wrap_pyfunction!(off_round_ask, m)?)?;
    m.add_function(wrap_pyfunction!(call, m)?)?;
    m.add("TAX_CAP", money::TAX_CAP)?;
    m.add("TAX_RATE_PERCENT", money::TAX_RATE_PERCENT)?;
    m.add("ROUND_ASK_MAX", money::ROUND_ASK_MAX)?;
    Ok(())
}
