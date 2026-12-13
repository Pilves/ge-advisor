//! Operations on the ordered, heterogeneous explanation fields in a candidate.

use serde_json::Value;

/// Build only the fields belonging to the current stage. Later stages extend the
/// same map, preserving the insertion order of every key, including overrides.
macro_rules! numbers {
    ($($key:literal: $value:expr),+ $(,)?) => {
        $crate::model::Numbers::from_iter([
            $(($key.to_owned(), serde_json::json!($value))),+
        ])
    };
}
pub(crate) use numbers;

/// Fields such as age of a completely unknown feed can be infinite. JSON null
/// already means missing evidence, so preserve the distinction for the shim.
pub(crate) fn float_value(x: f64) -> Value {
    match x {
        f64::INFINITY => "Infinity".into(),
        f64::NEG_INFINITY => "-Infinity".into(),
        _ => x.into(),
    }
}

pub(crate) fn product(price: i64, qty: i64) -> Option<i64> {
    i64::try_from(i128::from(price) * i128::from(qty)).ok()
}
