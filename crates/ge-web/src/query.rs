//! Page query parameters follow the saved links and validation responses of
//! the reference server. A repeated scalar takes its last value, and a bad
//! address reports every invalid field in parameter order.
use crate::error::Detail;
use axum::{
    Extension, Json,
    extract::FromRequestParts,
    http::{StatusCode, request::Parts},
    response::{IntoResponse, Response},
};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(crate) struct Query<T>(pub T);

pub(crate) trait Parameters: DeserializeOwned {
    fn check(_query: &mut Fields) {}
}

#[derive(Default)]
pub(crate) struct Fields {
    values: BTreeMap<String, String>,
    errors: Vec<Value>,
}

impl Fields {
    pub fn choice(&mut self, key: &str, allowed: &[&str]) {
        let Some(value) = self.values.get(key) else {
            return;
        };
        if !allowed.contains(&value.as_str()) {
            let (last, first) = allowed.split_last().expect("nonempty list of choices");
            let expected = format!("'{}' or '{last}'", first.join("', '"));
            self.errors.push(json!({
                "type":"literal_error", "loc":["query",key], "input":value,
                "msg":format!("Input should be {expected}"), "ctx":{"expected":expected},
            }));
        }
    }

    pub fn integer(&mut self, key: &str, min: Option<i64>, max: Option<i64>) {
        let Some(value) = self.values.get_mut(key) else {
            return;
        };
        let Some(number) = integer(value) else {
            self.errors.push(json!({
                "type":"int_parsing", "loc":["query",key], "input":value,
                "msg":"Input should be a valid integer, unable to parse string as an integer",
            }));
            return;
        };
        if let Some(min) = min.filter(|&lo| number < lo) {
            self.errors.push(json!({
                "type":"greater_than_equal", "loc":["query",key], "input":value,
                "msg":format!("Input should be greater than or equal to {min}"), "ctx":{"ge":min},
            }));
        } else if let Some(max) = max.filter(|&hi| number > hi) {
            self.errors.push(json!({
                "type":"less_than_equal", "loc":["query",key], "input":value,
                "msg":format!("Input should be less than or equal to {max}"), "ctx":{"le":max},
            }));
        } else {
            *value = number.to_string();
        }
    }
}

fn integer(value: &str) -> Option<i64> {
    let value = value.trim();
    let whole = if let Some((whole, decimals)) = value.split_once('.') {
        if decimals.is_empty() || !decimals.bytes().all(|c| c == b'0') {
            return None;
        }
        whole
    } else {
        value
    };
    if !whole.contains('_') {
        return whole.parse().ok();
    }
    let digits = whole.strip_prefix(['+', '-']).unwrap_or(whole);
    if digits
        .split('_')
        .any(|s| s.is_empty() || !s.bytes().all(|c| c.is_ascii_digit()))
    {
        return None;
    }
    whole.replace('_', "").parse().ok()
}

impl<T: Parameters, S: Send + Sync> FromRequestParts<S> for Query<T> {
    type Rejection = Response;

    async fn from_request_parts(parts: &mut Parts, _: &S) -> Result<Self, Response> {
        let query = parts.uri.query().unwrap_or_default();
        let mut fields = Fields {
            values: url::form_urlencoded::parse(query.as_bytes())
                .into_owned()
                .collect(),
            errors: Vec::new(),
        };
        T::check(&mut fields);
        if fields.errors.is_empty() {
            let data = serde_urlencoded::to_string(fields.values).expect("flat string map");
            if let Ok(value) = serde_urlencoded::from_str(&data) {
                return Ok(Self(value));
            }
        }
        Err((
            StatusCode::UNPROCESSABLE_ENTITY,
            Extension(Detail(String::new())),
            Json(json!({"detail":fields.errors})),
        )
            .into_response())
    }
}
