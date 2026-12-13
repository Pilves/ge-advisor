//! Browser form controls accept both encodings and may all be optional.
//! Empty HTMX posts have no Content-Type. Keep malformed or oversized bodies
//! distinct from a form that intentionally omits every value.
use crate::{Error, Result};
use axum::{
    body::Bytes,
    extract::{FromRequest, Multipart, Request},
    http::header,
};
use serde::de::DeserializeOwned;
use std::collections::BTreeMap;

pub(crate) struct Form<T>(pub T);

fn invalid() -> Error {
    Error::http(422, "Invalid form")
}

impl<T: DeserializeOwned, S: Send + Sync> FromRequest<S> for Form<T> {
    type Rejection = Error;

    async fn from_request(request: Request, state: &S) -> Result<Self> {
        let media = request
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(';').next())
            .unwrap_or("")
            .trim();
        let fields: BTreeMap<String, String> = if media.eq_ignore_ascii_case("multipart/form-data")
        {
            let mut input = Multipart::from_request(request, state)
                .await
                .map_err(|_| invalid())?;
            let mut pairs = BTreeMap::new();
            let mut count = 0;
            while let Some(field) = input.next_field().await.map_err(|_| invalid())? {
                count += 1;
                if count > 1000 || field.file_name().is_some() {
                    return Err(invalid());
                }
                let key = field.name().ok_or_else(invalid)?.to_owned();
                pairs.insert(key, field.text().await.map_err(|_| invalid())?);
            }
            pairs
        } else {
            let encoded = media.eq_ignore_ascii_case("application/x-www-form-urlencoded");
            let body = Bytes::from_request(request, state)
                .await
                .map_err(|e| Error::http(e.status().as_u16(), "Failed to read form"))?;
            if !encoded && !body.is_empty() {
                return Err(Error::http(415, "Expected a form"));
            }
            serde_urlencoded::from_bytes(&body).map_err(|_| invalid())?
        };
        // Scalar controls take the last value when a field occurs more than
        // once. Decode numbers and optional controls from the same mapping.
        let encoded = serde_urlencoded::to_string(fields).map_err(|_| invalid())?;
        serde_urlencoded::from_str(&encoded)
            .map(Self)
            .map_err(|_| invalid())
    }
}
