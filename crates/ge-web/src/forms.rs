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

pub(crate) struct Form<T, const STRICT: bool = false>(pub T);

/// For actions where an omitted field has broader effects than a named value.
/// Reject ambiguous controls before collapsing the pairs into a map.
pub(crate) type StrictForm<T> = Form<T, true>;

fn invalid() -> Error {
    Error::http(422, "Invalid form")
}

impl<T: DeserializeOwned, S: Send + Sync, const STRICT: bool> FromRequest<S> for Form<T, STRICT> {
    type Rejection = Error;

    async fn from_request(request: Request, state: &S) -> Result<Self> {
        let mut types = request.headers().get_all(header::CONTENT_TYPE).iter();
        let kind = types.next();
        if STRICT && types.next().is_some() {
            return Err(invalid());
        }
        let media = kind
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(';').next())
            .unwrap_or("")
            .trim();
        let mut fields = BTreeMap::new();
        let mut add = |key: String, value: String| {
            if fields.insert(key, value).is_some() && STRICT {
                return Err(invalid());
            }
            Ok(())
        };
        if media.eq_ignore_ascii_case("multipart/form-data") {
            let mut input = Multipart::from_request(request, state)
                .await
                .map_err(|_| invalid())?;
            let mut count = 0;
            while let Some(field) = input.next_field().await.map_err(|_| invalid())? {
                count += 1;
                if count > 1000 || field.file_name().is_some() {
                    return Err(invalid());
                }
                let key = field.name().ok_or_else(invalid)?.to_owned();
                add(key, field.text().await.map_err(|_| invalid())?)?;
            }
        } else {
            let encoded = media.eq_ignore_ascii_case("application/x-www-form-urlencoded");
            let has_type = kind.is_some();
            let body = Bytes::from_request(request, state)
                .await
                .map_err(|e| Error::http(e.status().as_u16(), "Failed to read form"))?;
            if !encoded && (!body.is_empty() || (STRICT && has_type)) {
                return Err(Error::http(415, "Expected a form"));
            }
            // The URL decoder ignores empty pairs and treats a bare key like
            // an empty control. Neither is an explicit reset.
            if STRICT && !body.is_empty() && body.split(|&b| b == b'&').any(|p| !p.contains(&b'='))
            {
                return Err(invalid());
            }
            for (key, value) in url::form_urlencoded::parse(&body) {
                add(key.into_owned(), value.into_owned())?;
            }
        }
        // Ordinary scalar controls keep their last value. Decode numbers
        // and optional controls from the same mapping for both encodings.
        let encoded = serde_urlencoded::to_string(fields).map_err(|_| invalid())?;
        serde_urlencoded::from_str(&encoded)
            .map(Self)
            .map_err(|_| invalid())
    }
}
