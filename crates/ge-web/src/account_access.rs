//! Public onboarding and browser sessions. Until a session is admitted,
//! these handlers read only the credential registry and bundled assets.

use crate::{Error, Result, blocking, public::Context, templates};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{Path, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{Html, IntoResponse, Redirect, Response},
    routing::{get, post},
};
use ge_store::accounts::{DEVICE_COOKIE, DEVICE_SECONDS};
use serde_json::{Value, json};
use std::net::{IpAddr, Ipv6Addr};

pub(super) const MAX_BODY: usize = 1024;
const DESCRIPTION: &str = "Tells you what to flip on the OSRS Grand Exchange: what to buy, at what price, how many, and what to sell it for. Reads your offers through the GE Bridge RuneLite plugin.";

// Explicit exceptions only. Adding a private asset never makes it public.
const PUBLIC_FILES: [(&str, &str); 9] = [
    ("/static/favicon.svg", "favicon.svg"),
    ("/static/icon-32.png", "icon-32.png"),
    ("/static/icon-180.png", "icon-180.png"),
    ("/static/icon-192.png", "icon-192.png"),
    ("/static/icon-512.png", "icon-512.png"),
    ("/static/share.png", "share.png"),
    ("/static/manifest.webmanifest", "manifest.webmanifest"),
    ("/favicon.ico", "icon-32.png"),
    ("/static/account-access.js", "account-access.js"),
];

pub(super) fn routes() -> Router<Context> {
    let mut router = Router::new()
        .route("/", get(front))
        .route("/access", get(access))
        .route("/access/{action}", post(update));
    for (path, name) in PUBLIC_FILES {
        router = router.route(
            path,
            get(move || async move {
                let (mime, bytes) =
                    templates::asset(name).ok_or_else(|| Error::http(404, "Not Found"))?;
                Ok::<_, Error>(([(header::CONTENT_TYPE, mime)], bytes))
            }),
        );
    }
    router
}

/// A missing device is normal for new visitors. An ambiguous device cookie
/// cannot be used to select a store or to combine a session with a collector.
pub(super) fn device(headers: &HeaderMap) -> Option<&str> {
    let mut token = None;
    for header in headers.get_all(header::COOKIE) {
        for pair in header.to_str().ok()?.split(';') {
            let Some((name, value)) = pair.trim().split_once('=') else {
                continue;
            };
            if name.trim() == DEVICE_COOKIE {
                if token.is_some() {
                    return None;
                }
                token = Some(value.trim());
            }
        }
    }
    Some(token.unwrap_or_default())
}

pub(super) fn set_device_cookie(response: &mut Response, session: &str) -> Result<()> {
    let age = if session.is_empty() {
        0
    } else {
        DEVICE_SECONDS
    };
    let text = format!(
        "{DEVICE_COOKIE}={session}; HttpOnly; Max-Age={age}; Path=/; SameSite=strict; Secure"
    );
    response.headers_mut().append(
        header::SET_COOKIE,
        HeaderValue::from_str(&text)
            .map_err(|_| Error::Invalid("Invalid session cookie".into()))?,
    );
    Ok(())
}

fn private(mut response: Response) -> Response {
    let headers = response.headers_mut();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    response
}

async fn front(State(ctx): State<Context>, headers: HeaderMap) -> Result<Response> {
    blocking(move || {
        let token = device(&headers).unwrap_or_default();
        let (store, renewed) = ctx.registry.use_device(token, ctx.now())?;
        if store.is_some() {
            let mut response = Redirect::to("/flip").into_response();
            if renewed {
                set_device_cookie(&mut response, token)?;
            }
            return Ok(response);
        }
        let context = json!({"session_days":DEVICE_SECONDS/86400,"description":DESCRIPTION});
        let html = ctx
            .templates
            .render(&ctx.origin, false, "welcome.html", context)?;
        Ok(private(Html(html).into_response()))
    })
    .await
}

async fn access(State(ctx): State<Context>, headers: HeaderMap) -> Result<Response> {
    blocking(move || {
        let token = device(&headers).unwrap_or_default();
        let (store, renewed) = ctx.registry.use_device(token, ctx.now())?;
        let guest = store.as_deref().is_some_and(|s| s != "default");
        let context = json!({"signed_in":store.is_some(),"visitor_account":guest});
        let html = ctx
            .templates
            .render(&ctx.origin, true, "account_access.html", context)?;
        let mut response = private(Html(html).into_response());
        if renewed {
            set_device_cookie(&mut response, token)?;
        }
        Ok(response)
    })
    .await
}

/// Trust a single gateway-provided address. IPv4-mapped addresses share
/// their IPv4 key. Ordinary IPv6 clients get one budget per /64.
fn client_key(headers: &HeaderMap, header: &str) -> Option<String> {
    let mut values = headers.get_all(header).iter();
    let value = values.next()?.to_str().ok()?.trim();
    if values.next().is_some() {
        return None;
    }
    Some(match value.parse::<IpAddr>().ok()? {
        IpAddr::V4(v4) => v4.to_string(),
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => v4.to_string(),
            None => {
                let network = Ipv6Addr::from(u128::from(v6) & (u128::MAX << 64));
                format!("{network}/64")
            }
        },
    })
}

// Match Registry.connect's optional owner claim. A malformed, nonempty
// claim must fail before enrollment can allocate an unrelated visitor.
fn owner_claim<'a>(value: &'a Value, digest: &str) -> Result<&'a str> {
    match value {
        Value::String(claim) => Ok(claim),
        Value::Null | Value::Bool(false) => Ok(""),
        Value::Number(n) if n.as_f64() == Some(0.) => Ok(""),
        Value::Array(a) if a.is_empty() => Ok(""),
        Value::Object(o) if o.is_empty() => Ok(""),
        _ => {
            // The folder is checked before looking up a claim, including
            // when the submitted JSON has the wrong type for both fields.
            ge_store::accounts::validate_folder_digest(digest)?;
            Err(Error::http(
                403,
                "The owner setup link is invalid or has expired.",
            ))
        }
    }
}

fn dispatch(
    ctx: &Context,
    action: &str,
    data: &Value,
    token: &str,
    client: Option<&str>,
) -> Result<Response> {
    let now = ctx.now();
    let registry = &ctx.registry;
    let field = |key: &str| data[key].as_str().unwrap_or_default();
    let mut result = json!({});
    let credentials = match action {
        "connect" => registry.connect(
            &ctx.cfg,
            field("digest"),
            token,
            owner_claim(&data["owner_claim"], field("digest"))?,
            client,
            now,
        )?,
        "check" => {
            let store = registry.device(token, now)?.unwrap_or_default();
            if !registry.matches(&store, field("digest"))? {
                return Err(Error::http(
                    403,
                    "This folder belongs to a different account. Choose the linked folder.",
                ));
            }
            Default::default()
        }
        "pair" | "collector" | "recovery" => {
            result[action] = json!(registry.issue(token, action, now)?);
            Default::default()
        }
        "redeem" | "recover" => {
            if registry.device(token, now)?.is_some() {
                return Err(Error::http(
                    409,
                    "Sign out of this browser before linking it to another account.",
                ));
            }
            let kind = if action == "redeem" {
                "pair"
            } else {
                "recovery"
            };
            registry.redeem(field("code"), kind, now)?
        }
        "logout" => {
            registry.logout(token, now)?;
            Default::default()
        }
        "revoke-collector" => {
            registry.revoke_collector(token, now)?;
            Default::default()
        }
        _ => return Err(Error::http(404, "Page not found.")),
    };
    if let Some(recovery) = credentials.recovery {
        result["recovery"] = json!(recovery);
    }
    let mut response = Json(result).into_response();
    if let Some(session) = credentials.session {
        set_device_cookie(&mut response, &session)?;
    } else if action == "logout" {
        set_device_cookie(&mut response, "")?;
    } else if !token.is_empty() && registry.use_device(token, now)?.1 {
        set_device_cookie(&mut response, token)?;
    }
    Ok(response)
}

async fn apply(ctx: Context, action: String, headers: HeaderMap, body: Bytes) -> Result<Response> {
    if !ctx.same_origin(&headers) {
        return Err(Error::http(
            403,
            "Open the secure account page and try again.",
        ));
    }
    let mime = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split(';').next())
        .map(str::trim);
    if mime != Some("application/json") {
        return Err(Error::http(415, "Expected a JSON request."));
    }
    if body.len() > MAX_BODY {
        return Err(Error::http(413, "Request too large."));
    }
    let data: Value =
        serde_json::from_slice(&body).map_err(|_| Error::http(400, "Invalid request."))?;
    if !data.is_object() {
        return Err(Error::http(400, "Invalid request."));
    }
    let token = device(&headers)
        .ok_or_else(|| Error::http(401, "Connect this browser first."))?
        .to_owned();
    if action == "delete" {
        if data != json!({"confirm":"DELETE"}) {
            return Err(Error::http(
                400,
                "Type DELETE to confirm permanent deletion.",
            ));
        }
        ctx.delete(token).await?;
        let mut response = Json(json!({})).into_response();
        set_device_cookie(&mut response, "")?;
        return Ok(response);
    }
    let client = ctx
        .cfg
        .client_address_header
        .as_deref()
        .and_then(|h| client_key(&headers, h));
    blocking(move || dispatch(&ctx, &action, &data, &token, client.as_deref())).await
}

async fn update(
    State(ctx): State<Context>,
    Path(action): Path<String>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response> {
    let error = |status: StatusCode, message: String| {
        (status, Json(json!({"error":message}))).into_response()
    };
    Ok(private(match apply(ctx, action, headers, body).await {
        Ok(response) => response,
        Err(Error::Http { status, message }) => error(status, message),
        Err(Error::Store(ge_store::Error::Access { status, message })) => error(
            StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            message,
        ),
        Err(err) => return Err(err),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_forwarded_address_only() {
        for (values, expected) in [
            (vec!["198.51.100.7"], Some("198.51.100.7")),
            (vec![" 198.51.100.7 "], Some("198.51.100.7")),
            (vec!["::ffff:198.51.100.7"], Some("198.51.100.7")),
            (vec!["2001:db8:1:2:3:4:5:6"], Some("2001:db8:1:2::/64")),
            (vec!["2001:db8:1:2::9"], Some("2001:db8:1:2::/64")),
            (vec![], None),
            (vec!["198.51.100.7", "203.0.113.1"], None),
            (vec!["198.51.100.7, 203.0.113.1"], None),
            (vec!["unknown"], None),
            (vec![""], None),
        ] {
            let mut headers = HeaderMap::new();
            for value in values {
                headers.append("x-ge-client", value.parse().unwrap());
            }
            assert_eq!(client_key(&headers, "X-GE-Client").as_deref(), expected);
        }
    }
}
