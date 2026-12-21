use crate::{
    Result, format, last_trades,
    navigation::{self, MarketQuery},
};
use ge_store::{config::Config, item_icons::Icons};
use minijinja::{
    Environment, Error, ErrorKind, State, Value, context,
    value::{Kwargs, Object},
};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
include!(concat!(env!("OUT_DIR"), "/assets.rs"));

pub(crate) fn asset(path: &str) -> Option<(&'static str, &'static [u8])> {
    let bytes = STATIC.iter().find(|(k, _)| *k == path)?.1;
    let mime = match path.rsplit('.').next()? {
        "js" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "webmanifest" => "application/manifest+json",
        _ => "application/octet-stream",
    };
    Some((mime, bytes))
}

#[derive(Debug)]
struct ItemIcons {
    cfg: Config,
    icons: Icons,
}
impl Object for ItemIcons {
    fn call(self: &Arc<Self>, _state: &State, args: &[Value]) -> std::result::Result<Value, Error> {
        Ok(args
            .first()
            .and_then(Value::as_i64)
            .and_then(|id| self.icons.lookup(&self.cfg).get(&id).cloned())
            .into())
    }
    fn call_method(
        self: &Arc<Self>,
        _state: &State,
        name: &str,
        _args: &[Value],
    ) -> std::result::Result<Value, Error> {
        if name != "lookup" {
            return Err(ErrorKind::UnknownMethod.into());
        }
        let lookup = self.icons.lookup(&self.cfg);
        Ok(Value::from_function(move |id: Option<i64>| {
            id.and_then(|id| lookup.get(&id).cloned())
        }))
    }
}

fn method(
    state: &State,
    value: &Value,
    name: &str,
    args: &[Value],
) -> std::result::Result<Value, Error> {
    match (name, value.as_str(), args) {
        ("format", Some("{:,}"), [arg]) if arg.is_integer() => {
            Ok(ge_core::pynum::grouped(i64::try_from(arg.clone())?).into())
        }
        ("strftime", Some(s), [arg]) if arg.as_str() == Some("%-d %B %Y") => {
            let date = s
                .parse::<jiff::civil::Date>()
                .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
            Ok(date.strftime("%-d %B %Y").to_string().into())
        }
        // serde_json maps carry string keys, including maps keyed by item id.
        ("get", _, [key, ..]) if key.is_integer() && value.get_item(key)?.is_undefined() => {
            let alt = value.get_attr(&key.to_string())?;
            if !alt.is_undefined() {
                return Ok(alt);
            }
            minijinja_contrib::pycompat::unknown_method_callback(state, value, name, args)
        }
        _ => minijinja_contrib::pycompat::unknown_method_callback(state, value, name, args),
    }
}
fn flip_item_href(
    id: i64,
    q: Value,
    anchor: &str,
    kwargs: Kwargs,
) -> std::result::Result<String, Error> {
    let night = kwargs.get::<Option<bool>>("overnight")?.unwrap_or(false);
    let read = |name| {
        q.get_attr(name)
            .ok()
            .filter(|v| v.is_true())
            .map(|v| v.to_string())
    };
    let back = navigation::flip_list_url(
        read("budget").as_deref(),
        read("slots").as_deref(),
        anchor,
        night,
    );
    Ok(navigation::item_href(
        id,
        &back,
        if night { "overnight" } else { "session" },
    ))
}
fn marker(state: &State, name: &str) -> std::result::Result<Value, Error> {
    static MARKER: AtomicU64 = AtomicU64::new(1);
    let Some(updating) = state.lookup("updating").filter(Value::is_true) else {
        return Ok("".into());
    };
    let served = updating.get_attr(name)?;
    if served.is_none() || served.is_undefined() {
        return Ok("".into());
    }
    let qs = state
        .lookup("qs")
        .filter(Value::is_true)
        .map(|s| s.to_string())
        .unwrap_or_default();
    let sep = if qs.is_empty() { '?' } else { '&' };
    let url = minijinja::filters::escape(
        state,
        &Value::from(format!("/flip/section/{name}{qs}{sep}wait=1")),
    )?;
    let id = MARKER.fetch_add(1, Ordering::Relaxed);
    let at = served.get_attr("computed_at")?;
    Ok(Value::from_safe_string(format!(
        r##"<i hidden data-updating="{at}" id="upd-{name}-{id}" hx-get="{url}" hx-trigger="load delay:200ms" hx-target="#{name}" hx-swap="morph:outerHTML" hx-ext="morph"></i>"##
    )))
}

// Template maps use integer item ids as in the request data. JSON carries
// these keys as decimal strings. Restore them before membership and indexing.
fn template_value(v: serde_json::Value) -> Value {
    use serde_json::Value as Json;
    match v {
        Json::Object(map) => map
            .into_iter()
            .map(|(key, value)| {
                let k = match key.parse::<i64>() {
                    Ok(n) if n.to_string() == key => Value::from(n),
                    _ => Value::from(key),
                };
                (k, template_value(value))
            })
            .collect(),
        Json::Array(values) => values.into_iter().map(template_value).collect(),
        other => Value::from_serialize(other),
    }
}

pub(crate) struct Templates(Environment<'static>);
impl Templates {
    pub fn new(cfg: &Config, checkins: bool) -> Result<Self> {
        let mut env = Environment::new();
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(method);
        // Match Jinja's escaping in attributes and text. MiniJinja also escapes
        // slashes by default, changing otherwise identical relative URLs.
        env.set_formatter(|out, state, value| {
            if !value.is_safe()
                && state.auto_escape() == minijinja::AutoEscape::Html
                && let Some(s) = value.as_str()
            {
                let mut start = 0;
                for (i, b) in s.bytes().enumerate() {
                    let entity = match b {
                        b'&' => "&amp;",
                        b'<' => "&lt;",
                        b'>' => "&gt;",
                        b'"' => "&#34;",
                        39 => "&#39;",
                        _ => continue,
                    };
                    out.write_str(&s[start..i])?;
                    out.write_str(entity)?;
                    start = i + 1;
                }
                out.write_str(&s[start..])?;
                return Ok(());
            }
            minijinja::escape_formatter(out, state, value)
        });
        format::register(&mut env, &cfg.display_tz)?;
        env.add_global("show_checkins", checkins);
        env.add_global(
            "item_icon",
            Value::from_object(ItemIcons {
                cfg: cfg.clone(),
                icons: Icons::default(),
            }),
        );
        env.add_global(
            "last_trades",
            Value::from_object(last_trades::Reader(cfg.clone())),
        );
        env.add_function("updating_marker", marker);
        env.add_function(
            "item_href",
            |id: i64, back: Option<&str>, mode: Option<&str>| {
                navigation::item_href(id, back.unwrap_or(""), mode.unwrap_or("session"))
            },
        );
        env.add_function("flip_item_href", flip_item_href);
        for &(name, source) in TEMPLATES {
            if name == "calibration.html" {
                env.add_template_owned(
                    name,
                    source.replace("test.counts[(t, a)]", "test.counts[t][a]"),
                )?;
            } else {
                env.add_template(name, source)?;
            }
        }
        Ok(Self(env))
    }
    pub fn render(
        &self,
        base: &str,
        public: bool,
        name: &str,
        ctx: serde_json::Value,
    ) -> Result<String> {
        let root = base.to_string();
        let static_url = Value::from_function(
            move |_route: &str, kw: Kwargs| -> std::result::Result<String, Error> {
                let path = kw.get::<String>("path")?;
                Ok(format!("{root}/static/{path}"))
            },
        );
        let request = context! {
            base_url=>format!("{base}/"),
            url=>context!{netloc=>base.split_once("://").map_or(base,|(_,n)|n)},
            scope=>context!{state=>context!{public_accounts=>public}},
            url_for=>static_url,
        };
        let page_url = if name == "market.html" {
            let query: MarketQuery = serde_json::from_value(ctx.clone())?;
            Value::from_function(move |page: i64, tab: Option<&str>| query.href(page, tab))
        } else {
            Value::UNDEFINED
        };
        Ok(self
            .0
            .get_template(name)?
            .render(context! {request,page_url,..template_value(ctx)})?)
    }
}

#[cfg(test)]
mod row_tests;
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compile_and_render() {
        let t = Templates::new(&Config::default(), false).unwrap();
        let html = t
            .render(
                "https://example.test",
                true,
                "connect.html",
                serde_json::json!({"active_page":"connect"}),
            )
            .unwrap();
        assert!(html.contains("https://example.test/static/share.png"));
        assert!(html.contains("data-public-account=\"1\""));
        assert!(asset("favicon.svg").is_some());
        assert!(asset("../templates/base.html").is_none());
    }

    /// `-x.y` written inside a `{{ }}` or `{% %}` tag, as unary minus.
    fn negated_attributes(source: &str) -> Vec<&str> {
        let mut found = vec![];
        let mut rest = source;
        while let Some(open) = rest.find(['{']) {
            rest = &rest[open + 1..];
            let close = match rest.as_bytes().first() {
                Some(b'{') => "}}",
                Some(b'%') => "%}",
                _ => continue,
            };
            let body = &rest[1..rest.find(close).unwrap_or(rest.len())];
            let b = body.as_bytes();
            for i in (0..b.len()).filter(|&i| b[i] == b'-') {
                let unary = body[..i]
                    .trim_end()
                    .bytes()
                    .last()
                    .is_some_and(|c| b"(,=~*+/<>[".contains(&c));
                let end = body[i + 1..]
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .map_or(b.len(), |n| i + 1 + n);
                if unary && end > i + 1 && matches!(b.get(end), Some(b'.' | b'[')) {
                    found.push(&body[i..=end]);
                }
            }
        }
        found
    }

    /// MiniJinja binds unary minus tighter than attribute access, unlike
    /// Jinja: `-r.total_gp` negates `r`, and fails only when that branch renders.
    #[test]
    fn unary_minus_wraps_attribute_access() {
        assert_eq!(
            negated_attributes("{{ (-r.gp)|gp }} {{ '%d'|format(-h.d * 2) }}"),
            ["-r.", "-h."]
        );
        let fine = "{%- if a - b.c -%}{{ -(r.gp) }} {{ -1 }}<i class=\"act-m\">";
        assert!(negated_attributes(fine).is_empty());
        let found = TEMPLATES
            .iter()
            .flat_map(|&(name, source)| {
                negated_attributes(source)
                    .into_iter()
                    .map(move |s| (name, s))
            })
            .collect::<Vec<_>>();
        assert!(found.is_empty(), "write -(x.y), not -x.y: {found:?}");
    }
}
