//! Reconstruct return links from a small set of permitted local destinations and fields.
use ge_store::settings;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::LazyLock;
use url::form_urlencoded;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct MarketQuery {
    pub q: String,
    pub view: String,
    pub access: String,
    pub sort: String,
    pub page: i64,
}
impl Default for MarketQuery {
    fn default() -> Self {
        Self {
            q: String::new(),
            view: "all".into(),
            access: "all".into(),
            sort: "name".into(),
            page: 1,
        }
    }
}
impl crate::query::Parameters for MarketQuery {
    fn check(query: &mut crate::query::Fields) {
        query.choice("view", Self::VIEWS);
        query.choice("access", Self::ACCESS);
        query.choice("sort", Self::SORTS);
        query.integer("page", None, None);
    }
}
impl MarketQuery {
    const VIEWS: &'static [&'static str] = &["all", "watchlist"];
    const ACCESS: &'static [&'static str] = &["all", "f2p", "members"];
    const SORTS: &'static [&'static str] = &["name", "margin", "targets"];
    pub fn href(&self, page: i64, tab: Option<&str>) -> String {
        let mut q = self.clone();
        q.page = page;
        if let Some(t) = tab {
            q.view = t.into();
        }
        format!("/market?{}", encode(&q))
    }
    pub fn normalize(&mut self) {
        self.q = self.q.chars().take(100).collect();
        self.page = self.page.max(1);
        for (value, allowed) in [
            (&mut self.view, Self::VIEWS),
            (&mut self.access, Self::ACCESS),
            (&mut self.sort, Self::SORTS),
        ] {
            if !allowed.contains(&value.as_str()) {
                *value = allowed[0].into();
            }
        }
    }
}
pub(crate) fn encode(data: impl Serialize) -> String {
    // Match quote_plus for spaces and the two differing punctuation characters.
    serde_urlencoded::to_string(data)
        .expect("flat query")
        .replace("%7E", "~")
        .replace('*', "%2A")
}
pub(crate) fn fields(query: &str, max: usize) -> Option<BTreeMap<String, String>> {
    if query.split('&').count() > max {
        return None;
    }
    let mut fields = BTreeMap::new();
    for (name, value) in form_urlencoded::parse(query.as_bytes()) {
        if !value.is_empty() {
            fields
                .entry(name.into_owned())
                .or_insert_with(|| value.into_owned());
        }
    }
    Some(fields)
}
fn split(s: &str, sep: char) -> (&str, &str) {
    s.split_once(sep).unwrap_or((s, ""))
}
pub(crate) fn market_return_context(url: &str) -> MarketQuery {
    let (path, query) = split(split(url, '#').0, '?');
    let vals = fields(query, 10);
    if path != "/market" || vals.is_none() {
        return MarketQuery {
            view: "watchlist".into(),
            ..MarketQuery::default()
        };
    }
    let mut vals = vals.unwrap();
    let mut q = MarketQuery {
        q: vals.remove("q").unwrap_or_default(),
        view: vals.remove("view").unwrap_or_default(),
        access: vals.remove("access").unwrap_or_default(),
        sort: vals.remove("sort").unwrap_or_default(),
        page: vals.get("page").and_then(|v| v.parse().ok()).unwrap_or(1),
    };
    q.normalize();
    q
}

pub(crate) fn item_origin(back: &str, mode: &str) -> (String, &'static str, &'static str) {
    static MARKET: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^(market-item-[0-9]+|market-h)$").unwrap());
    static POSITIONS: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^/positions#((holding|watch|bank)-[0-9]+|offer-[0-9]+-[0-9]+)$").unwrap()
    });
    static ANCHOR: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^[a-z][a-z0-9-]{0,64}$").unwrap());
    let night = mode == "overnight";
    let (base, frag) = split(back, '#');
    if back == "/market/selloffs" {
        return (back.into(), "Price outlook", "market");
    }
    if back == "/market" || back.starts_with("/market?") {
        let q = market_return_context(back);
        let mut href = q.href(q.page, None);
        if MARKET.is_match(frag) {
            href.push('#');
            href.push_str(frag);
        }
        return (
            href,
            if q.view == "watchlist" {
                "Watchlist"
            } else {
                "Market"
            },
            "market",
        );
    }
    if POSITIONS.is_match(back) {
        return (back.into(), "Items & bank", "positions");
    }
    if back.starts_with("/flip#") || back.starts_with("/flip?") {
        let mut q = fields(split(base, '?').1, 3).unwrap_or_default();
        let params = settings::load_params("session");
        let most = if params.members {
            params.slots
        } else {
            params.slots.min(3)
        };
        if q.get("budget")
            .is_some_and(|s| settings::parse_gp(s).is_err())
            || q.get("slots")
                .is_some_and(|s| !(1..=most).contains(&s.trim().parse().unwrap_or(0)))
        {
            q.clear();
        }
        let href = flip_list_url(
            q.get("budget").map(String::as_str),
            q.get("slots").map(String::as_str),
            if ANCHOR.is_match(frag) { frag } else { "" },
            night,
        );
        return (href, if night { "Overnight" } else { "Flip" }, "flip");
    }
    if night {
        ("/overnight".into(), "Overnight", "flip")
    } else {
        ("/flip".into(), "Flip", "flip")
    }
}

pub(crate) fn item_href(id: i64, back: &str, mode: &str) -> String {
    let mut q = vec![];
    if mode == "overnight" {
        q.push(("mode", mode));
    }
    if !matches!(back, "" | "/flip" | "/overnight") {
        q.push(("back", back));
    }
    let mut path = format!("/items/{id}");
    if !q.is_empty() {
        path.push('?');
        path += &encode(q);
    }
    path
}
pub(crate) fn flip_list_url(
    budget: Option<&str>,
    slots: Option<&str>,
    anchor: &str,
    overnight: bool,
) -> String {
    let mut q = vec![];
    for (name, value) in [("budget", budget), ("slots", slots)] {
        if let Some(s) = value.filter(|s| !s.is_empty()) {
            q.push((name, s));
        }
    }
    let frag = if overnight {
        q.push(("open", "overnight"));
        "overnight"
    } else {
        anchor
    };
    let mut path = String::from("/flip");
    if !q.is_empty() {
        path.push('?');
        path += &encode(q);
    }
    if !frag.is_empty() {
        path.push('#');
        path += frag;
    }
    path
}
pub(crate) fn item_return(id: i64, return_to: &str) -> Option<String> {
    let (base, query) = split(return_to, '?');
    if base != format!("/items/{id}") {
        return None;
    }
    let Some(q) = fields(query, 2) else {
        return Some(base.into());
    };
    let mode = q.get("mode").map_or("session", String::as_str);
    let (back, _, _) = item_origin(q.get("back").map_or("", String::as_str), mode);
    Some(item_href(id, &back, mode))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_reconstruct_local_links() {
        assert_eq!(item_return(99, "//elsewhere"), None);
        assert_eq!(
            item_return(99, "/items/99?back=https://example.com").unwrap(),
            "/items/99"
        );
        assert_eq!(
            item_origin("/flip?budget=1.5m&slots=3#plan-1", "overnight").0,
            "/flip?budget=1.5m&slots=3&open=overnight#overnight"
        );
        assert_eq!(
            item_origin("/flip?budget=-5&slots=3#plan-1", "session").0,
            "/flip#plan-1"
        );
        assert_eq!(
            item_origin(
                "/market?q=nice+%26+fine&view=watchlist&page=0#market-item-123",
                "session"
            )
            .0,
            "/market?q=nice+%26+fine&view=watchlist&access=all&sort=name&page=1#market-item-123"
        );
    }
}
