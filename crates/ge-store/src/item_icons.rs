//! The page links to an item picture by filename. The server never downloads pictures.
use crate::{Result, config::Config, db};
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, utf8_percent_encode};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const WIKI_IMAGES: &str = "https://oldschool.runescape.wiki/images/";
const ESCAPE: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'_')
    .remove(b'.')
    .remove(b'-')
    .remove(b'~');

pub fn url(icon: Option<&str>) -> Option<String> {
    let file = icon.filter(|s| !s.is_empty())?.replace(' ', "_");
    Some(format!(
        "{WIKI_IMAGES}{}",
        utf8_percent_encode(&file, ESCAPE)
    ))
}

pub type Pictures = Arc<BTreeMap<i64, String>>;
#[derive(Default, Debug)]
pub struct Icons {
    loaded: Mutex<Option<(Instant, Pictures)>>,
}
impl Icons {
    /// Capture one mapping for a page. An unpopulated mapping is retried on the next request.
    pub fn lookup(&self, cfg: &Config) -> Pictures {
        let mut loaded = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((at, pictures)) = loaded.as_ref()
            && at.elapsed() <= Duration::from_secs(3600)
        {
            return pictures.clone();
        }
        let pictures = Self::read(cfg).unwrap_or_default();
        *loaded = (!pictures.is_empty()).then(|| (Instant::now(), pictures.clone()));
        pictures
    }
    fn read(cfg: &Config) -> Result<Pictures> {
        let c = db::market_connection(cfg, true)?;
        let mut stmt = c.prepare("SELECT item_id,icon FROM items WHERE icon IS NOT NULL")?;
        let mut out = BTreeMap::new();
        for row in stmt.query_map([], |r| Ok((r.get(0)?, r.get::<_, String>(1)?)))? {
            let (id, file) = row?;
            if let Some(link) = url(Some(&file)) {
                out.insert(id, link);
            }
        }
        Ok(Arc::new(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn path_encodes_even_separators() {
        assert_eq!(url(None), None);
        assert_eq!(url(Some("")), None);
        assert_eq!(
            url(Some("Abyssal dagger (p++)/1.png")),
            Some(format!("{WIKI_IMAGES}Abyssal_dagger_%28p%2B%2B%29%2F1.png"))
        );
    }
}
