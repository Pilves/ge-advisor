//! A forecast is visible only during its publication window and after full validation.
use rustix::fs::{Mode, OFlags, open};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const MAX_BYTES: u64 = 64 * 1024;
const GRID: i64 = 1800;
#[derive(Serialize, Deserialize)]
pub(crate) struct Levels {
    pub item_id: i32,
    reference_gp: f64,
    low_p50_gp: i64,
    low_p10_gp: i64,
}
impl Levels {
    fn valid(&self) -> bool {
        self.item_id > 0
            && self.reference_gp > 0.0
            && self.reference_gp <= i64::MAX as f64
            && self.low_p10_gp > 0
            && self.low_p10_gp <= self.low_p50_gp
    }
}
#[derive(Serialize, Deserialize)]
pub(crate) struct Forecast {
    #[serde(flatten)]
    pub levels: Levels,
    drop_probability: f64,
    alert: bool,
}
#[derive(Serialize, Deserialize)]
pub(crate) struct Early {
    #[serde(flatten)]
    pub levels: Levels,
    onset_probability: f64,
    onset_item_baseline: f64,
}
#[derive(Serialize, Deserialize)]
pub(crate) struct Outlook {
    status: String,
    issued_at: i64,
    as_of: i64,
    horizon_end: i64,
    eligible_items: usize,
    pub early_watch: Option<Early>,
    pub rows: Vec<Forecast>,
}
impl Outlook {
    fn valid(&self, now: i64) -> bool {
        let mut ids = BTreeSet::new();
        if self.as_of % GRID != 0
            || self.as_of.checked_add(GRID) != Some(self.horizon_end)
            || !(self.as_of.saturating_sub(300)..=self.as_of).contains(&self.issued_at)
            || !(self.issued_at..self.horizon_end).contains(&now)
            || self.rows.len() > 10
            || !self.rows.iter().all(|r| {
                r.levels.valid()
                    && ids.insert(r.levels.item_id)
                    && (0.0..=1.0).contains(&r.drop_probability)
            })
            || self.early_watch.as_ref().is_some_and(|e| {
                !e.levels.valid()
                    || !(0.0..=1.0).contains(&e.onset_probability)
                    || !(0.0..=1.0).contains(&e.onset_item_baseline)
            })
        {
            return false;
        }
        match self.status.as_str() {
            "no_eligible_items" => {
                self.rows.is_empty() && self.eligible_items == 0 && self.early_watch.is_none()
            }
            "scored" => !self.rows.is_empty() && self.rows.len() <= self.eligible_items,
            _ => false,
        }
    }
}
pub(crate) fn read_outlook(path: &Path, now: i64) -> Option<Outlook> {
    let file = path.parent()?.join("selloff-outlook.json");
    // Open once, refusing symlinks, directories and writers waiting on a pipe.
    let fd = open(
        file,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .ok()?;
    let f = File::from(fd);
    if !f.metadata().ok()?.is_file() {
        return None;
    }
    let mut raw = Vec::new();
    f.take(MAX_BYTES + 1).read_to_end(&mut raw).ok()?;
    if raw.len() as u64 > MAX_BYTES {
        return None;
    }
    let forecast: Outlook = serde_json::from_slice(&raw).ok()?;
    forecast.valid(now).then_some(forecast)
}
pub(crate) fn next_check(now: i64, outlook: Option<&Outlook>) -> i64 {
    let boundary = (now.div_euclid(GRID) + 1) * GRID;
    let publication = outlook.map_or(boundary, |o| o.horizon_end) - 105;
    if publication > now {
        if outlook.is_some() {
            publication
        } else {
            publication.min(now + 300)
        }
    } else {
        (now + 30).min(boundary)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, os::unix::fs::symlink};
    #[test]
    fn short_lived_sealed_forecast() {
        let d = tempfile::tempdir().unwrap();
        let db = d.path().join("market.db");
        let p = d.path().join("selloff-outlook.json");
        let body = serde_json::json!({"status":"scored","issued_at":1750,"as_of":1800,"horizon_end":3600,"eligible_items":1,
            "rows":[{"item_id":1,"reference_gp":100,"low_p50_gp":95,"low_p10_gp":90,"drop_probability":0.3,"alert":true}]});
        fs::write(&p, body.to_string()).unwrap();
        let read = read_outlook(&db, 1800).unwrap();
        assert_eq!(next_check(1800, Some(&read)), 3495);
        assert!(read_outlook(&db, 1749).is_none());
        assert!(read_outlook(&db, 3600).is_none());
        let mut bad = body.clone();
        bad["rows"][0]["drop_probability"] = 1.1.into();
        fs::write(&p, bad.to_string()).unwrap();
        assert!(read_outlook(&db, 1800).is_none());
        fs::write(&db, body.to_string()).unwrap();
        fs::remove_file(&p).unwrap();
        symlink(&db, p).unwrap();
        assert!(read_outlook(&db, 1800).is_none());
    }
}
