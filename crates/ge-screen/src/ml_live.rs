//! A published ranker is optional. Verify both the pointer and the signed-off
//! weight digest on load. A damaged or incomplete publication falls back to
//! ordinary engine picks and is checked again on the next request.

use crate::{Error, Result};
use ge_core::ml_slot::{self, Ranker};
use ge_ledger::{ge_events, profit};
use ge_store::config::Config;
use indexmap::IndexMap;
use rusqlite::{Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

pub const POINTER: &str = "current.json";
pub const STARTED_KEY: &str = "ml_slot.started";
pub const ALL_KEY: &str = "ml_all.started";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Model {
    pub model_id: String,
    pub ranker: Ranker,
}

type Stamp = (SystemTime, u64);

fn stamp(path: &Path) -> std::io::Result<Stamp> {
    let meta = path.metadata()?;
    Ok((meta.modified()?, meta.len()))
}

struct Published {
    folder: PathBuf,
    pointer: Stamp,
    name: String,
    weights: Stamp,
    model: Arc<Model>,
}

impl Published {
    fn unchanged(&self, folder: &Path, pointer: Stamp) -> bool {
        self.folder == folder
            && self.pointer == pointer
            && stamp(&folder.join(&self.name)).ok() == Some(self.weights)
    }

    fn read(folder: &Path, pointer: Stamp) -> Result<Self> {
        let doc: Value = serde_json::from_slice(&fs::read(folder.join(POINTER))?)?;
        if !doc.is_object() {
            return Err(Error::Invalid(format!("{POINTER} is not an object")));
        }
        if doc["schema"] != ml_slot::SCHEMA {
            return Err(Error::Invalid(format!("unknown schema {}", doc["schema"])));
        }
        let model_id = doc["model_id"]
            .as_str()
            .filter(|id| !id.trim().is_empty() && id.chars().count() <= 80)
            .ok_or(Error::Corrupt("model_id missing"))?;
        let name = doc["file"]
            .as_str()
            .filter(|&s| {
                s != POINTER
                    && s.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
                    && s.bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            })
            .ok_or(Error::Corrupt(
                "weights file name missing or not a plain file name",
            ))?;
        let digest = doc["sha256"]
            .as_str()
            .filter(|s| {
                s.len() == 64
                    && s.bytes()
                        .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
            })
            .ok_or(Error::Corrupt("sha256 missing"))?;
        let path = folder.join(name);
        let weights = stamp(&path)?;
        let bytes = fs::read(&path)?;
        if format!("{:x}", Sha256::digest(&bytes)) != digest {
            return Err(Error::Invalid(format!("{name} does not match its sha256")));
        }
        let ranker = ml_slot::ranker(&serde_json::from_slice(&bytes)?)
            .ok_or_else(|| Error::Invalid(format!("{name} is not a {} ranker", ml_slot::SCHEMA)))?;
        Ok(Self {
            folder: folder.into(),
            pointer,
            name: name.into(),
            weights,
            model: Arc::new(Model {
                model_id: model_id.trim().into(),
                ranker,
            }),
        })
    }
}

struct State {
    published: Option<Published>,
    reported: Option<String>,
}

impl State {
    fn report(&mut self, message: String, ok: bool) {
        if self.reported.as_ref() != Some(&message) {
            if ok {
                tracing::info!("{message}");
            } else {
                tracing::warn!("{message}");
            }
            self.reported = Some(message);
        }
    }
}

static CACHE: Mutex<State> = Mutex::new(State {
    published: None,
    reported: None,
});

pub fn current(cfg: &Config) -> Option<Arc<Model>> {
    let folder = cfg.ml_live_dir.as_ref()?;
    let mut state = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let path = folder.join(POINTER);
    let stamp = match stamp(&path) {
        Ok(stamp) => stamp,
        Err(e) => {
            state.published = None;
            state.report(
                format!("ML slot off: {} unreadable ({e})", path.display()),
                false,
            );
            return None;
        }
    };
    if let Some(hit) = &state.published
        && hit.unchanged(folder, stamp)
    {
        return Some(Arc::clone(&hit.model));
    }
    match Published::read(folder, stamp) {
        Ok(entry) => {
            let model = Arc::clone(&entry.model);
            state.published = Some(entry);
            state.report(format!("ML slot model {}", model.model_id), true);
            Some(model)
        }
        Err(e) => {
            state.published = None;
            state.report(format!("ML slot off: {e}"), false);
            None
        }
    }
}

fn setting(conn: &Connection, key: &str) -> Result<Option<i64>> {
    let raw: Option<String> = conn
        .query_row("SELECT value_json FROM settings WHERE key=?", [key], |r| {
            r.get(0)
        })
        .optional()?;
    Ok(raw
        .map(|s| serde_json::from_str::<Option<i64>>(&s))
        .transpose()?
        .flatten())
}

pub fn started(conn: &Connection) -> Result<Option<i64>> {
    setting(conn, STARTED_KEY)
}

/// End the historical single-slot comparison once, when an all-ML pick is
/// first recorded. Later offers carry no individual model stamp.
pub fn mark_all_started(conn: &Connection, now: i64) -> Result<()> {
    conn.execute(
        "INSERT OR IGNORE INTO settings (key,value_json) VALUES (?,?)",
        (ALL_KEY, now.to_string()),
    )?;
    Ok(())
}

#[derive(Default)]
struct BuyTotals {
    sold: i64,
    gain: i64,
    sell_s: i64,
    held: i64,
}

#[derive(Default, Serialize)]
struct Record {
    model_id: Option<String>,
    offers: i64,
    completed: i64,
    profit_gp: i64,
    slot_s: i64,
    held: i64,
    gp_per_slot_hour: Option<i64>,
}

struct Buy {
    id: i64,
    done: i64,
    cleared: bool,
    model: Option<String>,
    slot_s: i64,
}

fn add(total: &mut i64, value: i64) -> Result<()> {
    *total = total.checked_add(value).ok_or(Error::Overflow)?;
    Ok(())
}

/// Group the former single model slot and engine buys by model. A sell
/// offer's time is shared by all units it sold, including trips outside
/// the selected cohort. Round down separately per buy/sell pairing.
pub fn record(conn: &Connection, now: i64) -> Result<Option<Value>> {
    let Some(start) = started(conn)? else {
        return Ok(None);
    };
    let until = setting(conn, ALL_KEY)?;
    let end = until.map_or(now, |t| now.min(t.saturating_sub(1)));
    let buys = conn
        .prepare_cached(
            "SELECT o.offer_id,o.done,o.cleared_ts,l.ml_model,coalesce(o.cleared_ts,?)-o.placed_ts
         FROM event_offers o JOIN event_offer_links l USING(offer_id)
         WHERE o.side='buy' AND l.status='app' AND l.mode='flip_now'
         AND o.placed_ts>=? AND o.placed_ts<=? ORDER BY o.placed_ts,o.offer_id",
        )?
        .query_map((now, start, end), |row| {
            Ok(Buy {
                id: row.get(0)?,
                done: row.get(1)?,
                cleared: row.get::<_, Option<i64>>(2)?.is_some(),
                model: row.get(3)?,
                slot_s: row.get(4)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let ids: Vec<_> = buys.iter().map(|b| b.id).collect();
    let trips: Vec<(i64, i64, i64, i64)> = conn
        .prepare_cached(
            "SELECT buy_offer_id,sell_offer_id,sum(qty),coalesce(sum(profit_gp),0)
         FROM event_trips WHERE buy_offer_id IN (SELECT value FROM json_each(?))
         GROUP BY buy_offer_id,sell_offer_id",
        )?
        .query_map([serde_json::to_string(&ids)?], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
        })?
        .collect::<rusqlite::Result<_>>()?;
    let sell_ids: BTreeSet<_> = trips.iter().map(|t| t.1).collect();
    let sells: BTreeMap<i64, (i64, i64)> = conn
        .prepare_cached(
            "SELECT o.offer_id,coalesce(o.cleared_ts,?)-coalesce(o.placed_ts,o.first_ts),
         (SELECT sum(t.qty) FROM event_trips t WHERE t.sell_offer_id=o.offer_id)
         FROM event_offers o WHERE o.offer_id IN (SELECT value FROM json_each(?))",
        )?
        .query_map((now, serde_json::to_string(&sell_ids)?), |row| {
            Ok((row.get(0)?, (row.get(1)?, row.get(2)?)))
        })?
        .collect::<rusqlite::Result<_>>()?;
    let mut totals = BTreeMap::<i64, BuyTotals>::new();
    for lot in ge_events::held_lots(conn)?.into_iter().flatten() {
        if let Some(id) = lot["buy_offer_id"].as_i64() {
            let qty = lot["qty"]
                .as_i64()
                .ok_or(Error::Corrupt("missing held quantity"))?;
            add(&mut totals.entry(id).or_default().held, qty)?;
        }
    }
    for (buy, sell, qty, gp) in trips {
        let t = totals.entry(buy).or_default();
        add(&mut t.sold, qty)?;
        add(&mut t.gain, gp)?;
        if let Some(&(slot_s, total)) = sells.get(&sell)
            && total > 0
        {
            let seconds =
                (i128::from(slot_s.max(0)) * i128::from(qty)).div_euclid(i128::from(total));
            add(
                &mut t.sell_s,
                i64::try_from(seconds).map_err(|_| Error::Overflow)?,
            )?;
        }
    }
    let mut rows = IndexMap::<Option<String>, Record>::new();
    for buy in buys {
        let row = rows.entry(buy.model.clone()).or_insert_with(|| Record {
            model_id: buy.model,
            ..Default::default()
        });
        let t = totals.remove(&buy.id).unwrap_or_default();
        row.offers += 1;
        row.completed += i64::from(buy.cleared && buy.done > 0 && t.sold > 0 && t.held == 0);
        add(&mut row.profit_gp, t.gain)?;
        add(&mut row.slot_s, buy.slot_s.max(0))?;
        add(&mut row.slot_s, t.sell_s)?;
        add(&mut row.held, t.held)?;
    }
    for row in rows.values_mut() {
        row.gp_per_slot_hour = profit::per_hour(row.profit_gp, row.slot_s);
    }
    let engine = rows.shift_remove(&None).unwrap_or_default();
    Ok(Some(
        json!({"started":start,"until":until,"models":rows.into_values().collect::<Vec<_>>(),"engine":engine}),
    ))
}
