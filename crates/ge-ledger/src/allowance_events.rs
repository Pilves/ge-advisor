//! Evidence needed to replace conservative snapshot counts with event counts.
use crate::{
    Error, Result, ge_events,
    wire::{Fields, exists, one, setting, store},
};
use rusqlite::Connection;
use serde_json::{Value, json};

pub const CURSOR_KEY: &str = "ge_allowance.cursor";
pub const WITNESS_PREFIX: &str = "ge_allowance.observation.";

pub(crate) fn record_witness(
    conn: &Connection,
    id: i64,
    slot: &Value,
    price: i64,
    after: Option<i64>,
    previous_at: Option<i64>,
    expires_at: i64,
) -> Result<()> {
    store(
        conn,
        &format!("{WITNESS_PREFIX}{id}"),
        &json!({
            "filled":slot["filled"],"spent":slot["spent"],"price":price,
            "qty":slot["qty"],"state":slot["state"],"after":after,
            "previous_at":previous_at,"expires_at":expires_at
        }),
    )
}

pub(crate) fn record_cursor(
    conn: &Connection,
    stored: Option<&(i64, String)>,
    packet: &Value,
    valid: &[&Value],
    dropped: usize,
    now: i64,
) -> Result<()> {
    let prior = setting(conn, CURSOR_KEY)?;
    let read_ms = packet.int("read_at");
    let reset = if let Some((offset, anchor)) = stored {
        let same = packet.int("to") == *offset && packet.text("anchor") == anchor;
        if same
            && packet.int("from") != *offset
            && prior.as_ref().is_some_and(|p| read_ms <= p.int("read_ms"))
        {
            // An acknowledged packet can be replayed after its response was lost.
            return Ok(());
        }
        packet.int("from") != *offset && !same
    } else {
        false
    };
    let clean = packet.yes("eof") && read_ms > 0 && read_ms / 1000 <= now;
    let mut floor = if prior.is_none()
        && stored.is_none()
        && packet.int("from") == 0
        && valid.first().is_some_and(|v| v["type"] == "start")
    {
        Some(valid[0].int("t") / 1000)
    } else {
        prior.and_then(|p| p["floor"].as_i64())
    };
    if reset || packet.int("skipped") != 0 || dropped != 0 {
        floor = None;
    }
    if clean && floor.is_none() {
        floor = Some((read_ms + 999) / 1000);
    }
    store(
        conn,
        CURSOR_KEY,
        &json!({"floor":floor,"read_ms":read_ms,"received":now,"live_eof":clean}),
    )
}

pub(crate) fn expire_witnesses(conn: &Connection, now: i64) -> Result<()> {
    conn.execute(
        "DELETE FROM settings WHERE key GLOB ? AND json_extract(value_json,'$.expires_at')<=?",
        (format!("{WITNESS_PREFIX}*"), now),
    )?;
    Ok(())
}

fn matches_snapshot(conn: &Connection, obs: &Value, witness: &Value) -> Result<bool> {
    let source = obs.int("source_at");
    let at = source.checked_mul(1000).ok_or(Error::Overflow)?;
    let slot = obs.int("slot");
    let Some(row) = one(
        conn,
        "SELECT t_ms,type,body FROM ge_bridge_events WHERE slot=? AND t_ms < ?
         ORDER BY t_ms DESC,event_id DESC LIMIT 1",
        [slot, at.checked_add(1000).ok_or(Error::Overflow)?],
    )?
    else {
        return Ok(false);
    };
    if row.int("t_ms") > at || row["type"] == "cleared" {
        return Ok(false);
    }
    let event: Value = serde_json::from_str(row.text("body"))?;
    if event["side"] != "buy"
        || event["itemId"] != obs["item_id"]
        || event["total"] != witness["qty"]
        || event["done"] != witness["filled"]
        || event["spent"] != witness["spent"]
        || event["state"] != witness["state"]
        || witness["previous_at"]
            .as_i64()
            .is_some_and(|previous| row.int("t_ms") / 1000 < previous)
        || (witness.int("price") != 0 && event["price"] != witness["price"])
    {
        return Ok(false);
    }
    if let Some(after) = witness["after"].as_i64() {
        let Some(opened) = one(
            conn,
            "SELECT offer_id,first_ts FROM event_offers WHERE slot=? AND first_ts<=?
             AND (cleared_ts IS NULL OR cleared_ts>=?)
             ORDER BY first_ts DESC,offer_id DESC LIMIT 1",
            [slot, source, source],
        )?
        else {
            return Ok(false);
        };
        let first = opened.int("first_ts");
        if first < after
            || (first == after
                && exists(
                    conn,
                    "SELECT 1 FROM event_fills WHERE offer_id=? AND ts<=? LIMIT 1",
                    [opened.int("offer_id"), after],
                )?)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Last verified live read for a continuously supported trailing window.
/// Missing or ambiguous evidence means the caller keeps the snapshot counts.
pub fn covered_to(
    conn: &Connection,
    now: i64,
    window: i64,
    max_age: i64,
    observations: &[Value],
    snapshot: Option<&Value>,
) -> Result<Option<i64>> {
    let Some(state) = setting(conn, CURSOR_KEY)? else {
        return Ok(None);
    };
    let at = state.int("read_ms") / 1000;
    let start = now - window;
    if !state.yes("live_eof")
        || state["floor"].as_i64().is_none_or(|f| f > start)
        || !(0..=max_age).contains(&(now - at))
        || !(0..=max_age).contains(&(now - state.int("received")))
        || snapshot.is_some_and(|s| s.int("saved_at") > at)
        || !ge_events::active(conn)?
    {
        return Ok(None);
    }
    let latest: Option<i64> =
        conn.query_row("SELECT max(t_ms) FROM ge_bridge_events", [], |r| r.get(0))?;
    if latest.is_none_or(|t| t > state.int("read_ms")) {
        return Ok(None);
    }
    let start_ms = start.checked_mul(1000).ok_or(Error::Overflow)?;
    let login = one(
        conn,
        "SELECT type,t_ms FROM ge_bridge_events WHERE type IN ('start','login','logout')
         ORDER BY t_ms DESC,event_id DESC LIMIT 1",
        [],
    )?;
    if login.is_none_or(|s| s["type"] != "login" || s.int("t_ms") > start_ms)
        || exists(
            conn,
            "SELECT 1 FROM event_offers WHERE unobserved AND cleared_ts>? LIMIT 1",
            [start],
        )?
        || exists(
            conn,
            "SELECT 1 FROM ge_bridge_events WHERE type='cleared' AND t_ms>?
             AND json_extract(body,'$.unobserved')=1 LIMIT 1",
            [start_ms],
        )?
    {
        return Ok(None);
    }
    for obs in observations {
        let Some(witness) = setting(conn, &format!("{WITNESS_PREFIX}{}", obs.int("id")))? else {
            return Ok(None);
        };
        if !matches_snapshot(conn, obs, &witness)? {
            return Ok(None);
        }
    }
    Ok(Some(at))
}
