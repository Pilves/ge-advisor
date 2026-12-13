//! Offline timing of the dashboard's production computation before rendering.
//! This feature is absent from both service binaries by default.
use crate::{Error, Result, cockpit, render_cache::Event};
use ge_store::{config::Config, pulse::Pulse};
use serde::Serialize;
use serde_json::Value;
use std::time::Instant;

#[derive(Serialize)]
pub struct Sample {
    pub parts: Vec<&'static str>,
    pub elapsed_ns: u128,
    pub expires: i64,
    pub considered: i64,
    pub passed: i64,
    pub quotes: Vec<[i64; 4]>,
}

pub fn cockpit_timing(
    cfg: &Config,
    now: i64,
    budget: i64,
    slots: i64,
    warm: bool,
) -> Result<Sample> {
    let query = cockpit::PlanQuery {
        budget: Some(budget.to_string()),
        slots: Some(slots.to_string()),
        ..Default::default()
    };
    let pulse = Pulse::default();
    let compute = |at| -> Result<_> {
        let start = Instant::now();
        let mut events = Vec::with_capacity(cockpit::DEFAULT_PAGE.len() + 1);
        cockpit::compute(
            cfg,
            &pulse,
            &query,
            &cockpit::DEFAULT_PAGE,
            at,
            &mut |event| events.push(event),
        )?;
        Ok((events, start.elapsed().as_nanos()))
    };
    if warm {
        compute(now - 60)?;
    }
    let (events, elapsed_ns) = compute(now)?;
    // Verify completeness and bind quotes to the timings, outside the interval.
    let mut parts = Vec::new();
    let mut expires = None;
    let mut buy = None;
    for event in &events {
        match event {
            Event::Expires(ts) => expires = Some(*ts),
            Event::Part(name, part) => {
                parts.push(*name);
                if *name == "buy" {
                    buy = Some(&part.context);
                }
            }
        }
    }
    if parts != cockpit::DEFAULT_PAGE {
        return Err(Error::Invalid("incomplete dashboard".into()));
    }
    let buy = buy.ok_or("missing dashboard buys")?;
    let meta = &buy["meta"];
    if meta["stale"] == true || meta["cached"] == true {
        return Err(Error::Invalid("stale or cached screen in benchmark".into()));
    }
    let rows = buy
        .get("rows")
        .and_then(Value::as_array)
        .ok_or("missing buy rows")?;
    let mut quotes = vec![];
    for row in rows {
        let number = |key: &str| row[key].as_i64().ok_or("missing quote field");
        quotes.push([
            number("item_id")?,
            number("bid")?,
            number("ask")?,
            number("qty")?,
        ]);
    }
    Ok(Sample {
        parts,
        elapsed_ns,
        expires: expires.ok_or("missing expiry")?,
        considered: meta["considered"].as_i64().ok_or("missing screen size")?,
        passed: meta["passed"].as_i64().ok_or("missing pass count")?,
        quotes,
    })
}
