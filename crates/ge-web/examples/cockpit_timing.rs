//! One new process per sample. See scripts/rust_cockpit_bench.py at the
//! archive/python-app tag.
use ge_store::config::Config;
use ge_web::benchmark::cockpit_timing;
use serde::Deserialize;
use std::{io, path::PathBuf};

#[derive(Deserialize)]
struct Request {
    market: PathBuf,
    now: i64,
    budget: i64,
    slots: i64,
    warm: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let req: Request = serde_json::from_reader(io::stdin().lock())?;
    let cfg = Config {
        db_path: req.market,
        ..Default::default()
    };
    let sample = cockpit_timing(&cfg, req.now, req.budget, req.slots, req.warm)?;
    serde_json::to_writer(io::stdout().lock(), &sample)?;
    Ok(())
}
