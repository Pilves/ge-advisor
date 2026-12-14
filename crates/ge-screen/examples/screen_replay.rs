//! Offline reader for scripts/rust_screen_parity.py (archive/python-app
//! tag). Each line is a
//! recorded UTC clock and budget. Keep the process alive to exercise cache
//! invalidation while the Python driver walks its private snapshot backward.
use ge_core::model::Context;
use ge_screen::screener::{Screen, run_screen};
use ge_store::{config::Config, db, settings};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::io::{self, BufRead, Write};
use std::time::Instant;

#[derive(Deserialize)]
struct Request {
    now: i64,
    bankroll: i64,
    slots: i64,
    mode: String,
}

#[derive(Serialize)]
struct Reply {
    screen: Screen,
    elapsed_ns: u128,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = Config {
        db_path: std::env::args_os()
            .nth(1)
            .ok_or("missing private market copy")?
            .into(),
        ..Config::default()
    };
    let conn = db::account_connection(&cfg)?;
    conn.pragma_update(None, "query_only", "ON")?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let Request {
            now,
            bankroll,
            slots,
            mode,
        } = serde_json::from_str(&line?)?;
        let params = settings::load_params(&mode);
        let ctx = Context {
            now,
            bankroll,
            liquid: bankroll,
            slots: Some(slots),
            ..Context::default()
        };
        let start = Instant::now();
        let screen = run_screen(&conn, now, &cfg, &params, &ctx, &mode, &BTreeSet::new())?;
        let reply = Reply {
            screen,
            elapsed_ns: start.elapsed().as_nanos(),
        };
        serde_json::to_writer(&mut out, &reply)?;
        writeln!(out)?;
        out.flush()?;
    }
    Ok(())
}
