//! A backfill can change suspect classification without changing any price
//! or coverage in the requested interval. Exercise separate WAL readers.
use ge_core::{
    features::{BUCKET_5M, HOUR},
    indicators,
    model::{Context, Params},
    overnight_rule,
};
use ge_screen::{Result, conversion_alerts, screener};
use ge_store::{
    config::Config,
    db,
    market::{self, BucketRow},
};
use rusqlite::Connection;
use std::collections::BTreeSet;

const T: i64 = 1_795_000_000 / HOUR * HOUR;

fn setup() -> Result<(tempfile::TempDir, Config, Connection, Connection)> {
    let dir = tempfile::tempdir()?;
    let cfg = Config {
        db_path: dir.path().join("market.db"),
        ..Default::default()
    };
    db::initialize_storage(&cfg)?;
    let writer = db::market_connection(&cfg, false)?;
    let reader = db::account_connection(&cfg)?;
    Ok((dir, cfg, writer, reader))
}

fn quote(item_id: i64) -> BucketRow {
    BucketRow {
        item_id,
        avg_high: Some(1100.0),
        avg_low: Some(1000.0),
        high_vol: 500,
        low_vol: 500,
    }
}

fn warmup(conn: &Connection, period: &str, step: i64, since: i64) -> Result<()> {
    for offset in [24, 23, 22] {
        market::record_fetch(conn, period, since - offset * step, T, 200, 5, 0)?;
    }
    Ok(())
}

fn hour_scan(hours: i64, visible: impl Fn(&Connection, &Config) -> Result<bool>) -> Result<()> {
    let (_dir, cfg, writer, reader) = setup()?;
    for ts in [T - 2 * HOUR, T - HOUR] {
        market::upsert_buckets(
            &writer,
            "1h",
            ts,
            &[quote(139), quote(2434)],
            Some(T),
            false,
        )?;
    }
    assert!(visible(&reader, &cfg)?);
    warmup(&writer, "1h", HOUR, T - hours * HOUR)?;
    // Three prior counts of five make both two-item hours suspect.
    assert!(!visible(&reader, &cfg)?);
    Ok(())
}

#[test]
fn overnight_universe_rechecks_suspects() -> Result<()> {
    hour_scan(overnight_rule::TRAIL_DAYS * 24, |conn, cfg| {
        Ok(screener::overnight_universe(conn, T, cfg, 10_000_000)?.contains(&139))
    })
}

#[test]
fn relative_value_rechecks_suspects() -> Result<()> {
    hour_scan(indicators::WINDOW_H + indicators::FFILL_H, |conn, cfg| {
        Ok(screener::relative_value(conn, T, cfg)?
            .mids
            .contains_key(&139))
    })
}

#[test]
fn conversion_scan_rechecks_suspects() -> Result<()> {
    hour_scan(conversion_alerts::SPAN_H, |conn, cfg| {
        Ok(conversion_alerts::hour_scan(conn, T, cfg)?.newest.is_some())
    })
}

#[test]
fn dip_record_rechecks_suspects() -> Result<()> {
    let (_dir, cfg, writer, reader) = setup()?;
    for k in 1..=15 * 24 {
        let mut row = quote(139);
        if matches!(k, 1 | 73 | 145 | 217) {
            row.avg_low = Some(950.);
        }
        market::upsert_buckets(&writer, "1h", T - k * HOUR, &[row], Some(T), false)?;
    }
    assert!(screener::hour_dips(&reader, T, &cfg)?.contains_key(&139));
    warmup(&writer, "1h", HOUR, T - screener::DIP_HISTORY_S)?;
    assert!(screener::hour_dips(&reader, T, &cfg)?.is_empty());
    Ok(())
}

#[test]
fn same_second_screen_rechecks_the_warmup_of_each_nested_scan() -> Result<()> {
    let (_dir, cfg, writer, reader) = setup()?;
    let partial = T - 2 * BUCKET_5M;
    let recent = T - BUCKET_5M;
    market::upsert_buckets(&writer, "5m", partial, &[quote(139)], Some(T), false)?;
    market::upsert_buckets(
        &writer,
        "5m",
        recent,
        &[139, 141, 143, 2434, 2].map(quote),
        Some(T),
        false,
    )?;
    let ctx = Context {
        now: T,
        bankroll: 10_000_000,
        liquid: 10_000_000,
        ..Default::default()
    };
    let run = || {
        screener::run_screen(
            &reader,
            T,
            &cfg,
            &Params::session(),
            &ctx,
            "session",
            &BTreeSet::new(),
        )
    };
    assert_eq!(run()?.1["recent_ts"], serde_json::json!([partial, recent]));
    assert_eq!(run()?.1["cached"], true);
    warmup(&writer, "5m", BUCKET_5M, T - screener::LOOKBACK_5M_S)?;
    let (_, meta) = run()?;
    assert_eq!(meta["cached"], false);
    assert_eq!(meta["recent_ts"], serde_json::json!([recent]));
    assert_eq!(meta["suspect_excluded"], serde_json::json!([partial]));

    let ctx = Context { now: T + 13, ..ctx };
    let short = Params {
        baseline_days: 1.,
        ..Params::session()
    };
    for (mode, params, hours) in [
        ("overnight", Params::overnight(), 15 * 24),
        ("session", short, indicators::WINDOW_H + indicators::FFILL_H),
    ] {
        let cached = || -> Result<bool> {
            let (_, meta) = screener::run_screen(
                &reader,
                ctx.now,
                &cfg,
                &params,
                &ctx,
                mode,
                &BTreeSet::new(),
            )?;
            Ok(meta["cached"] == true)
        };
        assert!(!cached()?);
        let oldest = T - (hours + 24) * HOUR;
        market::record_fetch(&writer, "1h", oldest - HOUR, T, 200, 5, 0)?;
        assert!(cached()?);
        market::record_fetch(&writer, "1h", oldest, T, 200, 5, 0)?;
        assert!(!cached()?);
    }
    Ok(())
}
