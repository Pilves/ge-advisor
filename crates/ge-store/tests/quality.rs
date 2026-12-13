use ge_core::model::{Gp, Ts};
use std::collections::BTreeSet;

use ge_store::config::Config;
use ge_store::db;
use ge_store::market::{LatestRow, Period, record_fetch, set_poll_state, upsert_latest};
use ge_store::quality::*;
use rusqlite::Connection;
use serde_json::json;

const H: i64 = 1_794_906_000;

fn market() -> Connection {
    let c = db::connect(":memory:").unwrap();
    c.pragma_update(None, "application_id", db::MARKET_ID)
        .unwrap();
    db::migrate(&c).unwrap();
    c
}

#[test]
fn trailing_median_ignores_outages_empty_buckets_and_old_values() {
    let counts = [1502, 0, 1536, 1495, 1409, 426, 63, 76, 1450];
    let at = |i: i64| H + i * 300;
    let flagged = flag_suspects(
        counts
            .into_iter()
            .enumerate()
            .map(|(i, n)| (at(i as i64), n)),
        0.5,
    );
    assert_eq!(
        flagged,
        [(at(5), 1498.5), (at(6), 1498.5), (at(7), 1498.5)].into()
    );
    assert!(flag_suspects([(1, 1500), (2, 1490), (3, 100)], 0.5).is_empty());
    let counts = [(1, 1500), (2, 1500), (3, 1500), (4, 1000)];
    assert!(flag_suspects(counts, 0.5).is_empty());
    assert_eq!(flag_suspects(counts, 0.7), [(4, 1500.0)].into());
    let rows = (0..24)
        .map(|i| (i, if i < 12 { 100 } else { 200 }))
        .chain([(24, 90)]);
    assert_eq!(flag_suspects(rows, 0.5), [(24, 200.0)].into());
}

#[test]
fn suspect_warmup_and_health_ignore_open_empty_and_out_of_window_buckets() -> ge_store::Result<()> {
    for period in [Period::FiveMin, Period::OneHour] {
        let c = market();
        let p = period.seconds();
        let cfg = Config::default();
        let now = H + 10 * p;
        for i in 0..12 {
            let count = match i {
                8 => 0,
                9 => 10,
                _ => 1500,
            };
            record_fetch(&c, period.as_str(), H + i * p, now, 200, count, 0)?;
        }
        let name = period.as_str();
        assert_eq!(
            suspect_buckets(&c, name, now - p, now, 0.5)?,
            BTreeSet::from([now - p])
        );
        assert!(suspect_buckets(&c, name, H, now - p, 0.5)?.is_empty());
        assert_eq!(
            newest_usable_bucket(&c, name, now as f64, &cfg)?,
            Some(H + 7 * p)
        );
        assert_eq!(
            newest_usable_bucket(&c, name, (now + 172800) as f64, &cfg)?,
            None
        );
        assert_eq!(
            expected_buckets(period, (H + p + 1800) as f64, &cfg).last(),
            Some(H)
        );
        assert_eq!(
            expected_buckets(period, (H + p + 1799) as f64, &cfg).last(),
            Some(H - p)
        );
    }
    Ok(())
}

#[test]
fn report_matches_the_python_quality_fixture_byte_for_byte() -> ge_store::Result<()> {
    let c = market();
    let cfg = Config {
        backfill_1h_start: Some(H),
        ..Config::default()
    };
    let now = H + 11 * 3600 + 1800;
    for (i, n, revised) in [
        (0, 3000, 0),
        (1, 3100, 0),
        (2, 2900, 0),
        (4, 3050, 5),
        (5, 100, 0),
        (6, 0, 0),
        (7, 3000, 40),
        (10, 2950, 0),
        (11, 3000, 99),
    ] {
        record_fetch(&c, "1h", H + i * 3600, now, 200, n, revised)?;
    }
    let items = [
        (1, Some(now - 10), None),
        (2, None, Some(now - 90_000)),
        (3, None, None),
        (4, Some(now - 90_000), Some(now - 5)),
    ]
    .map(|(item_id, high_time, low_time)| LatestRow {
        item_id,
        high: high_time.map(|_| Gp::try_from(100).unwrap()),
        high_time: high_time.map(Ts),
        low: low_time.map(|_| Gp::try_from(90).unwrap()),
        low_time: low_time.map(Ts),
    });
    upsert_latest(&c, &items, Ts(now - 30))?;
    set_poll_state(&c, "latest", Some(now - 30), None, None)?;
    let report = quality_report(&c, now as f64, &cfg)?;
    assert_eq!(
        report["endpoints"][0]["suspect"],
        json!([{"ts": H+5*3600, "n_items": 100,"median":3025.0}])
    );
    assert_eq!(report["latest"]["stale_share"], 0.5);
    assert_eq!(render_text(&report,"UTC")?,
"Data quality at 2026-11-17 20:30 UTC

/1h  2026-11-17 09:00 UTC .. 2026-11-17 19:00 UTC
  expected 11, fetched 8, missing 3
  missing: 2026-11-17 12:00 UTC, 2026-11-17 17:00 UTC .. 2026-11-17 18:00 UTC (2)
  settled empty: 2026-11-17 15:00 UTC
  suspect (< 50% of trailing median items): 2026-11-17 14:00 UTC (100 vs 3025)
  revisions: 45 rows; worst: 2026-11-17 16:00 UTC (40 of 3000), 2026-11-17 13:00 UTC (5 of 3050)

/5m  2026-11-10 20:30 UTC .. 2026-11-17 19:55 UTC
  expected 2010, fetched 0, missing 2010
  missing: 2026-11-10 20:30 UTC .. 2026-11-17 19:55 UTC (2010)
  settled empty: none
  suspect (< 50% of trailing median items): none
  revisions: 0 rows

/latest  last success 30 s ago; 4 items, 2 (50.0%) with the newest print older than 24 h

Duplicates can't happen: buckets are keyed (ts, item_id) and fetch_log (endpoint, ts), so a re-fetch updates in place. Revisions (rows changed or added after a bucket first had data) are the meaningful equivalent.");
    Ok(())
}

#[test]
fn empty_database_timestamps_and_age_boundaries() -> ge_store::Result<()> {
    let cfg = Config::default();
    let report = quality_report(&market(), cfg.model_epoch as f64, &cfg)?;
    let text = render_text(&report, "Europe/Tallinn")?;
    assert!(text.contains("/1h  none yet"));
    assert!(text.contains("last success never; 0 items, 0 (-)"));
    assert_eq!(
        fmt_ts(Some(H as f64), "Europe/Tallinn")?,
        "2026-11-17 11:00 EET"
    );
    assert_eq!(
        fmt_ts(Some(1784172600.0), "Europe/Tallinn")?,
        "2026-07-16 06:30 EEST"
    );
    assert_eq!(fmt_ts(None, "UTC")?, "-");
    assert!(fmt_ts(Some(0.0), "bad/zone").is_err());
    assert_eq!(fmt_age(None), "never");
    for (s, text) in [
        (2.5, "2 s"),
        (120.0, "2 min"),
        (150.0, "2 min"),
        (7200.0, "2.0 h"),
        (172800.0, "2.0 d"),
    ] {
        assert_eq!(fmt_age(Some(s)), text);
    }
    Ok(())
}
