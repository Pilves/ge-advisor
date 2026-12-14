//! Offline equivalent of scripts/rust_baseline.py::_hourly (archive/python-app
//! tag). The driver
//! creates the disposable account and a private copy of the market.
use ge_core::{features::HOUR, model::Bucket};
use ge_screen::screener::{Baselines, load_baseline};
use ge_store::{config::Config, db, quality, settings};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io;
use std::time::Instant;

type Hour = (i64, i64, Option<f64>, i64, Option<f64>, i64);

const QUERY: &str = "SELECT item_id,ts,avg_high,high_vol,avg_low,low_vol
    FROM bucket_1h INDEXED BY bucket_1h_item_ts
    WHERE item_id IN (SELECT value FROM json_each(?)) AND ts>=? AND ts<=?
    ORDER BY item_id,ts";

/// Include empty series, missing sides, item order and the exact binary64
/// representation of the engine inputs. See rust_hourly_bench._digest.
fn digest(buckets: &Baselines) -> String {
    let mut hash = Sha256::new();
    for (&id, points) in buckets {
        hash.update(id.to_be_bytes());
        hash.update((points.len() as u64).to_be_bytes());
        for b in points {
            hash.update(b.ts.to_be_bytes());
            for (price, volume) in [(b.avg_high, b.high_vol), (b.avg_low, b.low_vol)] {
                hash.update([u8::from(price.is_some())]);
                hash.update(price.unwrap_or(0.0).to_be_bytes());
                hash.update(volume.to_be_bytes());
            }
        }
    }
    format!("{:x}", hash.finalize())
}

fn millis(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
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
    let now: i64 = conn.query_row("SELECT max(fetched_at) FROM latest", [], |r| r.get(0))?;
    let p = settings::load_params("session");
    let since = cfg.since((now as f64 - p.baseline_days * 86_400.0) as i64);
    let suspects = quality::suspect_buckets(&conn, "1h", since, now, cfg.suspect_share)?;
    let ids = conn
        .prepare("SELECT item_id FROM latest ORDER BY item_id")?
        .query_map([], |r| r.get::<_, i64>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let encoded = serde_json::to_string(&ids)?;
    let query = (encoded.as_str(), since, now - HOUR);
    // Step all matching rows without fetching individual column values.
    let scan = || -> rusqlite::Result<_> {
        let start = Instant::now();
        let mut statement = conn.prepare(QUERY)?;
        let mut rows = statement.query(query)?;
        let mut count = 0;
        while rows.next()?.is_some() {
            count += 1;
        }
        Ok((count, millis(start)))
    };
    let (first_count, first) = scan()?;
    let (warm_count, warm) = scan()?;
    let start = Instant::now();
    let rows = conn
        .prepare(QUERY)?
        .query_map(query, |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
            ))
        })?
        .collect::<rusqlite::Result<Vec<Hour>>>()?;
    let tuples = millis(start);
    if rows.is_empty() || first_count != rows.len() || warm_count != rows.len() {
        return Err("Missing or inconsistent hourly rows".into());
    }
    let start = Instant::now();
    let mut buckets: Baselines = ids.iter().map(|&id| (id, Vec::new())).collect();
    for &(id, ts, avg_high, high_vol, avg_low, low_vol) in &rows {
        if !suspects.contains(&ts) {
            buckets.entry(id).or_default().push(Bucket {
                ts,
                avg_high,
                high_vol: high_vol as f64,
                avg_low,
                low_vol: low_vol as f64,
            });
        }
    }
    let build = millis(start);
    let count = rows.len();
    drop(rows);

    // The screen reads straight into grouped Buckets. Check that the staged
    // measurements above and the normal loader produce exactly the same data.
    let start = Instant::now();
    let direct = load_baseline(&conn, &ids, now, &cfg, &p)?;
    let direct_ms = millis(start);
    if buckets != direct {
        return Err("Production baseline and tuple conversion disagree".into());
    }
    let sample = json!({
        "decision_at": now,
        "sqlite": rusqlite::version(),
        "latest_items": ids.len(),
        "rows": count,
        "usable_rows": buckets.values().map(Vec::len).sum::<usize>(),
        "buckets_sha256": digest(&buckets),
        "sqlite_first_ms": first,
        "sqlite_warm_ms": warm,
        "sqlite_and_tuples_ms": tuples,
        "additional_buckets_ms": build,
        "direct_ms": direct_ms,
    });
    serde_json::to_writer(io::stdout().lock(), &sample)?;
    Ok(())
}

#[test]
fn fingerprint_matches_the_python_fixture_with_a_missing_side_and_empty_series() {
    // Items 45 and 47 in tests/fixtures/api/{latest,1h}.json.gz.
    let bucket = Bucket {
        ts: 1_794_898_800,
        avg_high: None,
        high_vol: 0.0,
        avg_low: Some(15.0),
        low_vol: 2869.0,
    };
    let series = Baselines::from([(45, vec![bucket]), (47, vec![])]);
    assert_eq!(
        digest(&series),
        "b4a369dfa25b012f68c91e9c62ccbad640447eba07e01feadba4beb525871096"
    );
}
