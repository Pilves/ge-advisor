//! Run the real reviewed Avantoe recipe against the price and volume
//! schedule from test_web_conversions.py at the archive/python-app tag. The
//! regular reader uses a split DB.
use ge_core::conversions::HOUR;
use ge_screen::{Result, conversion_alerts as alerts};
use ge_store::{
    config::Config,
    db,
    market::{self, BucketRow, ItemRow},
    settings, storage_split,
};
use std::collections::BTreeSet;
use std::sync::Arc;

const T0: i64 = 1_795_000_000 / HOUR * HOUR;
const NOW: i64 = T0 + 600;
const KEY: &str = "wiki:Avantoe potion (unf):227+261->103";

fn quotes(k: i64) -> [BucketRow; 3] {
    let high = if k <= 2 {
        1900.0
    } else {
        1500.0 + 2.0 * (k % 7) as f64
    };
    [
        BucketRow {
            item_id: 261,
            avg_high: Some(1000. + (k % 5) as f64),
            high_vol: 10000,
            avg_low: Some(990.),
            low_vol: 10000,
        },
        BucketRow {
            item_id: 103,
            avg_high: Some(high),
            high_vol: 10000,
            avg_low: Some(1480.),
            low_vol: 10000,
        },
        BucketRow {
            item_id: 227,
            avg_high: Some(50.),
            high_vol: 100000,
            avg_low: Some(49.),
            low_vol: 100000,
        },
    ]
}

#[test]
fn shared_scan_private_limits_visibility_and_expiry() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cfg = Config {
        db_path: dir.path().join("market.db"),
        ..Default::default()
    };
    storage_split::initialize(&cfg)?;
    let writer = db::market_connection(&cfg, false)?;
    let items = [
        (261, "Avantoe"),
        (103, "Avantoe potion (unf)"),
        (227, "Vial of water"),
    ]
    .map(|(item_id, name)| ItemRow {
        item_id,
        name: name.into(),
        members: true,
        buy_limit: Some(20000),
        lowalch: None,
        highalch: None,
        value: None,
        icon: None,
    });
    market::upsert_items(&writer, &items, T0)?;
    for k in 1..=362 {
        let ts = T0 - k * HOUR;
        market::upsert_buckets(&writer, "1h", ts, &quotes(k), Some(ts + HOUR + 60), false)?;
    }
    let second = Config {
        accounts_dir: Some(dir.path().join("other")),
        ..cfg.clone()
    };
    std::fs::create_dir_all(second.accounts_dir.as_ref().unwrap())?;
    db::initialize_account(&db::account_path(&second), true)?;
    let conn = db::account_connection(&cfg)?;
    let independent = db::account_connection(&second)?;
    alerts::warm(&cfg, NOW)?;
    let first = alerts::hour_scan(&conn, NOW, &cfg)?;
    let second_scan = alerts::hour_scan(&independent, NOW + HOUR, &second)?;
    assert!(Arc::ptr_eq(&first, &second_scan));
    assert_eq!(first.newest, Some(T0 - HOUR));
    assert!(first.readings.contains_key(KEY));
    conn.execute(
        "INSERT INTO ge_bridge_buy_observations
         (slot,episode,item_id,qty,source_at,detected_at,expires_at,basis) VALUES
         (0,1,261,19000,?1-30,?1-20,?1+100,'fill_increase')",
        [NOW],
    )?;
    let hidden = BTreeSet::new();
    let rows = alerts::rows(&conn, NOW, &cfg, 40_000_000, 5_000_000, &hidden)?;
    assert_eq!(rows.len(), 1);
    let r = &rows[0];
    assert_eq!(r["key"], KEY);
    assert_eq!(r["buys"][0][1], 1001);
    assert_eq!(r["sells"][0][1], 1899);
    assert_eq!(r["per_action"], 811);
    assert_eq!(r["per_hour"], 811 * 2800);
    assert_eq!(r["actions"], 1000);
    assert_eq!(r["profit"], 811000);
    assert_eq!(r["bound"], "buy limit");
    assert!(alerts::rows(&conn, NOW, &cfg, 40_000_000, 0, &hidden)?.is_empty());
    assert!(alerts::rows(&conn, NOW + 3 * HOUR, &cfg, 40_000_000, 5_000_000, &hidden)?.is_empty());
    settings::set_conversion_hidden(&conn, KEY, true)?;
    assert!(
        alerts::rows(
            &conn,
            NOW,
            &cfg,
            40_000_000,
            5_000_000,
            &settings::hidden_conversions(&conn)?
        )?
        .is_empty()
    );
    let other = alerts::rows(
        &independent,
        NOW,
        &second,
        40_000_000,
        5_000_000,
        &settings::hidden_conversions(&independent)?,
    )?;
    assert_eq!(other[0]["actions"], 5_000_000 / 1051);
    assert_eq!(other[0]["bound"], "coins");
    writer.execute(
        "UPDATE items SET buy_limit=NULL,updated_at=? WHERE item_id=227",
        [NOW + 1],
    )?;
    assert!(alerts::rows(&conn, NOW, &cfg, 40_000_000, 5_000_000, &hidden)?.is_empty());
    market::upsert_items(&writer, &items, NOW + 2)?;
    let mut normal = quotes(2);
    normal[1].avg_high = Some(1504.);
    market::upsert_buckets(&writer, "1h", T0 - 2 * HOUR, &normal, Some(NOW + 2), true)?;
    assert!(alerts::rows(&conn, NOW, &cfg, 40_000_000, 5_000_000, &hidden)?.is_empty());
    Ok(())
}
