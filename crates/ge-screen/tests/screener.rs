//! Exercise the real split layout. Both account schemas and the market
//! schema use the shipped migrations and the production readers.
use ge_core::features::HOUR;
use ge_core::model::{Context, Params};
use ge_ledger::ge_bridge;
use ge_screen::{Result, screener::*};
use ge_store::{
    config::Config,
    db,
    market::{self, BucketRow, ItemRow},
    storage_split,
};
use rusqlite::Connection;
use serde_json::{Value, json};
use std::collections::BTreeSet;

const T0: i64 = 1_795_000_000 / HOUR * HOUR;
const NOW: i64 = T0 + 20;
const GROUP: [i64; 4] = [139, 141, 143, 2434];

fn setup() -> Result<(tempfile::TempDir, Config, Connection, Connection)> {
    let dir = tempfile::tempdir()?;
    let cfg = Config {
        db_path: dir.path().join("market.db"),
        ..Default::default()
    };
    storage_split::initialize(&cfg)?;
    let writer = db::market_connection(&cfg, false)?;
    let items: Vec<_> = GROUP
        .iter()
        .map(|&id| ItemRow {
            item_id: id,
            name: format!("Variant {id}"),
            members: true,
            buy_limit: Some(100),
            lowalch: None,
            highalch: None,
            value: None,
            icon: None,
        })
        .collect();
    market::upsert_items(&writer, &items, T0)?;
    let reader = db::account_connection(&cfg)?;
    Ok((dir, cfg, writer, reader))
}

fn quote(id: i64) -> BucketRow {
    BucketRow {
        item_id: id,
        avg_high: Some(1040.),
        avg_low: Some(1000.),
        high_vol: 5000,
        low_vol: 5000,
    }
}

#[test]
fn a_shared_allowance_uses_one_count_and_the_first_effective_release() -> Result<()> {
    let (_dir, _cfg, writer, conn) = setup()?;
    conn.execute(
        "INSERT INTO ge_bridge_buy_observations
         (slot,episode,item_id,qty,source_at,detected_at,expires_at,basis) VALUES
         (0,1,139,70,?1-30,?1-20,?1+5,'fill_increase'),
         (1,1,2434,80,?1-20,?1-10,?1+50,'uncertain_baseline')",
        [NOW],
    )?;
    let tx = conn.unchecked_transaction()?;
    let rows = buy_limit_report(&tx, NOW, &[2434, 99999])?;
    assert_eq!(rows.len(), 2);
    let g = &rows[0];
    assert_eq!(g.item_ids, GROUP);
    assert_eq!((g.observed_qty, g.used, g.remaining), (150, 150, Some(0)));
    assert_eq!(
        (g.next_release_at, g.next_release_qty),
        (Some(NOW + 5), Some(20))
    );
    assert_eq!(g.observed_clear_by, Some(NOW + 50));
    assert!(g.overlap_possible);
    assert_eq!(rows[1].name, "Item 99999");
    assert_eq!(rows[1].limit, None);
    assert!(!conn.is_autocommit());
    tx.commit()?;
    assert_eq!(
        load_limit_used(&conn, NOW + 5)?
            .into_values()
            .collect::<Vec<_>>(),
        [80; 4]
    );
    writer.execute("UPDATE items SET buy_limit=90 WHERE item_id=141", [])?;
    let mismatch = buy_limit_report(&conn, NOW, &[])?.remove(0);
    assert_eq!(mismatch.limit, None);
    assert_eq!(mismatch.observed_clear_by, None);
    assert_eq!(load_limit_used(&conn, NOW + 50)?.len(), 0);
    Ok(())
}

#[test]
fn a_stale_board_blocks_sibling_exposure_but_no_longer_reserves_a_whole_limit() -> Result<()> {
    let (_dir, cfg, _writer, conn) = setup()?;
    let mut slots: Vec<_> = (0..8)
        .map(|i| {
            json!({"slot":i,"seen":true,"state":"EMPTY",
        "item_id":0,"price":0,"qty":0,"filled":0,"spent":0})
        })
        .collect();
    slots[0] = json!({"slot":0,"seen":true,"state":"BUYING","item_id":141,
        "price":1000,"qty":90,"filled":5,"spent":5000});
    slots[3] = json!({"slot":3,"seen":true,"state":"SELLING","item_id":2434,
        "price":1100,"qty":10,"filled":0,"spent":0});
    let board = json!({"saved_at":NOW,"logged_in":true,"bank_seen":0,"bank_loaded":false,
        "inventory_loaded":false,"ge_loaded":true,"bank_cash":0,"inventory_cash":0,"slots":slots});
    ge_bridge::save(&conn, &board, NOW, Some(&cfg))?;
    assert_eq!(load_limit_used(&conn, NOW)?[&139], 100);
    let stale = NOW + ge_bridge::MAX_AGE + 1;
    assert_eq!(load_limit_used(&conn, stale)?[&139], 5);
    for now in [NOW, stale] {
        assert_eq!(active_buy_items(&conn, now)?, BTreeSet::from(GROUP));
        assert_eq!(held_item_ids(&conn, now, 0.0)?, BTreeSet::from(GROUP));
        assert_eq!(free_slots(&conn, &Params::default(), Some(now))?, 6);
        let free = Params {
            members: false,
            ..Default::default()
        };
        assert_eq!(free_slots(&conn, &free, Some(now))?, 2);
    }
    Ok(())
}

#[test]
fn stale_and_ignored_rows_do_not_enter_the_plan_and_same_second_revisions_invalidate() -> Result<()>
{
    let (_dir, cfg, writer, conn) = setup()?;
    let p = Params::session();
    let ctx = Context {
        now: NOW,
        bankroll: 100_000_000,
        liquid: 100_000_000,
        slots: Some(3),
        ..Default::default()
    };
    let run =
        |now, ignored: &BTreeSet<i64>| run_screen(&conn, now, &cfg, &p, &ctx, "session", ignored);
    let none = BTreeSet::new();
    conn.pragma_update(None, "query_only", "ON")?;
    let (empty, stale) = run(NOW, &none)?;
    assert!(empty.is_empty());
    assert_eq!(stale["stale"], true);
    for k in 0..=12 {
        let ts = T0 - k * 300;
        market::upsert_buckets(
            &writer,
            "5m",
            ts,
            &[quote(139), quote(2434)],
            Some(NOW),
            false,
        )?;
    }
    let (rows, meta) = run(NOW, &none)?;
    assert_eq!(rows.len(), 2);
    assert_eq!(meta["newest_ts"], T0 - 300);
    assert_eq!(meta["free_slots"], 3);
    assert_eq!(meta["cached"], false);
    assert_eq!(
        rows[0].numbers["shared_group"],
        "Prayer potions (1–4 doses)"
    );
    assert_eq!(rows[0].numbers["buy_limit"], 100);
    let (cached, hit) = run(NOW, &none)?;
    assert_eq!(cached, rows);
    assert_eq!(hit["cached"], true);
    let revised = BucketRow {
        avg_low: Some(1003.),
        ..quote(139)
    };
    market::upsert_buckets(
        &writer,
        "5m",
        T0 - 300,
        &[revised, quote(2434)],
        Some(NOW + 1),
        true,
    )?;
    let changed = run(NOW, &none)?;
    assert_eq!(changed.1["cached"], false);
    assert_ne!(changed.0, rows);
    let (one, meta) = run(NOW, &BTreeSet::from([139]))?;
    assert_eq!(one[0].item_id, 2434);
    assert_eq!(meta["considered"], 1);
    assert_eq!(run(NOW + 1, &BTreeSet::from([139]))?.1["cached"], false);
    assert_eq!(
        run(NOW + 2000, &none)?.1.get("stale"),
        Some(&Value::Bool(true))
    );
    Ok(())
}

#[test]
fn closed_hour_revisions_and_the_whole_dip_record_are_observed() -> Result<()> {
    let (_dir, cfg, writer, conn) = setup()?;
    for k in 0..=15 * 24 {
        let ts = T0 - k * HOUR;
        let mut b = quote(139);
        if k == 1 {
            b.avg_low = Some(960.);
        }
        if [73, 145, 217].contains(&k) {
            b.avg_low = Some(950.);
        }
        if k == 0 {
            b.avg_low = Some(1.);
        }
        market::upsert_buckets(&writer, "1h", ts, &[b], Some(NOW), false)?;
    }
    let p = Params::overnight();
    let ids = BTreeSet::from([139]);
    let first = hour_baselines(&conn, &ids, NOW, &cfg, &p)?;
    assert_eq!(first[&139].last().unwrap().ts, T0 - HOUR);
    let dips = hour_dips(&conn, NOW, &cfg)?;
    assert_eq!(dips[&139].0.bid, 960);
    let rows = dip_rows(&conn, NOW, &cfg, &p, 10_000_000, false)?;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].buy_limit_group, Some(139));
    assert_eq!(hour_dip_bids(&conn, NOW, &cfg, 10_000_000)?[&139], 960);
    market::upsert_buckets(&writer, "1h", T0 - HOUR, &[quote(139)], Some(NOW + 1), true)?;
    let revised = hour_baselines(&conn, &ids, NOW, &cfg, &p)?;
    assert_eq!(first[&139].last().unwrap().avg_low, Some(960.));
    assert_eq!(revised[&139].last().unwrap().avg_low, Some(1000.));
    assert!(hour_dips(&conn, NOW, &cfg)?.is_empty());
    Ok(())
}
