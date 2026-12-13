use ge_core::model::{Gp, Ts};
use ge_store::db;
use ge_store::market::*;
use rusqlite::{Connection, functions::FunctionFlags};

const TS: i64 = 1_790_755_200;

fn market() -> Connection {
    let c = db::connect(":memory:").unwrap();
    c.pragma_update(None, "application_id", db::MARKET_ID)
        .unwrap();
    db::migrate(&c).unwrap();
    c
}

fn row(item_id: i64) -> BucketRow {
    BucketRow {
        item_id,
        avg_high: Some(2_309_908_696.57),
        high_vol: 7,
        avg_low: None,
        low_vol: 0,
    }
}

#[test]
fn mapping_preserves_icons_and_latest_keeps_integer_prices() -> ge_store::Result<()> {
    let c = market();
    let mut item = ItemRow {
        item_id: 2,
        name: "Steel cannonball".into(),
        members: true,
        buy_limit: Some(11000),
        lowalch: Some(2),
        highalch: Some(3),
        value: Some(5),
        icon: Some("Steel cannonball.png".into()),
    };
    assert_eq!(upsert_items(&c, std::slice::from_ref(&item), TS)?, 1);
    item.icon = None;
    item.buy_limit = None;
    assert_eq!(upsert_items(&c, &[item], TS + 1)?, 1);
    let saved: (String, bool, Option<i64>, i64) = c.query_row(
        "SELECT icon, members, buy_limit, updated_at FROM items WHERE item_id=2",
        [],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
    )?;
    assert_eq!(saved, ("Steel cannonball.png".into(), true, None, TS + 1));
    let mut latest = LatestRow {
        item_id: 20014,
        high: Some(Gp::try_from(8_344_785_778).unwrap()),
        high_time: Some(Ts(TS)),
        low: None,
        low_time: None,
    };
    assert_eq!(upsert_latest(&c, &[latest], Ts(TS))?, 1);
    latest.low = Some(Gp::try_from(8_350_000_000).unwrap());
    latest.low_time = Some(Ts(TS + 60));
    assert_eq!(upsert_latest(&c, &[latest], Ts(TS + 60))?, 1);
    let prices: (i64, i64, i64) =
        c.query_row("SELECT high,low,fetched_at FROM latest", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?))
        })?;
    assert_eq!(prices, (8_344_785_778, 8_350_000_000, TS + 60));
    Ok(())
}

#[test]
fn bucket_upserts_count_only_real_changes_and_late_arrivals() -> ge_store::Result<()> {
    let c = market();
    for period in ["5m", "1h"] {
        let save = |rows: &[BucketRow], repoll| {
            upsert_buckets(&c, period, TS, rows, Some(TS + 4000), repoll)
        };
        let mut b = row(1);
        assert_eq!(save(&[b], false)?, (1, 0));
        assert_eq!(save(&[b], true)?, (0, 0));
        b.low_vol = 1;
        b.avg_low = Some(42.25);
        assert_eq!(save(&[b], false)?, (0, 1));
        assert_eq!(save(&[row(1), row(2)], true)?, (1, 2));
        let high: f64 = c.query_row(
            &format!("SELECT avg_high FROM bucket_{period} WHERE item_id=1"),
            [],
            |r| r.get(0),
        )?;
        assert_eq!(high, 2_309_908_696.57);
        let log: (i64, i64) = c.query_row(
            "SELECT n_items,revised FROM fetch_log WHERE endpoint=?",
            [period],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        assert_eq!(log, (2, 3));
    }
    for (period, ts) in [("1d", TS), ("5m", TS + 1), ("1h", TS + 300)] {
        assert!(upsert_buckets(&c, period, ts, &[row(1)], None, false).is_err());
    }
    assert!(record_fetch(&c, "latest", TS, TS, 200, 5, 0).is_err());
    Ok(())
}

#[test]
fn a_reader_sees_prices_and_evidence_in_one_commit() -> ge_store::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("market.db");
    let writer = db::connect(&path)?;
    writer.pragma_update(None, "application_id", db::MARKET_ID)?;
    db::migrate(&writer)?;
    let observe = |reader: &Connection| -> rusqlite::Result<(i64, i64, i64)> {
        reader.query_row(
            "SELECT (SELECT sum(high_vol) FROM bucket_5m), n_items, revised FROM fetch_log",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
    };
    upsert_buckets(&writer, "5m", TS, &[row(1)], Some(TS + 315), false)?;
    let reader = db::connect(&path)?;
    let (sender, receiver) = std::sync::mpsc::channel();
    writer.create_scalar_function("observe", 0, FunctionFlags::SQLITE_UTF8, move |_| {
        sender.send(observe(&reader)?).unwrap();
        Ok(0)
    })?;
    writer.execute_batch(
        "CREATE TRIGGER inspect BEFORE UPDATE ON fetch_log BEGIN SELECT observe(); END;",
    )?;
    let revised = BucketRow {
        high_vol: 9,
        ..row(1)
    };
    upsert_buckets(&writer, "5m", TS, &[revised, row(2)], Some(TS + 4500), true)?;
    assert_eq!(receiver.try_recv().unwrap(), (7, 1, 0));
    assert_eq!(observe(&db::connect(&path)?)?, (16, 2, 2));
    Ok(())
}

#[test]
fn failed_observations_roll_back_both_new_and_revised_prices() -> ge_store::Result<()> {
    let c = market();
    for period in ["5m", "1h"] {
        upsert_buckets(&c, period, TS, &[row(1)], Some(TS + 4000), false)?;
    }
    c.execute_batch(
        "CREATE TRIGGER fail BEFORE UPDATE ON fetch_log
                     BEGIN SELECT RAISE(ABORT, 'injected fetch failure'); END;",
    )?;
    for period in ["5m", "1h"] {
        let rows = [
            BucketRow {
                high_vol: 99,
                ..row(1)
            },
            row(2),
        ];
        assert!(upsert_buckets(&c, period, TS, &rows, Some(TS + 5000), true).is_err());
        assert!(c.is_autocommit());
        let sum: i64 = c.query_row(
            &format!("SELECT sum(high_vol) FROM bucket_{period}"),
            [],
            |r| r.get(0),
        )?;
        assert_eq!(sum, 7);
        let at: i64 = c.query_row(
            "SELECT fetched_at FROM fetch_log WHERE endpoint=?",
            [period],
            |r| r.get(0),
        )?;
        assert_eq!(at, TS + 4000);
    }
    Ok(())
}

#[test]
fn retention_only_removes_older_five_minute_rows_and_their_evidence() -> ge_store::Result<()> {
    let c = market();
    for (p, t) in [("5m", TS), ("5m", TS + 300), ("5m", TS + 600), ("1h", TS)] {
        upsert_buckets(&c, p, t, &[row(1), row(2)], Some(t + 4000), false)?;
    }
    assert_eq!(prune_5m(&c, TS + 600)?, 4);
    assert_eq!(prune_5m(&c, TS + 600)?, 0);
    let counts: (i64, i64, i64) = c.query_row(
        "SELECT (SELECT count(*) FROM bucket_1h), (SELECT min(ts) FROM bucket_5m),
         (SELECT count(*) FROM fetch_log)",
        [],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )?;
    assert_eq!(counts, (2, TS + 600, 2));
    Ok(())
}

#[test]
fn poll_state_tracks_error_and_success_independently() -> ge_store::Result<()> {
    let c = market();
    let state = || get_poll_state(&c, "mapping").unwrap().unwrap();
    assert!(get_poll_state(&c, "mapping")?.is_none());
    set_poll_state(&c, "mapping", Some(TS), None, Some("v1"))?;
    set_poll_state(&c, "mapping", None, Some("HTTP 503"), None)?;
    assert_eq!(state().last_ok_at, Some(TS));
    assert_eq!(state().etag.as_deref(), Some("v1"));
    set_poll_state(&c, "mapping", None, None, Some("v2"))?;
    assert_eq!(state().last_error.as_deref(), Some("HTTP 503"));
    set_poll_state(&c, "mapping", Some(TS + 60), None, None)?;
    assert!(state().last_error.is_none());
    assert_eq!(state().etag.as_deref(), Some("v2"));
    set_poll_state(&c, "mapping", Some(TS + 120), Some("partial"), None)?;
    assert_eq!(state().last_error.as_deref(), Some("partial"));
    assert!(get_poll_state(&c, "latest")?.is_none());
    Ok(())
}
