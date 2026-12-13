//! Public streams share one market but must observe only their own
//! account. Drive the SQLite watcher directly to avoid polling races.
use super::*;
use serde_json::json;

const NOW: i64 = 1_794_916_813;

#[test]
fn separate_collectors_and_shared_market_wake_only_affected_accounts() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let owner = Config {
        db_path: dir.path().join("market.db"),
        ..Config::default()
    };
    db::initialize_storage(&owner)?;
    let guest = Config {
        accounts_dir: Some(dir.path().join("guest")),
        ..owner.clone()
    };
    let path = db::account_path(&guest);
    std::fs::create_dir_all(path.parent().unwrap())?;
    db::initialize_account(&path, true)?;
    let mut first = Watcher::new(&owner)?;
    let mut second = Watcher::new(&guest)?;
    let conn = db::account_connection(&owner)?;
    conn.execute(
        "INSERT INTO ge_bridge_event_cursor VALUES(1,4,'abc',NULL,0,10)",
        [],
    )?;
    assert_eq!(first.update(NOW)?, BTreeSet::from(["bridge"]));
    assert!(second.update(NOW)?.is_empty());
    holding_watch::save(&conn, 566, NOW, &owner)?;
    assert_eq!(first.update(NOW)?, BTreeSet::from(["bridge"]));
    assert!(second.update(NOW)?.is_empty());
    conn.execute("INSERT INTO settings VALUES('unrelated','{}')", [])?;
    assert!(first.update(NOW)?.is_empty());
    assert!(second.update(NOW)?.is_empty());
    ge_store::ignore_list::add(&conn, 4151, NOW)?;
    assert_eq!(first.update(NOW)?, BTreeSet::from(["ignored"]));
    assert!(second.update(NOW)?.is_empty());
    assert!(first.update(NOW)?.is_empty());
    ge_store::ignore_list::remove(&conn, 4151)?;
    holding_watch::save(&conn, 995, NOW, &owner)?;
    assert_eq!(first.update(NOW)?, BTreeSet::from(["ignored", "bridge"]));
    assert!(second.update(NOW)?.is_empty());
    holding_watch::save(&db::account_connection(&guest)?, 4151, NOW, &guest)?;
    db::market_connection(&owner, false)?.execute(
        "INSERT INTO items(item_id,name,members,buy_limit,updated_at) VALUES(1,'Synthetic',0,1,?)",
        [NOW],
    )?;
    assert_eq!(first.update(NOW)?, BTreeSet::from(["prices"]));
    assert_eq!(second.update(NOW)?, BTreeSet::from(["prices", "bridge"]));
    assert!(first.update(NOW)?.is_empty());
    assert!(second.update(NOW)?.is_empty());
    Ok(())
}

#[test]
fn a_new_snapshot_after_an_outage_refreshes_positions_even_if_unchanged() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cfg = Config {
        db_path: dir.path().join("market.db"),
        ..Config::default()
    };
    db::initialize_storage(&cfg)?;
    let conn = db::account_connection(&cfg)?;
    let mut watcher = Watcher::new(&cfg)?;
    let mut now = NOW;
    let slots=(0..8).map(|i|json!({"state":"EMPTY","slot":i,"price":0,"qty":0,"filled":0,"spent":0,"item_id":0,"seen":true})).collect::<Vec<_>>();
    for (delta, qty, topic) in [
        (0, 50, "bridge"),
        (10, 50, "link"),
        (10, 20, "bridge"),
        (ge_bridge::MAX_AGE + 1, 20, "bridge"),
        (10, 0, "bridge"),
    ] {
        now += delta;
        let items = if qty == 0 {
            json!([])
        } else {
            json!([{"item_id":561,"qty":qty}])
        };
        let board = json!({"saved_at":now,"logged_in":true,"ge_loaded":true,"inventory_loaded":true,
            "inventory_cash":50000,"inventory":items,"bank_seen":NOW,"bank_loaded":true,
            "bank_cash":0,"slots":slots});
        ge_bridge::save(&conn, &board, now, Some(&cfg))?;
        assert_eq!(
            watcher.update(now)?,
            BTreeSet::from([topic]),
            "after {delta}s, {qty} units"
        );
    }
    Ok(())
}
