use ge_store::{
    Result,
    config::Config,
    ignore_list as ignore,
    prices::{Search, browse},
};
use rusqlite::Connection;
use std::collections::BTreeSet;

#[test]
fn watched_and_ignored_are_independent() -> Result<()> {
    let c = Connection::open_in_memory()?;
    c.execute_batch("CREATE TABLE items(item_id INTEGER PRIMARY KEY,name TEXT,members INTEGER,buy_limit INTEGER);
        CREATE TABLE latest(item_id INTEGER PRIMARY KEY, high INTEGER,low INTEGER,high_time INTEGER,low_time INTEGER,fetched_at INTEGER);
        CREATE TABLE settings(key TEXT PRIMARY KEY,value_json TEXT);
        CREATE TABLE watchlist(item_id INTEGER PRIMARY KEY,target_margin INTEGER);
        CREATE TABLE event_offers(item_id,side,placed_ts,first_ts,done,unobserved,opening);
        INSERT INTO items VALUES(1,'100% coin',0,1),(2,'Stale',1,20),(3,'Missing',0,10);
        INSERT INTO latest VALUES(1,100,50,1000,1000,1000),(2,9999,1,1,1,1000);
        INSERT INTO watchlist VALUES(1,48),(2,10);
        INSERT INTO event_offers VALUES(1,'buy',901,900,0,0,0),(1,'buy',902,902,0,0,0),(1,'buy',903,903,0,0,0);")?;
    let exempt = BTreeSet::new();
    let search = |s| browse(&c, 1000, &Config::default(), &exempt, s);
    let r = search(Search {
        sort: "margin",
        page: 90,
        ..Search::default()
    })?;
    assert_eq!(r["rows"][0]["margin"], 48);
    assert_eq!(r["rows"][1]["fresh"], false);
    assert_eq!(r["target_hits"], 1);
    assert_eq!(r["page"], 1);
    assert_eq!(
        search(Search {
            query: "%",
            ..Search::default()
        })?["total"],
        1
    );
    assert_eq!(
        search(Search {
            watched: true,
            ..Search::default()
        })?["total"],
        2
    );
    assert_eq!(ignore::view(&c, 1000)?["never_filled"][0]["item_id"], 1);
    assert!(ignore::add(&c, 1, 1000)?);
    assert!(!ignore::add(&c, 1, 1020)?);
    assert_eq!(ignore::view(&c, 1100)?["rows"][0]["since"], 1000);
    assert_eq!(
        ignore::view(&c, 1100)?["never_filled"],
        serde_json::json!([])
    );
    assert_eq!(search(Search::default())?["total"], 3);
    assert!(ignore::remove(&c, 1)?);
    c.execute(
        "UPDATE event_offers SET unobserved=1 WHERE placed_ts=902",
        [],
    )?;
    assert!(ignore::never_filled(&c, 1200, &exempt)?.is_empty());
    Ok(())
}
