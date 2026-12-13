use ge_screen::{Result, ml_live};
use ge_store::{config::Config, db};
use serde_json::{Value, json};
use std::fs;
use std::sync::Arc;

#[test]
fn the_published_files_can_arrive_in_either_order() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let cfg = Config {
        ml_live_dir: Some(dir.path().into()),
        ..Default::default()
    };
    assert!(ml_live::current(&Config::default()).is_none());
    assert!(ml_live::current(&cfg).is_none());
    let pointer = dir.path().join(ml_live::POINTER);
    let weights = dir.path().join("weights.json");
    let original = include_bytes!("../../../tests/fixtures/ml_slot/current.json");
    let sealed = include_bytes!("../../../tests/fixtures/ml_slot/weights.json");
    fs::write(&pointer, original)?;
    fs::write(&weights, b"{}")?;
    assert!(ml_live::current(&cfg).is_none());
    fs::write(&weights, sealed)?;
    let first = ml_live::current(&cfg).unwrap();
    assert_eq!(first.model_id, "warm-20261120-6b4032099fb7");
    assert!(Arc::ptr_eq(&first, &ml_live::current(&cfg).unwrap()));
    let mut doc: Value = serde_json::from_slice(original)?;
    doc["model_id"] = "  newer ".into();
    fs::write(&pointer, serde_json::to_vec(&doc)?)?;
    assert_eq!(ml_live::current(&cfg).unwrap().model_id, "newer");
    for name in ["../weights.json", "/file", ".private", "current.json", ""] {
        doc["file"] = name.into();
        fs::write(&pointer, serde_json::to_vec(&doc)?)?;
        assert!(ml_live::current(&cfg).is_none());
    }
    fs::write(&pointer, original)?;
    assert!(ml_live::current(&cfg).is_some());
    fs::remove_file(weights)?;
    assert!(ml_live::current(&cfg).is_none());
    Ok(())
}

#[test]
fn history_apportions_shared_sells_and_stops_before_all_slots_started() -> Result<()> {
    let conn = db::connect(":memory:")?;
    conn.pragma_update(None, "application_id", db::ACCOUNT_ID)?;
    db::migrate(&conn)?;
    assert!(ml_live::record(&conn, 500)?.is_none());
    conn.execute(
        "INSERT INTO settings (key,value_json) VALUES (?,?)",
        (ml_live::STARTED_KEY, "100"),
    )?;
    conn.execute_batch(
        "INSERT INTO ge_bridge_events (event_id,t_ms,type,slot,body,received_at) VALUES
         (1,100000,'placed',0,'{}',100),(2,200000,'placed',1,'{ }',200),
         (3,300000,'fill',2,'{  }',300);
         INSERT INTO event_offers VALUES
         (1,0,'buy',20,100,2,100,100,2,200,0,0,'completed',110,115,0,0),
         (2,1,'buy',20,110,1,200,200,1,110,0,0,'completed',205,210,0,0),
         (3,2,'sell',20,150,3,280,280,3,450,0,0,'completed',300,302,0,0);
         INSERT INTO event_offer_links (offer_id,status,rec_id,mode,linked_at,ml_model) VALUES
         (1,'app',10,'flip_now',100,'test-model'),(2,'app',20,'flip_now',200,NULL);
         INSERT INTO event_fills VALUES (1,3,3,'sell',20,300,NULL,3,450,1,'exact');
         INSERT INTO event_trips VALUES
         (1,0,20,2,NULL,1,3,200,300,6,94,110,100,300),
         (1,1,20,1,NULL,2,3,110,150,3,37,205,200,300);",
    )?;
    let report = ml_live::record(&conn, 500)?.unwrap();
    assert_eq!(
        report["models"],
        json!([{"model_id":"test-model","offers":1,"completed":1,
        "profit_gp":94,"slot_s":29,"held":0,"gp_per_slot_hour":11669}])
    );
    assert_eq!(report["engine"]["slot_s"], 17);
    ml_live::mark_all_started(&conn, 200)?;
    ml_live::mark_all_started(&conn, 300)?;
    let ended = ml_live::record(&conn, 500)?.unwrap();
    assert_eq!(ended["until"], 200);
    assert_eq!(ended["models"], report["models"]);
    assert_eq!(ended["engine"]["offers"], 0);
    assert_eq!(ended["engine"]["gp_per_slot_hour"], Value::Null);
    Ok(())
}
