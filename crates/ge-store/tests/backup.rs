use ge_store::{
    accounts::{self, Registry},
    config::Config,
    db,
    storage_backup::*,
};
use std::fs;
use tempfile::tempdir;
#[test]
fn matched_registry_and_visitor_copies_survive_restore() {
    let dir = tempdir().unwrap();
    let cfg = Config {
        db_path: dir.path().join("live/market.db"),
        min_free_disk_bytes: 0,
        ..Default::default()
    };
    db::initialize_storage(&cfg).unwrap();
    let reg = Registry::for_public(&cfg, 5000).unwrap();
    let device = reg
        .connect(&cfg, &"a".repeat(64), "", "", None, 5000)
        .unwrap()
        .session
        .unwrap();
    let store = reg.device(&device, 5001).unwrap().unwrap();
    let collector = reg.issue(&device, "collector", 5002).unwrap();
    let guest = accounts::account_config(&cfg, &store).unwrap();
    let child = db::account_connection(&guest).unwrap();
    child
        .execute_batch("INSERT INTO settings VALUES ('marker','before')")
        .unwrap();
    let backup_dir = dir.path().join("backup");
    backup(&cfg, &backup_dir).unwrap();
    child
        .execute_batch("UPDATE settings SET value_json='after'")
        .unwrap();
    reg.revoke_collector(&device, 5003).unwrap();
    let restored = Config {
        db_path: dir.path().join("restored/db"),
        ..cfg
    };
    restore(&restored, &backup_dir).unwrap();
    assert!(restore(&restored, &backup_dir).is_err());
    db::initialize_storage(&restored).unwrap();
    let original = Registry::for_public(&restored, 5004).unwrap();
    assert_eq!(
        original.collector(&collector, 5005).unwrap(),
        Some(store.clone())
    );
    assert_eq!(reg.collector(&collector, 5005).unwrap(), None);
    let restored_guest =
        db::account_connection(&accounts::account_config(&restored, &store).unwrap()).unwrap();
    assert_eq!(
        restored_guest
            .query_row("SELECT value_json FROM settings", [], |r| r
                .get::<_, String>(0))
            .unwrap(),
        "before"
    );
    assert_eq!(
        db::account_connection(&restored)
            .unwrap()
            .query_row("SELECT count(*) FROM settings", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        0
    );
    fs::remove_file(
        backup_dir
            .join("accounts/visitors")
            .join(store)
            .join("default.db"),
    )
    .unwrap();
    assert!(verify(&backup_dir).is_err());
}
#[test]
fn checksum_protects_a_private_only_backup() {
    let dir = tempdir().unwrap();
    let cfg = Config {
        db_path: dir.path().join("live/market.db"),
        ..Default::default()
    };
    db::initialize_storage(&cfg).unwrap();
    let folder = dir.path().join("set");
    backup(&cfg, &folder).unwrap();
    assert!(backup(&cfg, &folder).is_err());
    verify(&folder).unwrap();
    fs::write(folder.join("accounts/default.db"), "damaged").unwrap();
    assert!(verify(&folder).is_err());
}
