use ge_store::{Error, accounts::*, config::Config, db};
use tempfile::{TempDir, tempdir};
fn setup() -> (TempDir, Config, Registry) {
    let dir = tempdir().unwrap();
    let cfg = Config {
        db_path: dir.path().join("live/market.db"),
        min_free_disk_bytes: 0,
        ..Default::default()
    };
    db::initialize_storage(&cfg).unwrap();
    let registry = Registry::for_public(&cfg, 5000).unwrap();
    (dir, cfg, registry)
}
#[test]
fn a_preempted_folder_cannot_escalate_to_the_historical_store() {
    let (_dir, cfg, r) = setup();
    let digest = &"a".repeat(64);
    let known = r.connect(&cfg, digest, "", "", None, 5000).unwrap();
    let device = known.session.unwrap();
    let store = r.device(&device, 5001).unwrap().unwrap();
    let token = r.issue(&device, "collector", 5002).unwrap();
    assert!(visitor(&store));
    assert_ne!(store, "default");
    assert!(r.connect(&cfg, digest, "", "", None, 5002).is_err());
    let invalid = r.owner_claim(5003).unwrap();
    let claim = r.owner_claim(5004).unwrap();
    assert!(r.connect(&cfg, digest, "", &invalid, None, 5005).is_err());
    let owner = r
        .connect(&cfg, digest, "", &claim, None, 5006)
        .unwrap()
        .session
        .unwrap();
    assert_eq!(r.device(&owner, 5007).unwrap().as_deref(), Some("default"));
    assert_eq!(
        r.collector(&token, 5007).unwrap().as_deref(),
        Some(store.as_str())
    );
    assert_eq!(
        r.device(&device, 5007).unwrap().as_deref(),
        Some(store.as_str())
    );
    assert!(!r.matches(&store, digest).unwrap() && r.matches("default", digest).unwrap());
    assert!(r.owner_claim(5007).is_err());
    assert!(
        r.connect(&cfg, digest, &owner, "", None, 5007)
            .unwrap()
            .session
            .is_none()
    );
    assert!(r.delete_visitor(&owner, "default", 5008).is_err());
    let owner_conn = db::account_connection(&cfg).unwrap();
    owner_conn
        .execute("INSERT INTO settings VALUES('k','true')", [])
        .unwrap();
    let visitor_conn = db::account_connection(&account_config(&cfg, &store).unwrap()).unwrap();
    assert_eq!(
        visitor_conn
            .query_row("SELECT count(*) FROM settings", [], |row| row
                .get::<_, i64>(0))
            .unwrap(),
        0
    );
}

#[test]
fn tokens_are_scoped_and_recovery_rotates_every_credential() {
    let (_dir, cfg, r) = setup();
    let cred = r
        .connect(&cfg, &"b".repeat(64), "", "", None, 5000)
        .unwrap();
    let device = cred.session.unwrap();
    let store = r.device(&device, 5000).unwrap();
    let collector = r.issue(&device, "collector", 5000).unwrap();
    assert_eq!(r.collector(&collector, 5000).unwrap(), store);
    assert_eq!(r.device(&collector, 5000).unwrap(), None);
    assert_eq!(r.collector(&device, 5000).unwrap(), None);
    let expired = r.issue(&device, "pair", 5000).unwrap();
    assert!(r.redeem(&expired, "pair", 5300).is_err());
    let first = r.issue(&device, "pair", 5300).unwrap();
    let code = r.issue(&device, "pair", 5300).unwrap();
    assert!(r.redeem(&first, "pair", 5301).is_err());
    let paired = r.redeem(&code.to_ascii_lowercase(), "pair", 5302).unwrap();
    assert_eq!(paired.recovery, None);
    assert!(r.redeem(&code, "pair", 5303).is_err());
    let phone = paired.session.unwrap();
    assert_eq!(r.device(&phone, 5304).unwrap(), store);
    let new = r.issue(&device, "recovery", 5304).unwrap();
    assert!(r.redeem(&cred.recovery.unwrap(), "recovery", 5305).is_err());
    let saved = r.redeem(&new, "recovery", 5306).unwrap();
    assert_ne!(saved.recovery.unwrap(), new);
    assert_eq!(r.device(&device, 5306).unwrap(), None);
    assert_eq!(r.device(&phone, 5306).unwrap(), None);
    assert_eq!(r.collector(&collector, 5306).unwrap(), None);
    let token = saved.session.unwrap();
    assert!(!r.use_device(&token, 5307).unwrap().1);
    let next = 5306 + RENEW_AFTER_SECONDS;
    assert_eq!(r.use_device(&token, next).unwrap(), (store, true));
    assert!(!r.renew(&token, next).unwrap());
    assert_eq!(r.device(&token, next + DEVICE_SECONDS).unwrap(), None);
}

#[test]
fn signup_limit_and_deletion_survive_restart() {
    let (_dir, cfg, r) = setup();
    for i in 0..3 {
        let token = r
            .connect(&cfg, &format!("{i:064x}"), "", "", Some("client"), 5000)
            .unwrap()
            .session
            .unwrap();
        let store = r.device(&token, 5000).unwrap().unwrap();
        r.delete_visitor(&token, &store, 5001).unwrap();
        assert_eq!(r.device(&token, 5002).unwrap(), None);
        assert!(visitors_dir(&cfg).join(&store).is_dir());
    }
    assert!(matches!(
        r.connect(&cfg, &"d".repeat(64), "", "", Some("client"), 5003),
        Err(Error::Access { status: 429, .. })
    ));
    assert_eq!(r.pending_deletions().unwrap().len(), 3);
    let r = Registry::for_public(&cfg, 5010).unwrap();
    assert!(r.pending_deletions().unwrap().is_empty());
    assert_eq!(visitor_bytes(&cfg).unwrap(), 0);
    for i in 10..17 {
        r.connect(&cfg, &format!("{i:064x}"), "", "", None, 5050)
            .unwrap();
    }
    assert!(matches!(
        r.connect(&cfg, &"a".repeat(64), "", "", None, 5051),
        Err(Error::Access { status: 429, .. })
    ));
    r.connect(&cfg, &"a".repeat(64), "", "", None, 8600)
        .unwrap();
    assert!(account_config(&cfg, "../default").is_err());
}

#[test]
fn failed_provision_leaves_digest_available() {
    let (_dir, cfg, r) = setup();
    let digest = &"c".repeat(64);
    let full = Config {
        min_free_disk_bytes: i64::MAX,
        ..cfg.clone()
    };
    assert!(matches!(
        r.connect(&full, digest, "", "", None, 5500),
        Err(Error::Access { status: 507, .. })
    ));
    r.connect(&cfg, digest, "", "", None, 5501).unwrap();
}
