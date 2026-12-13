use std::collections::BTreeSet;
use std::time::Duration;

use ge_store::pulse::{CollectorReport, Pulse, WINDOW_S};

const NOW: f64 = 1_795_000_000.0;

#[test]
fn history_retains_an_hour_and_heartbeats_do_not_update_change_times() {
    let pulse = Pulse::default();
    pulse.record("latest", NOW - WINDOW_S - 1.0, true);
    pulse.record("latest", NOW - WINDOW_S, true);
    pulse.record("snapshot", NOW, false);
    pulse.record("latest", NOW, true);
    assert_eq!(
        pulse.arrivals("latest", 0.0),
        [(NOW - WINDOW_S, true), (NOW, true)]
    );
    assert_eq!(pulse.arrivals("snapshot", NOW), [(NOW, false)]);
    assert_eq!(pulse.changed_at("prices"), Some(NOW));
    assert_eq!(pulse.changed_at("bridge"), None);
    assert!(pulse.arrivals("events", 0.0).is_empty());
}

#[test]
fn links_keep_the_last_read_error_and_slack_across_recovery() {
    let pulse = Pulse::default();
    let up = CollectorReport {
        ok: true,
        every: 15,
        read: true,
        since: Some(NOW as i64 - 600),
        error: None,
    };
    assert!(!pulse.link_up("stream", NOW));
    pulse.report("stream", NOW - 120.0, up.clone());
    pulse.report(
        "stream",
        NOW - 60.0,
        CollectorReport {
            ok: false,
            read: false,
            error: Some("unreachable".into()),
            ..up.clone()
        },
    );
    assert_eq!(pulse.link("stream").unwrap().since, None);
    assert!(!pulse.link_up("stream", NOW - 60.0));
    pulse.report("stream", NOW, CollectorReport { read: false, ..up });
    assert!(pulse.link_up("stream", NOW + 35.0));
    assert!(!pulse.link_up("stream", NOW + 36.0));
    let link = pulse.link("stream").unwrap();
    assert_eq!(link.read_at, Some(NOW - 120.0));
    assert_eq!(link.error.as_deref(), Some("unreachable"));
    assert_eq!(link.error_at, Some(NOW - 60.0));
    assert_eq!(
        pulse.last_error("stream"),
        Some((NOW - 60.0, "unreachable".into()))
    );
}

#[tokio::test]
async fn bursts_coalesce_for_each_subscriber_across_threads_and_timeouts() {
    let pulse = Pulse::default();
    pulse.record("latest", NOW - 1.0, true);
    let mut a = pulse.subscribe();
    let mut b = pulse.subscribe();
    assert!(
        tokio::time::timeout(Duration::from_millis(5), a.wake())
            .await
            .is_err()
    );
    let writer = pulse.clone();
    std::thread::spawn(move || {
        writer.record("events", NOW, true);
        writer.record("snapshot", NOW, true);
        writer.record("timer", NOW, false);
    })
    .join()
    .unwrap();
    for sub in [&mut a, &mut b] {
        tokio::time::timeout(Duration::from_secs(1), sub.wake())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(pulse.take(sub), BTreeSet::from(["bridge", "link"]));
        assert!(pulse.take(sub).is_empty());
    }
    pulse.ignored_items_changed();
    pulse.holding_preference_changed();
    assert_eq!(pulse.take(&mut a), BTreeSet::from(["bridge", "ignored"]));
    pulse.record("1h", NOW + 60.0, true);
    assert_eq!(pulse.take(&mut a), BTreeSet::from(["prices"]));
    assert_eq!(
        pulse.take(&mut b),
        BTreeSet::from(["bridge", "ignored", "prices"])
    );
    assert_eq!(pulse.changed_at("bridge"), Some(NOW));
    drop(pulse);
    assert!(a.wake().await.is_err());
}
