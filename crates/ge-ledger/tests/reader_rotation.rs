//! Deterministic interleavings of the timer and a browser reading GE Bridge logs.
use ge_ledger::{Result, ge_events};
use ge_store::db;
use rusqlite::Connection;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const NOW: i64 = 1_794_906_600;
const START: i64 = NOW - 600;

fn account() -> Result<Connection> {
    let c = db::connect(":memory:")?;
    db::migrate(&c)?;
    Ok(c)
}

// A file of complete JSONL lines. Even a one-line file has a real byte offset
// and digest. A reader resuming within a file sends just the unread suffix.
fn batch(base: &Value, seconds: &[i64], skip: usize, eof: bool) -> Value {
    let mut bytes = Vec::new();
    let mut events = Vec::new();
    let mut from = 0;
    for (i, second) in seconds.iter().enumerate() {
        let event = json!({"t":(START + second) * 1000,"type":"login"});
        serde_json::to_writer(&mut bytes, &event).unwrap();
        bytes.push(b'\n');
        if i < skip {
            from = bytes.len();
        } else {
            events.push(event);
        }
    }
    let anchor = Sha256::digest(&bytes[bytes.len().saturating_sub(256)..]);
    json!({"base":base,"from":from,"to":bytes.len(),"anchor":format!("{anchor:x}"),
           "eof":eof,"read_at":NOW*1000,"skipped":0,"events":events})
}

#[test]
fn a_stalled_tab_cannot_skip_the_tail_of_an_equal_length_archive() -> Result<()> {
    let c = account()?;
    let tab = "a".repeat(32);
    let initial = ge_events::cursor(&c, None)?;
    ge_events::save(&c, &batch(&initial, &[1, 2], 0, false), NOW, None)?;

    // A new tab inherits the timer's position in A. It reads a different
    // file C from zero while the timer advances to the same offset in B.
    let a = ge_events::cursor(&c, Some(&tab))?;
    let delayed = batch(&a, &[6, 7], 0, true);
    let first = batch(&a, &[3, 4], 0, false);
    ge_events::save(&c, &first, NOW, None)?;
    let b = ge_events::cursor(&c, None)?;
    assert_eq!(a["offset"], b["offset"]);
    assert_ne!(a["anchor"], b["anchor"]);

    // Stale data is still valuable, but the live EOF cannot certify B.
    let ack = ge_events::save(&c, &delayed, NOW, Some(&tab))?;
    assert_eq!(ack["inserted"], 2);
    assert_eq!(ack["offset"], b["offset"]);
    assert_eq!(ack["anchor"], b["anchor"]);
    assert_eq!(ge_events::cursor(&c, Some(&tab))?, b);
    let covered = || {
        c.query_row("SELECT covered_to FROM ge_bridge_event_cursor", [], |row| {
            row.get::<_, i64>(0)
        })
    };
    assert_eq!(covered()?, START + 4);

    // The timer can still drain B. Retrying C from the winning position
    // updates the tab alone and certifies live EOF without replaying rows.
    let tail = batch(&b, &[3, 4, 5], 2, false);
    assert_eq!(tail["from"], b["offset"]);
    assert_eq!(ge_events::save(&c, &tail, NOW, None)?["inserted"], 1);
    let end = ge_events::cursor(&c, None)?;
    assert_eq!(ge_events::cursor(&c, Some(&tab))?, end);
    let retry = ge_events::save(&c, &batch(&end, &[6, 7], 0, true), NOW, Some(&tab))?;
    assert_eq!(retry["inserted"], 0);
    let committed = json!({"offset":delayed["to"],"anchor":delayed["anchor"]});
    assert_eq!(retry["anchor"], committed["anchor"]);
    assert_eq!(ge_events::cursor(&c, Some(&tab))?, committed);
    assert_eq!(ge_events::cursor(&c, None)?, end);
    assert_eq!(covered()?, NOW);
    assert!(ge_events::active(&c)?);
    let stored = c
        .prepare("SELECT t_ms FROM ge_bridge_events ORDER BY t_ms")?
        .query_map([], |row| row.get::<_, i64>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    assert_eq!(
        stored,
        (1..=7).map(|s| (START + s) * 1000).collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn tied_reader_timestamps_preserve_the_most_recently_moved_positions() -> Result<()> {
    let c = account()?;
    let initial = ge_events::cursor(&c, None)?;
    let names = (0..=ge_events::MAX_READERS)
        .map(|n| format!("{n:032x}"))
        .collect::<Vec<_>>();
    let (newcomer, readers) = names.split_last().unwrap();
    let mut latest = initial.clone();
    for (i, reader) in readers.iter().enumerate() {
        assert_eq!(ge_events::cursor(&c, Some(reader))?, latest);
        let upload = batch(&latest, &[i as i64], 0, true);
        ge_events::save(&c, &upload, NOW, Some(reader))?;
        latest = json!({"offset":upload["to"],"anchor":upload["anchor"]});
    }
    let oldest = ge_events::cursor(&c, Some(&readers[0]))?;
    let second = ge_events::cursor(&c, Some(&readers[1]))?;
    let rotated = batch(&oldest, &[100], 0, true);
    ge_events::save(&c, &rotated, NOW, Some(&readers[0]))?;
    let moved = ge_events::cursor(&c, Some(newcomer))?;
    assert_eq!(moved["anchor"], rotated["anchor"]);
    let fresh = batch(&moved, &[101], 0, true);
    ge_events::save(&c, &fresh, NOW, Some(newcomer))?;

    // All updates tied on NOW. The promoted reader stays, the next oldest
    // falls back to the newcomer, and the unnamed timer is independent.
    let winner = json!({"offset":fresh["to"],"anchor":fresh["anchor"]});
    assert_eq!(ge_events::cursor(&c, Some(&readers[0]))?, moved);
    assert_eq!(ge_events::cursor(&c, Some(&readers[1]))?, winner);
    assert_eq!(
        ge_events::cursor(&c, Some(readers.last().unwrap()))?,
        latest
    );
    assert_eq!(ge_events::cursor(&c, None)?, initial);
    let stale = batch(&second, &[102], 0, true);
    let ack = ge_events::save(&c, &stale, NOW, Some(&readers[1]))?;
    assert_eq!(ack["inserted"], 1);
    assert_eq!(ack["anchor"], winner["anchor"]);
    let raw: String = c.query_row(
        "SELECT value_json FROM settings WHERE key=?",
        [ge_events::READERS_KEY],
        |row| row.get(0),
    )?;
    let positions: Value = serde_json::from_str(&raw)?;
    // JSON key order breaks the tie when the next new browser requests a cursor.
    let retained = positions.as_object().unwrap().keys().collect::<Vec<_>>();
    let expected = [newcomer, &readers[0]]
        .into_iter()
        .chain(readers[2..].iter().rev())
        .collect::<Vec<_>>();
    assert_eq!(retained, expected);
    Ok(())
}
