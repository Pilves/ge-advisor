//! GE Bridge event ingestion and the durable fold. Raw events and cursor
//! commit first. A failed fold leaves them recoverable on the next refresh.
use std::{
    borrow::Borrow,
    collections::{BTreeMap, BTreeSet},
};

pub use crate::links::{link_buys, reconcile_sampled_buys};
use crate::{
    Error, Result, allowance_events,
    event_ledger::{self, Changes, Context, RULES, State, VERSION},
    ge_bridge,
    wire::{
        Fields, between, ensure, exact_keys, exists, immediate, many, one, setting, sorted_compact,
        spaced, store,
    },
};
use ge_store::reference_data;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};

pub const MAX_EVENTS: usize = 10_000;
pub const FOLD_BATCH: usize = 256;
pub const LAG_S: i64 = ge_bridge::MAX_AGE;
pub const READERS_KEY: &str = "ge_bridge.readers";
pub const MAX_READERS: usize = 8;
pub const FORGOTTEN_KEY: &str = "ge_bridge.forgotten";
const INT32: i64 = i32::MAX as i64;
const GP: i64 = 1 << 62;
const FIRST_MS: i64 = 1_500_000_000_000;
const DAY_MS: i64 = 86_400_000;

fn check_items(items: &Value, minimum: usize) -> Result<()> {
    let Some(items) = items
        .as_array()
        .filter(|v| (minimum..=8).contains(&v.len()))
    else {
        return Err(Error::Invalid("invalid GE Bridge item list".into()));
    };
    for item in items {
        ensure(
            exact_keys(item, &["id", "quantity"], &[])
                && between(&item["id"], 1, INT32)
                && between(&item["quantity"], 1, GP),
            "invalid GE Bridge item",
        )?;
    }
    Ok(())
}

pub fn check_event(event: &Value, now_ms: i64) -> Result<()> {
    let kind = event["type"].as_str().unwrap_or("");
    let offer = match kind {
        "start" | "login" | "logout" | "decant" => false,
        "baseline" | "placed" | "cancelled" | "completed" | "cleared" | "fill" | "collected" => {
            true
        }
        _ => return Err(Error::Invalid("unknown GE Bridge event".into())),
    };
    ensure(
        between(&event["t"], FIRST_MS, now_ms.saturating_add(DAY_MS)),
        "invalid GE Bridge event time",
    )?;
    let mut keys = vec!["t", "type"];
    let mut optional = vec![];
    let mut numbers = Vec::new();
    if offer {
        keys.extend(["side", "state"]);
        optional.extend(["since", "offline", "unobserved"]);
        ensure(
            matches!(event["side"].as_str(), Some("buy" | "sell"))
                && event["state"]
                    .as_str()
                    .is_some_and(|s| ge_bridge::STATES.contains(&s)),
            "invalid GE Bridge offer side or state",
        )?;
        if let Some(since) = event.get("since") {
            ensure(
                between(since, FIRST_MS, event.int("t")),
                "invalid GE Bridge offline bound",
            )?;
        }
        for flag in ["offline", "unobserved"] {
            ensure(
                event.get(flag).is_none_or(Value::is_boolean),
                "invalid GE Bridge event flag",
            )?;
        }
        numbers.extend([
            ("slot", 0, 7),
            ("itemId", 1, INT32),
            ("price", 1, INT32),
            ("total", 1, INT32),
            ("done", 0, INT32),
            ("spent", 0, GP),
        ]);
    }
    match kind {
        "decant" => {
            keys.extend(["from", "to"]);
            numbers.push(("doses", 1, GP));
            check_items(&event["from"], 1)?;
            check_items(&event["to"], 1)?;
        }
        "collected" => {
            keys.push("items");
            numbers.extend([
                ("qty", 0, INT32),
                ("coins", 0, GP),
                ("collectedQty", 0, INT32),
                ("collectedCoins", 0, GP),
            ]);
            check_items(&event["items"], 0)?;
        }
        "fill" => numbers.extend([("qty", 1, INT32), ("gp", 0, GP)]),
        _ => {}
    }
    keys.extend(numbers.iter().map(|(name, _, _)| *name));
    if !exact_keys(event, &keys, &optional) {
        return Err(Error::Invalid(format!(
            "unexpected GE Bridge {kind} fields"
        )));
    }
    for (name, low, high) in numbers {
        if !between(&event[name], low, high) {
            return Err(Error::Invalid(format!("invalid GE Bridge {kind} value")));
        }
    }
    ensure(
        !offer || event.int("done") <= event.int("total"),
        "GE Bridge offer filled beyond its quantity",
    )
}

fn lowercase_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|c| c.is_ascii_digit() || matches!(c, b'a'..=b'f'))
}

pub fn check_reader(reader: Option<&str>) -> Result<()> {
    ensure(
        reader.is_none_or(|s| lowercase_hex(s, 32)),
        "invalid GE Bridge reader",
    )
}

fn readers(conn: &Connection) -> Result<Value> {
    Ok(setting(conn, READERS_KEY)?.unwrap_or_else(|| json!({})))
}

fn position(conn: &Connection, reader: Option<&str>) -> Result<Option<(i64, String)>> {
    if let Some(key) = reader {
        let rows = readers(conn)?;
        let entries = rows
            .as_object()
            .ok_or(Error::Corrupt("invalid stored readers"))?;
        // Python's max keeps the first row when timestamps tie. The newest
        // reader was stored first, so min with a reverse key is intentional.
        if let Some(own) = entries.get(key).or_else(|| {
            entries
                .values()
                .min_by_key(|r| std::cmp::Reverse(r.int("at")))
        }) {
            return Ok(Some((own.int("offset"), own.text("anchor").to_owned())));
        }
    }
    Ok(conn
        .query_row(
            "SELECT byte_offset,anchor FROM ge_bridge_event_cursor",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?)
}

pub fn cursor(conn: &Connection, reader: Option<&str>) -> Result<Value> {
    check_reader(reader)?;
    let (offset, anchor) = position(conn, reader)?.unwrap_or_default();
    Ok(json!({"offset":offset,"anchor":anchor}))
}

fn anchor_ok(offset: &Value, anchor: &Value) -> bool {
    if *offset == 0 {
        *anchor == ""
    } else {
        anchor.as_str().is_some_and(|s| lowercase_hex(s, 64))
    }
}

fn check_batch(payload: &Value, now_ms: i64) -> Result<()> {
    let cursor_error = "invalid GE Bridge event cursor";
    ensure(
        exact_keys(
            payload,
            &[
                "from", "to", "anchor", "eof", "read_at", "skipped", "events",
            ],
            &["base"],
        ),
        "invalid GE Bridge event batch",
    )?;
    if let Some(base) = payload.get("base") {
        ensure(
            exact_keys(base, &["offset", "anchor"], &[])
                && between(&base["offset"], 0, GP)
                && anchor_ok(&base["offset"], &base["anchor"])
                && (payload["from"] == 0 || payload["from"] == base["offset"]),
            cursor_error,
        )?;
    }
    ensure(
        between(&payload["from"], 0, GP)
            && between(&payload["to"], 0, GP)
            && between(&payload["skipped"], 0, INT32)
            && between(&payload["read_at"], 0, now_ms.saturating_add(DAY_MS))
            && payload["eof"].is_boolean()
            && anchor_ok(&payload["to"], &payload["anchor"])
            && (payload["to"] == 0 || payload.int("to") >= payload.int("from")),
        cursor_error,
    )?;
    ensure(
        payload["events"]
            .as_array()
            .is_some_and(|v| v.len() <= MAX_EVENTS),
        "invalid GE Bridge event list",
    )
}

pub fn save(conn: &Connection, payload: &Value, now: i64, reader: Option<&str>) -> Result<Value> {
    commit_batch(conn, payload, now, reader)?.finish()
}

/// Durable events and cursor awaiting their derived ledger update. Keeping
/// the same connection binds the fold and cursor response to this account.
#[must_use = "finish the ledger update before acknowledging the upload"]
pub struct CommittedBatch<C> {
    connection: C,
    now: i64,
    reader: Option<String>,
    inserted: usize,
    dropped: usize,
    include_anchor: bool,
}

impl<C: Borrow<Connection>> CommittedBatch<C> {
    pub fn finish(self) -> Result<Value> {
        let conn = self.connection.borrow();
        refresh(conn, Some(self.now))?;
        let pos = cursor(conn, self.reader.as_deref())?;
        let mut result =
            json!({"inserted":self.inserted,"dropped":self.dropped,"offset":pos["offset"]});
        if self.include_anchor {
            result["anchor"] = pos["anchor"].clone();
        }
        Ok(result)
    }
}

/// Public uploads can wait for a worker after this transaction commits.
/// Synchronous callers use save() and borrow their connection throughout.
pub fn commit_batch<C: Borrow<Connection>>(
    connection: C,
    payload: &Value,
    now: i64,
    reader: Option<&str>,
) -> Result<CommittedBatch<C>> {
    let conn = connection.borrow();
    check_reader(reader)?;
    let now_ms = now.checked_mul(1000).ok_or(Error::Overflow)?;
    check_batch(payload, now_ms)?;
    // Whitelist failures count as skipped lines, so one bad line cannot
    // stall later offers or expose a non-whitelisted field in storage.
    let events = payload.list("events");
    let valid = events
        .iter()
        .filter(|e| check_event(e, now_ms).is_ok())
        .collect::<Vec<_>>();
    let bodies = valid.iter().map(|e| sorted_compact(e)).collect::<Vec<_>>();
    let dropped = events.len() - valid.len();
    let inserted = immediate(conn, |conn| {
        let mut insert=conn.prepare_cached(
            "INSERT OR IGNORE INTO ge_bridge_events (t_ms,type,slot,body,received_at) VALUES (?,?,?,?,?)")?;
        let mut inserted = 0;
        for (event, body) in valid.iter().zip(&bodies) {
            inserted += insert.execute(params![
                event.int("t"),
                event.text("type"),
                event["slot"].as_i64(),
                body,
                now
            ])?;
        }
        let start = position(conn, reader)?;
        let moves = if let Some(base) = payload.get("base") {
            *base == cursor(conn, reader)?
        } else {
            start
                .as_ref()
                .is_none_or(|s| payload["from"] == 0 || payload["from"] == s.0)
        };
        if moves {
            move_cursor(conn, reader, start.as_ref(), payload, &valid, dropped, now)?;
        }
        Ok(inserted)
    })?;
    Ok(CommittedBatch {
        connection,
        now,
        reader: reader.map(str::to_owned),
        inserted,
        dropped,
        include_anchor: payload.get("base").is_some(),
    })
}

fn move_cursor(
    conn: &Connection,
    reader: Option<&str>,
    start: Option<&(i64, String)>,
    payload: &Value,
    valid: &[&Value],
    dropped: usize,
    now: i64,
) -> Result<()> {
    let stored = one(conn, "SELECT * FROM ge_bridge_event_cursor", [])?;
    let mut offset = payload.int("to");
    let mut anchor = payload.text("anchor");
    if let Some(base) = payload.get("base")
        && payload["from"] == 0
        && offset == 0
    {
        // A selected file with no complete line has no replayable identity.
        offset = base.int("offset");
        anchor = base.text("anchor");
        let packet = json!({"from":offset,"to":offset,"anchor":anchor,"read_at":payload["read_at"],"skipped":payload["skipped"],"eof":payload["eof"]});
        allowance_events::record_cursor(conn, start, &packet, valid, dropped, now)?;
    } else {
        allowance_events::record_cursor(conn, start, payload, valid, dropped, now)?;
    }
    let mut covered = stored.as_ref().and_then(|r| r["covered_to"].as_i64());
    let reached = if payload.yes("eof") {
        Some(payload.int("read_at"))
    } else {
        valid.iter().map(|e| e.int("t")).max()
    };
    if let Some(ms) = reached {
        covered = Some(covered.unwrap_or_default().max(ms / 1000));
    }
    if let Some(reader) = reader {
        let mut previous = readers(conn)?;
        let old = previous
            .as_object_mut()
            .ok_or(Error::Corrupt("invalid stored readers"))?;
        old.shift_remove(reader);
        let mut newest = vec![(
            reader.to_owned(),
            json!({"offset":offset,"anchor":anchor,"at":now}),
        )];
        newest.extend(std::mem::take(old));
        newest.sort_by_key(|(_, r)| std::cmp::Reverse(r.int("at")));
        store(
            conn,
            READERS_KEY,
            &Value::Object(newest.into_iter().take(MAX_READERS).collect()),
        )?;
        // Preserve the collector's own file position in the shared cursor.
        offset = stored.as_ref().map_or(0, |s| s.int("byte_offset"));
        anchor = stored.as_ref().map_or("", |s| s.text("anchor"));
    }
    conn.execute(
        "INSERT INTO ge_bridge_event_cursor
         (id,byte_offset,anchor,covered_to,skipped_lines,updated_at)
         VALUES (1,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET
         byte_offset=excluded.byte_offset,anchor=excluded.anchor,
         covered_to=excluded.covered_to,
         skipped_lines=ge_bridge_event_cursor.skipped_lines + excluded.skipped_lines,
         updated_at=excluded.updated_at",
        params![
            offset,
            anchor,
            covered,
            payload.int("skipped") + dropped as i64,
            now
        ],
    )?;
    Ok(())
}

/// A version change or late event rebuilds and rechecks covered links. If any
/// step fails, the old fold and its links stay together for the next retry.
pub fn refresh(conn: &Connection, now: Option<i64>) -> Result<bool> {
    immediate(conn, |conn| {
        let version: Option<((i64, i64), i64, i64)> = conn
            .query_row(
                "SELECT version,last_event_id,last_t_ms,coalesce(json_extract(state_json,'$.rules'),0)
                 FROM event_ledger_state WHERE id=1",
                [],
                |r| Ok(((r.get(0)?, r.get(3)?), r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let rebuilt = if let Some(((VERSION, RULES), last_id, last_t)) = version {
            let first: Option<i64> = conn.query_row(
                "SELECT min(t_ms) FROM ge_bridge_events WHERE event_id>?",
                [last_id],
                |r| r.get(0),
            )?;
            if first.is_some_and(|t| t < last_t) {
                rebuild_locked(conn)?;
                true
            } else {
                if first.is_some() {
                    fold_rows(conn, load_state(conn)?, Vec::new())?;
                }
                false
            }
        } else {
            rebuild_locked(conn)?;
            true
        };
        if let Some(now) = now {
            link_buys(conn, now, rebuilt)?;
        }
        Ok(rebuilt)
    })
}

pub fn rebuild(conn: &Connection) -> Result<()> {
    immediate(conn, rebuild_locked)
}

fn rebuild_locked(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "DELETE FROM event_decant_lots;
         DELETE FROM event_trips;
         DELETE FROM event_fills;
         DELETE FROM event_offers;
         DELETE FROM event_ledger_state;",
    )?;
    let entries = forget_entries(conn)?;
    fold_rows(conn, State::default(), entries)
}

fn load_state(conn: &Connection) -> Result<State> {
    let s: String = conn.query_row(
        "SELECT state_json FROM event_ledger_state WHERE id=1",
        [],
        |r| r.get(0),
    )?;
    Ok(serde_json::from_str(&s)?)
}

fn forget_entries(conn: &Connection) -> Result<Vec<Value>> {
    let mut entries: Vec<Value> = setting(conn, FORGOTTEN_KEY)?
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default();
    entries.sort_by_key(|r| r.int("t"));
    Ok(entries)
}

pub fn forget(conn: &Connection, units: &BTreeMap<i64, i64>) -> Result<()> {
    if conn.is_autocommit() {
        immediate(conn, |c| forget_locked(c, units))
    } else {
        forget_locked(conn, units)
    }
}

fn forget_locked(conn: &Connection, units: &BTreeMap<i64, i64>) -> Result<()> {
    let last: Option<i64> = conn
        .query_row(
            "SELECT last_t_ms FROM event_ledger_state WHERE id=1 AND version=?",
            [VERSION],
            |r| r.get(0),
        )
        .optional()?;
    let at = last
        .ok_or_else(|| Error::Invalid("the event ledger is not current".into()))?
        .checked_add(1)
        .ok_or(Error::Overflow)?;
    let mut entries = forget_entries(conn)?;
    for (&id, &qty) in units {
        ensure(id > 0 && qty > 0, "invalid forgotten units")?;
        entries.push(json!({"item":id,"t":at,"qty":qty}));
    }
    store(conn, FORGOTTEN_KEY, &Value::Array(entries))?;
    rebuild_locked(conn)
}

pub fn unforget(conn: &Connection, item_id: i64, t_ms: i64) -> Result<bool> {
    immediate(conn, |conn| {
        let mut rows = forget_entries(conn)?;
        let len = rows.len();
        rows.retain(|r| r["item"] != item_id || r["t"] != t_ms);
        if rows.len() == len {
            return Ok(false);
        }
        store(conn, FORGOTTEN_KEY, &Value::Array(rows))?;
        rebuild_locked(conn)?;
        Ok(true)
    })
}

pub fn forgotten(conn: &Connection) -> Result<Vec<Value>> {
    let entries = forget_entries(conn)?;
    if entries.is_empty() {
        return Ok(vec![]);
    }
    let mut pieces = BTreeMap::new();
    if exists(
        conn,
        "SELECT 1 FROM event_ledger_state WHERE id=1 AND version=?",
        [VERSION],
    )? {
        for piece in load_state(conn)?.forgotten {
            let (qty, cost) = pieces
                .entry((piece.item_id, piece.t))
                .or_insert((0i64, 0i64));
            *qty = qty.checked_add(piece.qty).ok_or(Error::Overflow)?;
            *cost = cost
                .checked_add(piece.cost.unwrap_or(0))
                .ok_or(Error::Overflow)?;
        }
    }
    let mut out = Vec::new();
    for entry in entries {
        let id = entry.int("item");
        let at = entry.int("t");
        let (qty, cost) = pieces.get(&(id, at)).copied().unwrap_or_default();
        out.push(json!({"item_id":id,"t_ms":at,"dropped":qty,"cost_gp":cost}));
    }
    out.sort_by_key(|r| std::cmp::Reverse(r.int("t_ms")));
    Ok(out)
}

fn fold_rows(conn: &Connection, mut state: State, forgets: Vec<Value>) -> Result<()> {
    let ctx = Context {
        exempt: reference_data::load_tax_exempt(),
        names: conn
            .prepare("SELECT item_id,name FROM items")?
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?,
    };
    let mut rows = conn.prepare(
        "SELECT event_id,t_ms,body FROM ge_bridge_events WHERE event_id>? ORDER BY t_ms,event_id",
    )?;
    let mut events = rows.query([state.last_event_id])?;
    let mut forgets = forgets.into_iter().peekable();
    let mut next = events.next()?;
    let mut batch = Vec::with_capacity(FOLD_BATCH);
    loop {
        // A forget predates all later-arriving events of its own millisecond.
        let at = next
            .map(|r| r.get::<_, i64>(1))
            .transpose()?
            .unwrap_or(i64::MAX);
        if let Some(entry) = forgets.next_if(|e| e.int("t") <= at) {
            batch.push((
                None,
                json!({"type":"forget","t":entry["t"],"itemId":entry["item"],"qty":entry["qty"]}),
            ));
        } else if let Some(row) = next {
            let event: Value = serde_json::from_str(
                row.get_ref(2)?
                    .as_str()
                    .map_err(|_| Error::Corrupt("invalid event body"))?,
            )?;
            batch.push((Some(row.get::<_, i64>(0)?), event));
            next = events.next()?;
        } else {
            break;
        }
        if batch.len() == FOLD_BATCH || (next.is_none() && forgets.peek().is_none()) {
            let changes =
                event_ledger::fold(&mut state, batch.iter().map(|(id, e)| (*id, e)), &ctx)?;
            write_changes(conn, changes)?;
            batch.clear();
        }
    }
    conn.execute(
        "INSERT INTO event_ledger_state (id,version,last_event_id,last_t_ms,state_json)
         VALUES (1,?,?,?,?) ON CONFLICT(id) DO UPDATE SET version=excluded.version,
         last_event_id=excluded.last_event_id,last_t_ms=excluded.last_t_ms,state_json=excluded.state_json",
        params![VERSION,state.last_event_id,state.last_t,spaced(&state)?]
    )?;
    Ok(())
}

fn write_changes(conn: &Connection, changes: Changes) -> Result<()> {
    let mut offers = conn.prepare_cached(
        "INSERT INTO event_offers (offer_id,slot,side,item_id,price,total,placed_ts,first_ts,
          done,spent,done_before,spent_before,ended,ended_ts,cleared_ts,unobserved,opening)
         VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
         ON CONFLICT(offer_id) DO UPDATE SET
          slot=excluded.slot,side=excluded.side,item_id=excluded.item_id,price=excluded.price,
          total=excluded.total,placed_ts=excluded.placed_ts,first_ts=excluded.first_ts,
          done=excluded.done,spent=excluded.spent,done_before=excluded.done_before,
          spent_before=excluded.spent_before,ended=excluded.ended,ended_ts=excluded.ended_ts,
          cleared_ts=excluded.cleared_ts,unobserved=excluded.unobserved,opening=excluded.opening",
    )?;
    let seconds = |t: i64| t / 1000;
    for o in changes.offers.values() {
        offers.execute(params![
            o.id,
            o.slot,
            o.side,
            o.item_id,
            o.price,
            o.total,
            o.placed_t.map(seconds),
            o.first_t / 1000,
            o.done,
            o.spent,
            o.done_before,
            o.spent_before,
            o.ended,
            o.ended_t.map(seconds),
            o.cleared_t.map(seconds),
            o.unobserved,
            o.opening
        ])?;
    }
    let mut fills=conn.prepare_cached(
        "INSERT INTO event_fills (fill_id,event_id,offer_id,side,item_id,ts,low_ts,qty,gp,gp_known,basis)
         VALUES (?,?,?,?,?,?,?,?,?,?,?)")?;
    for f in changes.fills {
        fills.execute(params![
            f.fill_id, f.event_id, f.offer_id, f.side, f.item_id, f.ts, f.low_ts, f.qty, f.gp,
            f.gp_known, f.basis
        ])?;
    }
    let mut trips = conn.prepare_cached(
        "INSERT INTO event_trips (sell_fill_id,seq,item_id,qty,lot_id,buy_offer_id,sell_offer_id,
          cost_gp,gross_gp,tax_gp,profit_gp,bought_ts,buy_placed_ts,sold_ts)
         VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
    )?;
    for t in changes.trips {
        trips.execute(params![
            t.sell_fill_id,
            t.seq,
            t.item_id,
            t.qty,
            t.lot_id,
            t.buy_offer_id,
            t.sell_offer_id,
            t.cost_gp,
            t.gross_gp,
            t.tax_gp,
            t.profit_gp,
            t.bought_ts,
            t.buy_placed_ts,
            t.sold_ts
        ])?;
    }
    let mut decants=conn.prepare_cached(
        "INSERT INTO event_decant_lots (event_id,seq,kind,item_id,lot_id,buy_offer_id,qty,cost_gp,ts)
         VALUES (?,?,?,?,?,?,?,?,?)")?;
    for d in changes.decants {
        decants.execute(params![
            d.event_id,
            d.seq,
            d.kind,
            d.item_id,
            d.lot_id,
            d.buy_offer_id,
            d.qty,
            d.cost_gp,
            d.ts
        ])?;
    }
    Ok(())
}

#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct UnconfirmedBuys {
    pub items: BTreeSet<i64>,
    pub slots: BTreeSet<i64>,
    pub changed: BTreeSet<i64>,
    pub waiting: bool,
}

pub fn buy_changed_since(conn: &Connection, saved_at: i64, now: i64) -> Result<bool> {
    exists(
        conn,
        "SELECT 1 FROM ge_bridge_events WHERE t_ms>=? AND received_at<=?
         AND json_extract(body,'$.side')='buy' LIMIT 1",
        [saved_at.checked_mul(1000).ok_or(Error::Overflow)?, now],
    )
}

/// A buy commits the whole escrow until a newer purse is seen. Slot and
/// wallet freshness are independent, and same-second sightings are ambiguous.
pub fn unconfirmed_buys(
    conn: &Connection,
    snapshot: Option<&Value>,
    now: i64,
) -> Result<UnconfirmedBuys> {
    let mut result = UnconfirmedBuys::default();
    let Some(snapshot) = snapshot else {
        return Ok(result);
    };
    let mut pocket = snapshot.int("saved_at");
    if !snapshot.yes("inventory_loaded") || !snapshot.yes("logged_in") {
        let last: Option<i64> = conn.query_row(
            "SELECT max(ts) FROM cash_series WHERE inventory_cash IS NOT NULL AND ts<=?",
            [pocket],
            |r| r.get(0),
        )?;
        let seen = setting(conn, ge_bridge::LAST_PURSE_KEY)?
            .and_then(|v| v.as_i64())
            .filter(|&t| t <= pocket);
        pocket = last.max(seen).unwrap_or_default();
    }
    let sighted = conn
        .prepare_cached("SELECT slot,source_at FROM ge_bridge_buy_slots")?
        .query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?)))?
        .collect::<rusqlite::Result<BTreeMap<_, _>>>()?;
    let since = if sighted.len() == 8 {
        pocket.min(*sighted.values().min().unwrap())
    } else {
        0
    };
    let mut stmt=conn.prepare_cached(
        "SELECT g.slot,g.t_ms,json_extract(g.body,'$.itemId'),g.type,o.ended_ts,o.cleared_ts,
           o.offer_id IS NULL AND g.event_id<=(SELECT last_event_id FROM event_ledger_state WHERE id=1)
         FROM ge_bridge_events g LEFT JOIN event_offers o ON o.offer_id=g.event_id
         WHERE g.t_ms>=? AND g.type IN ('placed','fill','completed','cancelled','collected','cleared')
         AND json_extract(g.body,'$.side')='buy' AND g.received_at<=?")?;
    let mut rows = stmt.query([since.checked_mul(1000).ok_or(Error::Overflow)?, now])?;
    while let Some(row) = rows.next()? {
        let slot = row.get(0)?;
        let ts = row.get::<_, i64>(1)? / 1000;
        let newer = ts >= sighted.get(&slot).copied().unwrap_or_default();
        if newer {
            result.changed.insert(slot);
        }
        // A folded "placed" without an order row is another PC's sighting of an order that has
        // its own row, under the event that placed it.
        if row.get::<_, String>(3)? != "placed" || row.get::<_, Option<bool>>(6)? == Some(true) {
            continue;
        }
        result.waiting |= ts >= pocket;
        if newer {
            result.slots.insert(slot);
            if ts >= pocket
                || (row.get::<_, Option<i64>>(4)?.is_none()
                    && row.get::<_, Option<i64>>(5)?.is_none())
            {
                result.items.insert(row.get(2)?);
            }
        }
    }
    let any_seen =
        snapshot.yes("ge_loaded") && snapshot.list("slots").iter().any(|s| s.yes("seen"));
    if !result.slots.is_empty() && !any_seen {
        result.waiting = true;
    }
    Ok(result)
}

pub fn active(conn: &Connection) -> Result<bool> {
    exists(conn,
        "SELECT 1 FROM event_ledger_state s CROSS JOIN ge_bridge_event_cursor c
         WHERE s.id=1 AND s.version=? AND s.last_event_id=(SELECT max(event_id) FROM ge_bridge_events)
         AND c.covered_to IS NOT NULL AND NOT EXISTS (
            SELECT 1 FROM ge_bridge_snapshot WHERE id=1 AND saved_at-? > c.covered_to
         )",[VERSION,LAG_S])
}

/// Recover counters on legacy snapshots only when coverage and both ends of
/// the offer are unambiguous. Newer clients send these counters explicitly.
pub fn legacy_collections(
    conn: &Connection,
    slots: &[Value],
    at: i64,
) -> Result<BTreeMap<i64, (i64, i64)>> {
    let mut found = BTreeMap::new();
    let need = slots
        .iter()
        .filter(|s| s["state"] != "EMPTY" && s.get("collected_gp").is_none());
    if need.clone().next().is_none()
        || !active(conn)?
        || !exists(
            conn,
            "SELECT 1 FROM ge_bridge_event_cursor WHERE covered_to > ? AND skipped_lines=0",
            [at],
        )?
    {
        return Ok(found);
    }
    let ms = at.checked_mul(1000).ok_or(Error::Overflow)?;
    for s in need {
        let slot = s.int("slot");
        let Some(row) = one(
            conn,
            "SELECT t_ms,body FROM ge_bridge_events WHERE slot=? AND t_ms<?
             ORDER BY t_ms DESC,event_id DESC LIMIT 1",
            [slot, ms.checked_add(1000).ok_or(Error::Overflow)?],
        )?
        else {
            continue;
        };
        if row.int("t_ms") > ms {
            continue;
        }
        let e: Value = serde_json::from_str(row.text("body"))?;
        if e["type"] == "cleared"
            || e["itemId"] != s["item_id"]
            || e["price"] != s["price"]
            || e["total"] != s["qty"]
            || e["done"] != s["filled"]
            || e["spent"] != s["spent"]
            || e["state"] != s["state"]
        {
            continue;
        }
        let Some(offer)=one(conn,
            "SELECT g.t_ms,o.offer_id,o.placed_ts FROM event_offers o JOIN ge_bridge_events g
             ON g.event_id=o.offer_id WHERE o.slot=? AND o.first_ts<=?
             AND (o.cleared_ts IS NULL OR o.cleared_ts>=?) ORDER BY g.t_ms DESC,o.offer_id DESC LIMIT 1",
            [slot,at,at])? else{continue;};
        if offer["placed_ts"].is_null() {
            continue;
        }
        let last: Option<String> = conn
            .query_row(
                "SELECT body FROM ge_bridge_events WHERE slot=? AND type='collected'
             AND (t_ms,event_id)>=(?,?) AND t_ms<=?
             ORDER BY t_ms DESC,event_id DESC LIMIT 1",
                [slot, offer.int("t_ms"), offer.int("offer_id"), ms],
                |r| r.get(0),
            )
            .optional()?;
        let Some(last) = last else {
            found.insert(slot, (0, 0));
            continue;
        };
        let collect: Value = serde_json::from_str(&last)?;
        let qty = collect.int("collectedQty");
        let gp = collect.int("collectedCoins");
        if collect.int("qty") <= qty
            && collect.int("coins") <= gp
            && ge_bridge::plausible_collections(
                collect.text("state"),
                collect.int("price"),
                collect.int("total"),
                collect.int("done"),
                collect.int("spent"),
                qty,
                gp,
            )
        {
            found.insert(slot, (qty, gp));
        }
    }
    Ok(found)
}

pub fn open_lots(conn: &Connection) -> Result<Option<crate::bridge_views::Lots>> {
    if !active(conn)? {
        return Ok(None);
    }
    Ok(Some(
        load_state(conn)?
            .lots
            .into_iter()
            .filter(|(_, lots)| !lots.is_empty())
            .map(|(item, lots)| {
                (
                    item,
                    lots.into_iter()
                        .map(|lot| crate::bridge_views::Lot {
                            buy_event_id: lot.id,
                            qty: lot.qty,
                            cost_gp: lot.cost,
                            bought_ts: lot.t / 1000,
                            buy_offer_id: lot.offer,
                        })
                        .collect(),
                )
            })
            .collect(),
    ))
}

pub fn held_lots(conn: &Connection) -> Result<Option<Vec<Value>>> {
    if !exists(
        conn,
        "SELECT 1 FROM event_ledger_state WHERE id=1 AND version=?",
        [VERSION],
    )? {
        return Ok(None);
    }
    let mut rows = vec![];
    for (item, lots) in load_state(conn)?.lots {
        for lot in lots {
            rows.push(json!({"item_id":item,"qty":lot.qty,"cost_gp":lot.cost,"bought_ts":lot.t/1000,"buy_offer_id":lot.offer}));
        }
    }
    Ok(Some(rows))
}

pub fn trip_rows(conn: &Connection, start: i64, end: i64) -> Result<Vec<Value>> {
    many(
        conn,
        "SELECT item_id,qty AS quantity,cost_gp AS buy_cost_gp,
                gross_gp AS sell_gross_gp,tax_gp AS sell_tax_gp,
                profit_gp AS realised_profit_gp,sold_ts,
                sell_offer_id AS sell_lifecycle,buy_offer_id AS buy_lifecycle,
                coalesce(buy_placed_ts,bought_ts) AS buy_opened_ts
         FROM event_trips WHERE lot_id IS NOT NULL AND sold_ts>? AND sold_ts<=?
         ORDER BY sold_ts,sell_fill_id,seq",
        [start, end],
    )
}

pub fn liquidations(conn: &Connection, start: i64, end: i64) -> Result<Value> {
    one(
        conn,
        "SELECT coalesce(sum(qty),0) AS units,coalesce(sum(gross_gp-tax_gp),0) AS net_proceeds_gp,
                coalesce(sum(CASE WHEN gross_gp IS NULL THEN qty END),0) AS unknown_units
         FROM event_trips WHERE lot_id IS NULL AND sold_ts>? AND sold_ts<=?",
        [start, end],
    )?
    .ok_or(Error::Corrupt("missing aggregate row"))
}
