-- GE Bridge's append-only event log (events.jsonl beside state.json), as the collector ships it:
-- only whitelisted numeric and enum fields, one row per event, in file order. The canonical JSON
-- body is the natural key, so a replayed or overlapping batch inserts nothing. `t_ms` is the
-- plugin's own millisecond clock, kept because several events share a second.
CREATE TABLE ge_bridge_events (
    event_id INTEGER PRIMARY KEY,
    t_ms INTEGER NOT NULL CHECK (t_ms > 0),
    type TEXT NOT NULL CHECK (type IN (
        'start', 'login', 'logout', 'baseline', 'placed', 'fill', 'cancelled', 'completed',
        'collected', 'cleared', 'decant'
    )),
    slot INTEGER CHECK (slot IS NULL OR slot BETWEEN 0 AND 7),
    body TEXT NOT NULL UNIQUE,
    received_at INTEGER NOT NULL CHECK (received_at >= 0)
) STRICT;
CREATE INDEX ge_bridge_events_time ON ge_bridge_events(t_ms, event_id);

-- Where the collector continues reading: a byte offset at a line boundary and a hash of the bytes
-- just before it, which identifies the file it belongs to. It is committed together with the
-- events it covers, so a lost response or a restart neither skips nor repeats lines.
-- `covered_to` is the time up to which the stored log is known complete.
CREATE TABLE ge_bridge_event_cursor (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    byte_offset INTEGER NOT NULL CHECK (byte_offset >= 0),
    anchor TEXT NOT NULL,
    covered_to INTEGER CHECK (covered_to IS NULL OR covered_to >= 0),
    skipped_lines INTEGER NOT NULL DEFAULT 0 CHECK (skipped_lines >= 0),
    updated_at INTEGER NOT NULL CHECK (updated_at >= 0)
) STRICT;

-- Everything below is derived from ge_bridge_events by event_ledger.fold and can be rebuilt from
-- it at any time (ge_events.rebuild). Times are unix seconds.

-- One row per GE offer: placed (placed_ts) or first seen already open (placed_ts NULL, with the
-- fills it had by then in done_before/spent_before), and how it ended.
CREATE TABLE event_offers (
    offer_id INTEGER PRIMARY KEY,
    slot INTEGER NOT NULL CHECK (slot BETWEEN 0 AND 7),
    side TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    item_id INTEGER NOT NULL CHECK (item_id > 0),
    price INTEGER NOT NULL CHECK (price > 0),
    total INTEGER NOT NULL CHECK (total > 0),
    placed_ts INTEGER,
    first_ts INTEGER NOT NULL,
    done INTEGER NOT NULL CHECK (done >= 0),
    spent INTEGER NOT NULL CHECK (spent >= 0),
    done_before INTEGER NOT NULL CHECK (done_before >= 0),
    spent_before INTEGER NOT NULL CHECK (spent_before >= 0),
    ended TEXT CHECK (ended IN ('completed', 'cancelled')),
    ended_ts INTEGER,
    cleared_ts INTEGER,
    -- The slot was found empty or holding another offer without the log showing why: fills and
    -- collections of this offer may be missing.
    unobserved INTEGER NOT NULL CHECK (unobserved IN (0, 1)),
    -- Open when the log started: its fills before then are an opening balance, not trades.
    opening INTEGER NOT NULL CHECK (opening IN (0, 1))
) STRICT;
CREATE INDEX event_offers_item ON event_offers(item_id, side, cleared_ts);

-- Every fill with its exact gp. basis: 'exact' (seen as it happened), 'offline' (happened while
-- logged out, after low_ts), 'gap' (counters moved without a fill event: after low_ts, or at an
-- unknown earlier time when NULL), 'opening' (bought before the log started; cost from the offer's
-- counters).
CREATE TABLE event_fills (
    fill_id INTEGER PRIMARY KEY,
    event_id INTEGER NOT NULL REFERENCES ge_bridge_events(event_id),
    offer_id INTEGER NOT NULL REFERENCES event_offers(offer_id),
    side TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    item_id INTEGER NOT NULL CHECK (item_id > 0),
    ts INTEGER NOT NULL,
    low_ts INTEGER,
    qty INTEGER NOT NULL CHECK (qty > 0),
    gp INTEGER NOT NULL CHECK (gp >= 0),
    gp_known INTEGER NOT NULL CHECK (gp_known IN (0, 1)),
    basis TEXT NOT NULL CHECK (basis IN ('exact', 'offline', 'gap', 'opening'))
) STRICT;
CREATE INDEX event_fills_offer ON event_fills(offer_id);

-- Each sell fill split over the FIFO lots it consumed. lot_id NULL: no earlier known buy (stock
-- from before the log), so cost unknown. Sale gp is gross; tax is the project's per-unit tax of the
-- fill's average price.
CREATE TABLE event_trips (
    sell_fill_id INTEGER NOT NULL REFERENCES event_fills(fill_id),
    seq INTEGER NOT NULL CHECK (seq >= 0),
    item_id INTEGER NOT NULL CHECK (item_id > 0),
    qty INTEGER NOT NULL CHECK (qty > 0),
    lot_id INTEGER,
    buy_offer_id INTEGER,
    sell_offer_id INTEGER NOT NULL,
    cost_gp INTEGER CHECK (cost_gp IS NULL OR cost_gp >= 0),
    gross_gp INTEGER CHECK (gross_gp IS NULL OR gross_gp >= 0),
    tax_gp INTEGER CHECK (tax_gp IS NULL OR tax_gp >= 0),
    profit_gp INTEGER CHECK (
        profit_gp IS NULL OR profit_gp = gross_gp - tax_gp - cost_gp
    ),
    bought_ts INTEGER,
    buy_placed_ts INTEGER,
    sold_ts INTEGER NOT NULL,
    PRIMARY KEY (sell_fill_id, seq)
) STRICT;
CREATE INDEX event_trips_sold ON event_trips(sold_ts);

-- The fold's position and its open state (offers in slots, unsold lots), so each batch folds only
-- new events. A different version makes the next refresh rebuild every derived row.
CREATE TABLE event_ledger_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL,
    last_event_id INTEGER NOT NULL,
    last_t_ms INTEGER NOT NULL,
    state_json TEXT NOT NULL
) STRICT;
