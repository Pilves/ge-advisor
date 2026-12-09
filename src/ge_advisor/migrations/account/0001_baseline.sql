-- Account schema v1, generated from the combined schema at version 28.
-- Apply as a numbered migration inside the runner's transaction.
-- Watchlist item IDs refer to the separately attached market catalog.
-- The discontinued app trade log and its historical rows stay in the combined rollback copy.

CREATE TABLE settings (
    key        TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
) STRICT;

CREATE TABLE fu_snapshot (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    saved_at INTEGER NOT NULL,
    checked_at INTEGER NOT NULL,
    slots_json TEXT NOT NULL
) STRICT;

CREATE TABLE bank_snapshot (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    saved_at INTEGER NOT NULL,
    checked_at INTEGER NOT NULL,
    items_json TEXT NOT NULL
) STRICT;

CREATE TABLE ge_bridge_snapshot (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    saved_at INTEGER NOT NULL,
    checked_at INTEGER NOT NULL,
    data_json TEXT NOT NULL
) STRICT;

CREATE TABLE watchlist (
    item_id INTEGER PRIMARY KEY,
    target_margin INTEGER CHECK (target_margin > 0),
    created_at INTEGER NOT NULL
) STRICT;

CREATE TABLE ge_bridge_buy_slots (
    slot INTEGER PRIMARY KEY CHECK (slot BETWEEN 0 AND 7),
    episode INTEGER NOT NULL CHECK (episode >= 0),
    state TEXT NOT NULL CHECK (state IN (
        'EMPTY', 'BUYING', 'BOUGHT', 'SELLING', 'SOLD', 'CANCELLED_BUY', 'CANCELLED_SELL'
    )),
    item_id INTEGER NOT NULL CHECK (item_id >= 0),
    price INTEGER NOT NULL CHECK (price >= 0),
    qty INTEGER NOT NULL CHECK (qty >= 0),
    filled INTEGER NOT NULL CHECK (filled BETWEEN 0 AND qty),
    spent INTEGER NOT NULL CHECK (spent >= 0),
    source_at INTEGER NOT NULL CHECK (source_at >= 0),
    detected_at INTEGER NOT NULL CHECK (detected_at >= 0)
) STRICT;

CREATE TABLE ge_bridge_buy_observations (
    id INTEGER PRIMARY KEY,
    slot INTEGER NOT NULL CHECK (slot BETWEEN 0 AND 7),
    episode INTEGER NOT NULL CHECK (episode >= 1),
    item_id INTEGER NOT NULL CHECK (item_id > 0),
    qty INTEGER NOT NULL CHECK (qty > 0),
    source_at INTEGER NOT NULL CHECK (source_at >= 0),
    detected_at INTEGER NOT NULL CHECK (detected_at >= 0),
    expires_at INTEGER NOT NULL CHECK (expires_at > source_at AND expires_at > detected_at),
    basis TEXT NOT NULL CHECK (basis IN (
        'first_observation', 'fill_increase', 'new_offer', 'uncertain_baseline'
    )), unit_cost INTEGER NOT NULL DEFAULT 0 CHECK (unit_cost >= 0),
    UNIQUE (slot, source_at)
) STRICT;

CREATE INDEX ge_bridge_buy_observations_expiry ON ge_bridge_buy_observations(expires_at);

CREATE TABLE screener_recommendations (
    rec_id INTEGER PRIMARY KEY,
    fingerprint TEXT NOT NULL UNIQUE,
    mode TEXT NOT NULL CHECK (mode IN ('flip_now', 'overnight')),
    item_id INTEGER NOT NULL CHECK (item_id > 0),
    rec_buy_price INTEGER NOT NULL CHECK (rec_buy_price > 0),
    rec_sell_price INTEGER NOT NULL CHECK (rec_sell_price > 0),
    rec_qty INTEGER NOT NULL CHECK (rec_qty > 0),
    liquidity_tier INTEGER CHECK (liquidity_tier BETWEEN 1 AND 4),
    created_ts INTEGER NOT NULL CHECK (created_ts >= 0),
    last_seen_ts INTEGER NOT NULL CHECK (last_seen_ts >= created_ts),
    window_end_ts INTEGER,
    assumed_capture_rate REAL NOT NULL CHECK (assumed_capture_rate BETWEEN 0 AND 1),
    buy_limit INTEGER CHECK (buy_limit IS NULL OR buy_limit >= 0),
    remaining_limit INTEGER CHECK (remaining_limit IS NULL OR remaining_limit >= 0)
, expected_sold_qty REAL
    CHECK (expected_sold_qty IS NULL OR expected_sold_qty >= 0), bid_arm TEXT
    CHECK (bid_arm IS NULL OR bid_arm IN ('plus1', 'join', 'deep')), bid_ref REAL
    CHECK (bid_ref IS NULL OR bid_ref > 0)) STRICT;

CREATE TABLE recommendation_exposures (
    id INTEGER PRIMARY KEY,
    rec_id INTEGER NOT NULL REFERENCES screener_recommendations(rec_id),
    shown_ts INTEGER NOT NULL CHECK (shown_ts >= 0),
    window_end_ts INTEGER,
    buy_limit INTEGER CHECK (buy_limit IS NULL OR buy_limit >= 0),
    remaining_limit INTEGER CHECK (remaining_limit IS NULL OR remaining_limit >= 0),
    UNIQUE (rec_id, shown_ts)
) STRICT;

CREATE INDEX recommendation_exposures_time ON recommendation_exposures(shown_ts, rec_id);

CREATE TABLE offer_lifecycles (
    lifecycle_id INTEGER PRIMARY KEY,
    slot_index INTEGER NOT NULL CHECK (slot_index BETWEEN 0 AND 7),
    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    item_id INTEGER NOT NULL CHECK (item_id > 0),
    limit_price INTEGER NOT NULL CHECK (limit_price > 0),
    total_quantity INTEGER NOT NULL CHECK (total_quantity > 0),
    opened_min_ts INTEGER NOT NULL CHECK (opened_min_ts >= 0),
    opened_max_ts INTEGER NOT NULL CHECK (opened_max_ts >= opened_min_ts),
    last_observed_ts INTEGER NOT NULL CHECK (last_observed_ts >= opened_max_ts),
    closed_min_ts INTEGER,
    closed_max_ts INTEGER,
    state TEXT NOT NULL DEFAULT 'OPEN'
        CHECK (state IN ('OPEN', 'FILLED', 'CANCELLED', 'REPRICED')),
    filled_qty INTEGER NOT NULL DEFAULT 0 CHECK (filled_qty BETWEEN 0 AND total_quantity),
    last_filled INTEGER NOT NULL DEFAULT 0 CHECK (last_filled BETWEEN 0 AND total_quantity),
    last_spent INTEGER NOT NULL DEFAULT 0 CHECK (last_spent >= 0),
    open_quality TEXT NOT NULL CHECK (open_quality IN ('BRACKETED', 'FIRST_SEEN')),
    counter_regressed INTEGER NOT NULL DEFAULT 0 CHECK (counter_regressed IN (0, 1)),
    fill_count_complete INTEGER NOT NULL DEFAULT 1 CHECK (fill_count_complete IN (0, 1)),
    recommendation_id INTEGER REFERENCES screener_recommendations(rec_id),
    attribution_status TEXT NOT NULL DEFAULT 'UNMATCHED'
        CHECK (attribution_status IN ('UNMATCHED', 'AMBIGUOUS', 'EXACT', 'MODIFIED')),
    rec_shown_ts INTEGER,
    rec_window_end_ts INTEGER,
    rec_liquidity_tier INTEGER CHECK (rec_liquidity_tier BETWEEN 1 AND 4),
    rec_capture_rate REAL CHECK (rec_capture_rate BETWEEN 0 AND 1),
    rec_buy_limit INTEGER CHECK (rec_buy_limit IS NULL OR rec_buy_limit >= 0),
    rec_remaining_limit INTEGER CHECK (rec_remaining_limit IS NULL OR rec_remaining_limit >= 0),
    price_override INTEGER NOT NULL DEFAULT 0 CHECK (price_override IN (0, 1)),
    quantity_override INTEGER NOT NULL DEFAULT 0 CHECK (quantity_override IN (0, 1)),
    window_outcome TEXT CHECK (window_outcome IN ('EXACT', 'CENSORED', 'NOT_BRACKETED')),
    window_filled_qty INTEGER CHECK (window_filled_qty BETWEEN 0 AND total_quantity),
    window_outcome_at INTEGER, liquidity_tier INTEGER CHECK (liquidity_tier IS NULL OR liquidity_tier BETWEEN 1 AND 4),
    CHECK ((closed_min_ts IS NULL) = (closed_max_ts IS NULL)),
    CHECK ((closed_min_ts IS NULL) = (state = 'OPEN')),
    CHECK (closed_min_ts IS NULL OR closed_max_ts >= closed_min_ts)
) STRICT;

CREATE UNIQUE INDEX offer_lifecycles_one_open_per_slot ON offer_lifecycles(slot_index)
    WHERE state = 'OPEN';

CREATE UNIQUE INDEX offer_lifecycles_one_per_recommendation ON offer_lifecycles(recommendation_id)
    WHERE recommendation_id IS NOT NULL;

CREATE INDEX offer_lifecycles_item_open ON offer_lifecycles(item_id, side, opened_max_ts);

CREATE INDEX offer_lifecycles_window ON offer_lifecycles(rec_window_end_ts)
    WHERE window_outcome IS NULL;

CREATE TABLE offer_fill_events (
    event_id INTEGER PRIMARY KEY,
    lifecycle_id INTEGER NOT NULL REFERENCES offer_lifecycles(lifecycle_id),
    qty_delta INTEGER NOT NULL CHECK (qty_delta > 0),
    spent_delta INTEGER NOT NULL DEFAULT 0 CHECK (spent_delta >= 0),
    spend_known INTEGER NOT NULL CHECK (spend_known IN (0, 1)),
    interval_low_ts INTEGER NOT NULL CHECK (interval_low_ts >= 0),
    interval_high_ts INTEGER NOT NULL CHECK (interval_high_ts >= interval_low_ts),
    censor_width_s INTEGER NOT NULL CHECK (censor_width_s >= 0),
    CHECK (spend_known = 0 OR spent_delta > 0),
    UNIQUE (lifecycle_id, interval_low_ts, interval_high_ts)
) STRICT;

CREATE INDEX offer_fill_events_lifecycle ON offer_fill_events(lifecycle_id, interval_high_ts);

CREATE TABLE offer_fill_pairs (
    pair_id INTEGER PRIMARY KEY,
    item_id INTEGER NOT NULL CHECK (item_id > 0),
    buy_event_id INTEGER NOT NULL REFERENCES offer_fill_events(event_id),
    sell_event_id INTEGER NOT NULL REFERENCES offer_fill_events(event_id),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    buy_cost_gp INTEGER CHECK (buy_cost_gp IS NULL OR buy_cost_gp >= 0),
    sell_proceeds_floor_gp INTEGER NOT NULL CHECK (sell_proceeds_floor_gp >= 0),
    min_after_tax_profit_gp INTEGER,
    buy_time_low_ts INTEGER NOT NULL,
    buy_time_high_ts INTEGER NOT NULL,
    sell_time_low_ts INTEGER NOT NULL,
    sell_time_high_ts INTEGER NOT NULL,
    roundtrip_min_s INTEGER NOT NULL CHECK (roundtrip_min_s >= 0),
    roundtrip_max_s INTEGER NOT NULL CHECK (roundtrip_max_s >= roundtrip_min_s), sell_gross_gp INTEGER CHECK (sell_gross_gp IS NULL OR sell_gross_gp >= 0), sell_tax_gp INTEGER CHECK (sell_tax_gp IS NULL OR sell_tax_gp >= 0), realised_profit_gp INTEGER CHECK (
        realised_profit_gp IS NULL
        OR realised_profit_gp = sell_gross_gp - sell_tax_gp - buy_cost_gp
    ),
    UNIQUE (buy_event_id, sell_event_id)
) STRICT;

CREATE INDEX offer_fill_pairs_item ON offer_fill_pairs(item_id, sell_time_high_ts);

CREATE TRIGGER offer_fill_events_no_update BEFORE UPDATE ON offer_fill_events
BEGIN SELECT RAISE(ABORT, 'offer fill events are immutable'); END;

CREATE TRIGGER offer_fill_events_no_delete BEFORE DELETE ON offer_fill_events
BEGIN SELECT RAISE(ABORT, 'offer fill events are immutable'); END;

CREATE TRIGGER offer_fill_pairs_no_update BEFORE UPDATE ON offer_fill_pairs
BEGIN SELECT RAISE(ABORT, 'offer fill pairs are immutable'); END;

CREATE TRIGGER offer_fill_pairs_no_delete BEFORE DELETE ON offer_fill_pairs
BEGIN SELECT RAISE(ABORT, 'offer fill pairs are immutable'); END;

CREATE TABLE offer_slot_observations (
    slot_index INTEGER PRIMARY KEY CHECK (slot_index BETWEEN 0 AND 7),
    state TEXT NOT NULL CHECK (state IN (
        'EMPTY', 'BUYING', 'BOUGHT', 'SELLING', 'SOLD', 'CANCELLED_BUY', 'CANCELLED_SELL'
    )),
    item_id INTEGER NOT NULL CHECK (item_id >= 0),
    price INTEGER NOT NULL CHECK (price >= 0),
    qty INTEGER NOT NULL CHECK (qty >= 0),
    filled INTEGER NOT NULL CHECK (filled BETWEEN 0 AND qty),
    spent INTEGER NOT NULL CHECK (spent >= 0),
    observed_ts INTEGER NOT NULL CHECK (observed_ts >= 0)
) STRICT;

CREATE INDEX offer_fill_pairs_sell ON offer_fill_pairs(sell_event_id);

CREATE TABLE holding_dismissals (
    item_id INTEGER PRIMARY KEY CHECK (item_id > 0),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    dismissed_at INTEGER NOT NULL CHECK (dismissed_at >= 0)
) STRICT;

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

CREATE TABLE ge_bridge_event_cursor (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    byte_offset INTEGER NOT NULL CHECK (byte_offset >= 0),
    anchor TEXT NOT NULL,
    covered_to INTEGER CHECK (covered_to IS NULL OR covered_to >= 0),
    skipped_lines INTEGER NOT NULL DEFAULT 0 CHECK (skipped_lines >= 0),
    updated_at INTEGER NOT NULL CHECK (updated_at >= 0)
) STRICT;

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

CREATE TABLE event_ledger_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL,
    last_event_id INTEGER NOT NULL,
    last_t_ms INTEGER NOT NULL,
    state_json TEXT NOT NULL
) STRICT;

CREATE TABLE event_decant_lots (
    event_id INTEGER NOT NULL REFERENCES ge_bridge_events(event_id),
    seq INTEGER NOT NULL CHECK (seq >= 0),
    kind TEXT NOT NULL CHECK (kind IN ('consumed', 'created')),
    item_id INTEGER NOT NULL CHECK (item_id > 0),
    lot_id INTEGER NOT NULL,
    buy_offer_id INTEGER,
    qty INTEGER NOT NULL CHECK (qty > 0),
    cost_gp INTEGER CHECK (cost_gp IS NULL OR cost_gp >= 0),
    ts INTEGER NOT NULL,
    PRIMARY KEY (event_id, seq)
) STRICT;

CREATE TABLE event_offer_links (
    offer_id INTEGER PRIMARY KEY REFERENCES ge_bridge_events(event_id),
    status TEXT NOT NULL CHECK (status IN ('app', 'none', 'unknown')),
    rec_id INTEGER,
    mode TEXT CHECK (mode IN ('flip_now', 'overnight')),
    shown_ts INTEGER,
    rec_bid INTEGER CHECK (rec_bid IS NULL OR rec_bid > 0),
    rec_ask INTEGER CHECK (rec_ask IS NULL OR rec_ask > 0),
    rec_qty INTEGER CHECK (rec_qty IS NULL OR rec_qty > 0),
    expected_sold_qty REAL CHECK (expected_sold_qty IS NULL OR expected_sold_qty >= 0),
    liquidity_tier INTEGER CHECK (liquidity_tier IS NULL OR liquidity_tier BETWEEN 1 AND 4),
    linked_at INTEGER NOT NULL, bid_arm TEXT
    CHECK (bid_arm IS NULL OR bid_arm IN ('plus1', 'join', 'deep')), bid_ref REAL
    CHECK (bid_ref IS NULL OR bid_ref > 0), bid_test INTEGER
    CHECK (bid_test IS NULL OR bid_test IN (0, 1)),
    CHECK ((status = 'app') = (rec_id IS NOT NULL)),
    CHECK (status = 'app' OR (shown_ts IS NULL AND rec_bid IS NULL AND rec_ask IS NULL
                              AND rec_qty IS NULL AND expected_sold_qty IS NULL))
) STRICT;

PRAGMA user_version = 1;
