-- Durable GE Bridge lifecycle and recommendation attribution. Unlike observed_buys, these rows
-- never expire: they preserve slot transitions and interval-censored fill deltas for calibration.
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
) STRICT;

-- Repeated page refreshes expose the same rec_id again; timestamps keep matching bounded without
-- manufacturing multiple recommendations from one unchanged card.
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
    window_outcome_at INTEGER,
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

-- Seed current active slots as uncertain baselines so the first post-upgrade POST cannot
-- mislabel an old offer or its old fills as a new bracketed lifecycle.
INSERT INTO offer_lifecycles
    (slot_index, side, item_id, limit_price, total_quantity, opened_min_ts, opened_max_ts,
     last_observed_ts, filled_qty, last_filled, last_spent, open_quality)
SELECT
    json_extract(s.value, '$.slot'),
    CASE WHEN json_extract(s.value, '$.state') IN ('BUYING', 'BOUGHT') THEN 'BUY' ELSE 'SELL' END,
    json_extract(s.value, '$.item_id'), json_extract(s.value, '$.price'),
    json_extract(s.value, '$.qty'), g.saved_at, g.saved_at, g.saved_at,
    json_extract(s.value, '$.filled'), json_extract(s.value, '$.filled'),
    json_extract(s.value, '$.spent'), 'FIRST_SEEN'
FROM ge_bridge_snapshot g, json_each(g.data_json, '$.slots') s
WHERE json_extract(g.data_json, '$.logged_in') = 1
  AND json_extract(g.data_json, '$.ge_loaded') = 1
  AND json_extract(s.value, '$.seen') = 1
  AND json_extract(s.value, '$.state') IN ('BUYING', 'BOUGHT', 'SELLING', 'SOLD');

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

-- Each sell fill consumes prior buy fills in FIFO order. Sale value is only a limit-price floor:
-- RuneLite's getSpent() reports money spent and does not expose actual sell proceeds.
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
    roundtrip_max_s INTEGER NOT NULL CHECK (roundtrip_max_s >= roundtrip_min_s),
    UNIQUE (buy_event_id, sell_event_id)
) STRICT;
CREATE INDEX offer_fill_pairs_item ON offer_fill_pairs(item_id, sell_time_high_ts);

-- Fill deltas and their FIFO matches are append-only evidence.
CREATE TRIGGER offer_fill_events_no_update BEFORE UPDATE ON offer_fill_events
BEGIN SELECT RAISE(ABORT, 'offer fill events are immutable'); END;
CREATE TRIGGER offer_fill_events_no_delete BEFORE DELETE ON offer_fill_events
BEGIN SELECT RAISE(ABORT, 'offer fill events are immutable'); END;
CREATE TRIGGER offer_fill_pairs_no_update BEFORE UPDATE ON offer_fill_pairs
BEGIN SELECT RAISE(ABORT, 'offer fill pairs are immutable'); END;
CREATE TRIGGER offer_fill_pairs_no_delete BEFORE DELETE ON offer_fill_pairs
BEGIN SELECT RAISE(ABORT, 'offer fill pairs are immutable'); END;
