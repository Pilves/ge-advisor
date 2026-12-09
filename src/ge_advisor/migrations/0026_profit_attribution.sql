-- Profit page bookkeeping. Additive only.

-- What the page showed as expected units sold for a recommendation (EP2's expected completed
-- quantity at the shown size), so a later buy can be compared with its forecast. NULL for rows
-- recorded before this column existed.
ALTER TABLE screener_recommendations ADD COLUMN expected_sold_qty REAL
    CHECK (expected_sold_qty IS NULL OR expected_sold_qty >= 0);

-- Derived like event_trips (event_ledger.fold, rebuilt with it): each decant's lot moves, so the
-- units held at any past time can be reconstructed. 'consumed' rows take units from an input
-- lot, 'created' rows open an output lot. cost_gp NULL: those units have no known cost.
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

-- Durable link from each buy offer placed in the event log to the recommendation on screen when
-- it was placed, written once when the buy is first seen and never rebuilt (exposures are pruned
-- after two days, so the link carries what later analysis needs). offer_id is the event_offers
-- id, which is the id of the event that placed the offer. status: 'app' (a recommendation of the
-- item was shown in the look-back window before placement at a bid within max(1 gp, 0.2%) of the
-- placed price), 'none' (nothing matching was shown while exposures were being recorded) or
-- 'unknown' (the exposure record does not cover the window). rec_id may outlive its
-- screener_recommendations row, so it has no foreign key.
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
    linked_at INTEGER NOT NULL,
    CHECK ((status = 'app') = (rec_id IS NOT NULL)),
    CHECK (status = 'app' OR (shown_ts IS NULL AND rec_bid IS NULL AND rec_ask IS NULL
                              AND rec_qty IS NULL AND expected_sold_qty IS NULL))
) STRICT;
