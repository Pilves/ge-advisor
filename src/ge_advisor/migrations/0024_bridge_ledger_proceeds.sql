-- GE Bridge ledger corrections. The lifecycle tables may already hold real offers when this runs,
-- so every existing row is kept; immutable fill events and pairs are only extended.

-- Each slot's last usable observation (logged in, GE loaded, seen, and priced when occupied). A
-- logged-out or priceless snapshot in between must not erase the evidence that a slot was empty
-- or held another offer, which bounds when its next offer opened. Seeded from the buy-limit
-- tracker's per-slot state, which records the same observations.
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
INSERT INTO offer_slot_observations
    (slot_index, state, item_id, price, qty, filled, spent, observed_ts)
SELECT slot, state, item_id, price, qty, filled, spent, source_at
FROM ge_bridge_buy_slots
WHERE state = 'EMPTY' OR price > 0;

-- From now on a sell fill event's spent_delta is the gross proceeds (before tax) of that delta:
-- GE Bridge's cumulative `spent` is gp paid for buys and gp received for sells. spend_known = 1
-- only when the amount is consistent with the limit price. Sell events written earlier recorded
-- (0, 0), unknown, and stay so.
-- Pairs gain the sale's gross and tax for the paired units and the realised profit. Earlier pairs
-- keep NULL: their proceeds were never recorded.
ALTER TABLE offer_fill_pairs
    ADD COLUMN sell_gross_gp INTEGER CHECK (sell_gross_gp IS NULL OR sell_gross_gp >= 0);
ALTER TABLE offer_fill_pairs
    ADD COLUMN sell_tax_gp INTEGER CHECK (sell_tax_gp IS NULL OR sell_tax_gp >= 0);
ALTER TABLE offer_fill_pairs
    ADD COLUMN realised_profit_gp INTEGER CHECK (
        realised_profit_gp IS NULL
        OR realised_profit_gp = sell_gross_gp - sell_tax_gp - buy_cost_gp
    );
CREATE INDEX offer_fill_pairs_sell ON offer_fill_pairs(sell_event_id);

-- The item's liquidity band (1 thin, 2 mid, 3 deep hourly volume) when the offer was first seen,
-- for calibration by band at the time. Existing rows stay NULL (current band): their
-- recommendation tiers were quartile ranks, a different scale.
ALTER TABLE offer_lifecycles
    ADD COLUMN liquidity_tier INTEGER CHECK (liquidity_tier IS NULL OR liquidity_tier BETWEEN 1 AND 4);

-- Items the owner keeps rather than sells (gear, supplies, banked stock) leave the "to sell" list
-- while the quantity shown when dismissing stays the same.
CREATE TABLE holding_dismissals (
    item_id INTEGER PRIMARY KEY CHECK (item_id > 0),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    dismissed_at INTEGER NOT NULL CHECK (dismissed_at >= 0)
) STRICT;
