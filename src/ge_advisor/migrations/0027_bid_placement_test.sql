-- The bid placement test (engine/placement.py). Additive only; rows from before are NULL.

-- A shown row's test arm and the reference price P its bid was set from (the newest instant-sell
-- average). NULL: the row was not in the test.
ALTER TABLE screener_recommendations ADD COLUMN bid_arm TEXT
    CHECK (bid_arm IS NULL OR bid_arm IN ('plus1', 'join', 'deep'));
ALTER TABLE screener_recommendations ADD COLUMN bid_ref REAL
    CHECK (bid_ref IS NULL OR bid_ref > 0);

-- The same, carried into a buy's link. bid_test: 1 when the buy was placed at exactly the bid of
-- rows of one arm shown in the look-back window (it counts for the test), 0 when it was placed at
-- another price (the owner's own placement, still an app pick) or rows of two arms showed that
-- price, NULL when no linked row had an arm (event_ledger.link_buy).
ALTER TABLE event_offer_links ADD COLUMN bid_arm TEXT
    CHECK (bid_arm IS NULL OR bid_arm IN ('plus1', 'join', 'deep'));
ALTER TABLE event_offer_links ADD COLUMN bid_ref REAL
    CHECK (bid_ref IS NULL OR bid_ref > 0);
ALTER TABLE event_offer_links ADD COLUMN bid_test INTEGER
    CHECK (bid_test IS NULL OR bid_test IN (0, 1));
