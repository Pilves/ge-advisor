-- Shadow scores (DECISIONS 140): two tables fitted offline in ml/ scored next to each shown row,
-- so real outcomes can judge them. Nothing reads them back into a pick, an order, a price or a
-- call. Additive only; rows from before, and rows a table could not score, are NULL.

-- At the row's first showing (never updated, so a score never sees the market after it):
-- shadow_a8 is R22's A8 points table, the expected 6 h profit in integer gp of a one-slot Buy now
-- order; shadow_fill5 the fill LR8's chance that the shown bid gets a first fill within 5 min.
-- Each *_version names the table that produced the score.
ALTER TABLE screener_recommendations ADD COLUMN shadow_a8 INTEGER;
ALTER TABLE screener_recommendations ADD COLUMN shadow_a8_version TEXT
    CHECK ((shadow_a8_version IS NULL) = (shadow_a8 IS NULL));
ALTER TABLE screener_recommendations ADD COLUMN shadow_fill5 REAL
    CHECK (shadow_fill5 IS NULL OR shadow_fill5 BETWEEN 0 AND 1);
ALTER TABLE screener_recommendations ADD COLUMN shadow_fill5_version TEXT
    CHECK ((shadow_fill5_version IS NULL) = (shadow_fill5 IS NULL));

-- The same, carried into a buy's link with the rest of the shown row (event_ledger.link_buy).
ALTER TABLE event_offer_links ADD COLUMN shadow_a8 INTEGER;
ALTER TABLE event_offer_links ADD COLUMN shadow_a8_version TEXT
    CHECK ((shadow_a8_version IS NULL) = (shadow_a8 IS NULL));
ALTER TABLE event_offer_links ADD COLUMN shadow_fill5 REAL
    CHECK (shadow_fill5 IS NULL OR shadow_fill5 BETWEEN 0 AND 1);
ALTER TABLE event_offer_links ADD COLUMN shadow_fill5_version TEXT
    CHECK ((shadow_fill5_version IS NULL) = (shadow_fill5 IS NULL));
