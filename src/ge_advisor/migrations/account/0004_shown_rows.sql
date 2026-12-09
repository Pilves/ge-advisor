-- Every buy row the page shows is recorded (DECISIONS 189). Additive only; rows and links from
-- before are NULL.

-- shown_json: the row's panel, its position in the engine's order, the free slots, the model's id
-- and score when a published model chose or scored it, and the engine's forecast numbers, as at
-- the row's first showing (never updated).
ALTER TABLE screener_recommendations ADD COLUMN shown_json TEXT
    CHECK (shown_json IS NULL OR json_valid(shown_json));
-- 1: recorded for the record only. The app's own attribution never reads these rows (the
-- snapshot attribution, and event_offer_links' columns from status to bid_test), so what it
-- links, the bid placement test and everything they feed stay as before. NULL: recorded as before.
ALTER TABLE screener_recommendations ADD COLUMN record_only INTEGER
    CHECK (record_only IS NULL OR record_only = 1);

-- The shown row a buy was placed from when every recorded row counts (event_ledger.link_buy's
-- rule), and its record (its shown_json with mode, shown_ts, bid, ask and qty), kept with the link
-- because shown rows are pruned after two days. NULL: nothing matched, or linked before this.
ALTER TABLE event_offer_links ADD COLUMN shown_rec_id INTEGER;
ALTER TABLE event_offer_links ADD COLUMN shown_json TEXT
    CHECK (shown_json IS NULL OR json_valid(shown_json));
