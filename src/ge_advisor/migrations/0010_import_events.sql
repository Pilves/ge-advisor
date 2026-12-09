-- Event UUIDs change as Flipping Utilities offers progress. Keep every accepted identity so
-- importing an older file cannot create a second copy of an already recorded offer.
CREATE TABLE import_events (
    uuid TEXT PRIMARY KEY,
    offer_id INTEGER NOT NULL REFERENCES offers(id),
    event_at INTEGER NOT NULL,
    observed_at INTEGER,
    placement_ms INTEGER
) STRICT;
CREATE INDEX import_events_offer ON import_events(offer_id);

-- Existing records have no reliable observation time or millisecond placement identity.
INSERT INTO import_events (uuid, offer_id, event_at)
SELECT ext_uuid, id, coalesce(closed_at,
    (SELECT max(filled_at) FROM fills WHERE offer_id = offers.id), placed_at)
FROM offers WHERE source = 'import' AND ext_uuid IS NOT NULL;
