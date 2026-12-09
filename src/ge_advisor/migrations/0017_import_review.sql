-- Only normalized, validated blocked events are retained; never the source account file.
CREATE TABLE import_review_records (
    id INTEGER PRIMARY KEY,
    fingerprint TEXT NOT NULL UNIQUE CHECK (length(fingerprint) = 64),
    uuid TEXT NOT NULL CHECK (length(uuid) BETWEEN 1 AND 256),
    item_id INTEGER NOT NULL CHECK (item_id > 0),
    side TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
    price INTEGER NOT NULL CHECK (price > 0),
    qty INTEGER NOT NULL CHECK (qty > 0),
    filled INTEGER NOT NULL CHECK (filled > 0 AND filled <= qty),
    placed_at INTEGER NOT NULL,
    placement_known INTEGER NOT NULL CHECK (placement_known IN (0, 1)),
    placement_ms INTEGER,
    event_at INTEGER NOT NULL,
    close_reason TEXT CHECK (close_reason IN ('filled', 'cancelled')),
    offer_id INTEGER REFERENCES offers(id),
    reason TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('pending', 'resolved')),
    first_seen INTEGER NOT NULL,
    last_seen INTEGER NOT NULL,
    seen_count INTEGER NOT NULL DEFAULT 1,
    revision INTEGER NOT NULL DEFAULT 1
) STRICT;
CREATE INDEX import_review_pending ON import_review_records(state, id);

-- Repeated identical uploads coalesce; every explicit retry and resolution is audited.
CREATE TABLE import_review_events (
    id INTEGER PRIMARY KEY,
    review_id INTEGER NOT NULL REFERENCES import_review_records(id),
    recorded_at INTEGER NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('blocked', 'retry', 'accepted')),
    outcome TEXT NOT NULL CHECK (outcome IN ('blocked', 'created', 'updated', 'unchanged')),
    reason TEXT NOT NULL,
    offer_id INTEGER REFERENCES offers(id),
    revision INTEGER NOT NULL
) STRICT;
CREATE INDEX import_review_history ON import_review_events(review_id, id);
