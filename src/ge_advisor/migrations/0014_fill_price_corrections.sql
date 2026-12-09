-- Keep every entered price/provenance change and restoration. Quantities and fill times stay put.
CREATE TABLE fill_price_corrections (
    id INTEGER PRIMARY KEY,
    fill_id INTEGER NOT NULL REFERENCES fills(id),
    action TEXT NOT NULL CHECK (action IN ('correct', 'restore')),
    recorded_at INTEGER NOT NULL,
    reason TEXT NOT NULL CHECK (length(reason) BETWEEN 1 AND 500),
    old_price INTEGER NOT NULL CHECK (old_price > 0),
    old_price_known INTEGER NOT NULL CHECK (old_price_known IN (0, 1)),
    new_price INTEGER NOT NULL CHECK (new_price > 0),
    new_price_known INTEGER NOT NULL CHECK (new_price_known IN (0, 1))
) STRICT;
CREATE INDEX fill_price_corrections_fill ON fill_price_corrections(fill_id, id);
