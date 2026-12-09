-- Status corrections never alter fills or the import identity ledger. Every reversal is a new
-- event; the latest event for an offer establishes whether a manual closure is still active.
CREATE TABLE offer_reconciliations (
    id INTEGER PRIMARY KEY,
    offer_id INTEGER NOT NULL REFERENCES offers(id),
    action TEXT NOT NULL CHECK (action IN ('close', 'reopen')),
    recorded_at INTEGER NOT NULL,
    reason TEXT NOT NULL CHECK (length(reason) BETWEEN 1 AND 500),
    filled_qty INTEGER NOT NULL CHECK (filled_qty >= 0),
    last_fill_id INTEGER NOT NULL CHECK (last_fill_id >= 0)
) STRICT;
CREATE INDEX offer_reconciliations_offer ON offer_reconciliations(offer_id, id);
