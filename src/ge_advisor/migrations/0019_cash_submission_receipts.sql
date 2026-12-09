-- Expand the action domain without changing any saved trade receipt or replay identity.
-- The migration runner wraps this rebuild and its version update in one transaction.
CREATE TABLE submission_receipts_next (
    token TEXT PRIMARY KEY NOT NULL
        CHECK (length(token) = 32 AND token NOT GLOB '*[^0-9a-f]*'),
    action TEXT NOT NULL CHECK (action IN (
        'offer_place', 'offer_manual', 'offer_fill', 'offer_fill_all',
        'cash_transfer', 'opening_balance'
    )),
    payload_hash TEXT NOT NULL CHECK (length(payload_hash) = 64),
    result_json TEXT NOT NULL CHECK (json_valid(result_json) AND json_type(result_json) = 'object'),
    created_at INTEGER NOT NULL CHECK (created_at >= 0)
) STRICT;

INSERT INTO submission_receipts_next (token, action, payload_hash, result_json, created_at)
    SELECT token, action, payload_hash, result_json, created_at FROM submission_receipts;
DROP TABLE submission_receipts;
ALTER TABLE submission_receipts_next RENAME TO submission_receipts;
