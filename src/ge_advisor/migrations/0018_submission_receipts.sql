-- An action token identifies one rendered logging form, never a trade inferred from its content.
-- The receipt commits with the trade so a retry after a lost response cannot append it again.
CREATE TABLE submission_receipts (
    token TEXT PRIMARY KEY NOT NULL
        CHECK (length(token) = 32 AND token NOT GLOB '*[^0-9a-f]*'),
    action TEXT NOT NULL
        CHECK (action IN ('offer_place', 'offer_manual', 'offer_fill', 'offer_fill_all')),
    payload_hash TEXT NOT NULL CHECK (length(payload_hash) = 64),
    result_json TEXT NOT NULL CHECK (json_valid(result_json) AND json_type(result_json) = 'object'),
    created_at INTEGER NOT NULL CHECK (created_at >= 0)
) STRICT;
