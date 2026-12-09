-- Every sell call the page shows is recorded, for the record only (r68 R1), so the owner's asks
-- can be compared with the advice. Nothing in the app reads it but its pruning (shown_sells.py).

-- One row per piece of advice while it stays the same: a new row when a row's price, quantity,
-- verdict or action changes. panel: 'sell' (Sell & offers), 'night' (Done for today), 'morning'
-- (Start of day) or 'bank'; slot: the GE slot for slot rows, else NULL. price: the sell price the
-- step says to type; action: 'list', 'reprice', 'cut' or 'keep' (leave the offer at its price).
-- record_json: the row's other numbers as at its first showing (never updated).
CREATE TABLE shown_sells (
    id INTEGER PRIMARY KEY,
    panel TEXT NOT NULL CHECK (panel IN ('sell', 'night', 'morning', 'bank')),
    slot INTEGER CHECK (slot IS NULL OR slot BETWEEN 0 AND 7),
    item_id INTEGER NOT NULL CHECK (item_id > 0),
    price INTEGER NOT NULL CHECK (price > 0),
    qty INTEGER NOT NULL CHECK (qty > 0),
    verdict TEXT,
    action TEXT NOT NULL CHECK (action IN ('list', 'reprice', 'cut', 'keep')),
    record_json TEXT NOT NULL CHECK (json_valid(record_json)),
    first_ts INTEGER NOT NULL CHECK (first_ts >= 0),
    last_ts INTEGER NOT NULL CHECK (last_ts >= first_ts)
) STRICT;

CREATE INDEX shown_sells_row ON shown_sells(panel, item_id, slot, id);
CREATE INDEX shown_sells_last ON shown_sells(last_ts);
