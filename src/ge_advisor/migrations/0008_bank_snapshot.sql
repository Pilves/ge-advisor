CREATE TABLE bank_snapshot (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    saved_at INTEGER NOT NULL,
    checked_at INTEGER NOT NULL,
    items_json TEXT NOT NULL
) STRICT;
