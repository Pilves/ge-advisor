CREATE TABLE fu_snapshot (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    saved_at INTEGER NOT NULL,
    checked_at INTEGER NOT NULL,
    slots_json TEXT NOT NULL
) STRICT;
