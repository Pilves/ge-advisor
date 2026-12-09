CREATE TABLE ge_bridge_snapshot (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    saved_at INTEGER NOT NULL,
    checked_at INTEGER NOT NULL,
    data_json TEXT NOT NULL
) STRICT;
