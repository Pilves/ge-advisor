CREATE TABLE watchlist (
    item_id INTEGER PRIMARY KEY REFERENCES items(item_id),
    target_margin INTEGER CHECK (target_margin > 0),
    created_at INTEGER NOT NULL
) STRICT;
