CREATE TABLE paper_active (
    mode TEXT NOT NULL,
    item_id INTEGER NOT NULL,
    bid INTEGER NOT NULL,
    ask INTEGER NOT NULL,
    PRIMARY KEY (mode, item_id, bid, ask)
) WITHOUT ROWID, STRICT;

CREATE TABLE paper_outcomes (
    rec_id INTEGER PRIMARY KEY REFERENCES recommendations(id),
    evaluated_at INTEGER NOT NULL,
    buy_qty REAL NOT NULL,
    sell_qty REAL NOT NULL,
    estimated_profit REAL NOT NULL
) STRICT;
