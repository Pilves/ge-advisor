-- Trade log (PLAN §3, §6). Timestamps are UTC unix seconds; money is integer gp.
-- Inventory, cost basis, buy-limit windows, P&L and bankroll are derived in ledger.py, never stored.
-- No BEGIN/COMMIT here: db.migrate wraps each file in its own transaction.

-- What the engine recommended, with the inputs behind it, so calibration can compare it to fills.
CREATE TABLE recommendations (
    id             INTEGER PRIMARY KEY,
    created_at     INTEGER NOT NULL,
    mode           TEXT    NOT NULL,
    item_id        INTEGER NOT NULL,
    bid            INTEGER,
    ask            INTEGER,
    qty            INTEGER,
    ep             REAL,
    numbers_json   TEXT    NOT NULL,
    params_json    TEXT    NOT NULL,
    engine_version TEXT    NOT NULL,
    paper          INTEGER NOT NULL CHECK (paper IN (0, 1))
) STRICT;

-- For imports, price is Flipping Utilities' average fill price: the limit price isn't in its file.
CREATE TABLE offers (
    id           INTEGER PRIMARY KEY,
    item_id      INTEGER NOT NULL,
    side         TEXT    NOT NULL CHECK (side IN ('buy', 'sell')),
    price        INTEGER NOT NULL CHECK (price > 0),
    qty          INTEGER NOT NULL CHECK (qty > 0),
    placed_at    INTEGER NOT NULL,
    mode         TEXT,
    rec_id       INTEGER REFERENCES recommendations (id),
    source       TEXT    NOT NULL CHECK (source IN ('app', 'manual', 'import')),
    ext_uuid     TEXT    UNIQUE,
    closed_at    INTEGER,
    close_reason TEXT    CHECK (close_reason IN ('filled', 'cancelled')),
    note         TEXT,
    CHECK ((closed_at IS NULL) = (close_reason IS NULL))
) STRICT;
CREATE INDEX offers_item_placed ON offers (item_id, placed_at);
CREATE INDEX offers_open ON offers (placed_at) WHERE closed_at IS NULL;

-- price is the offer price for app fills and the plugin's average fill price for imports.
CREATE TABLE fills (
    id        INTEGER PRIMARY KEY,
    offer_id  INTEGER NOT NULL REFERENCES offers (id),
    qty       INTEGER NOT NULL CHECK (qty > 0),
    price     INTEGER NOT NULL CHECK (price > 0),
    filled_at INTEGER NOT NULL
) STRICT;
CREATE INDEX fills_offer ON fills (offer_id);

-- amount is positive for deposit/withdrawal (the kind gives the sign) and signed for adjust.
CREATE TABLE cash_events (
    id     INTEGER PRIMARY KEY,
    ts     INTEGER NOT NULL,
    kind   TEXT    NOT NULL CHECK (kind IN ('opening', 'deposit', 'withdrawal', 'adjust')),
    amount INTEGER NOT NULL
) STRICT;
-- At most one opening balance; ledger.add_cash_event upserts against this index.
CREATE UNIQUE INDEX cash_events_one_opening ON cash_events (kind) WHERE kind = 'opening';
