-- Market data from the OSRS Wiki prices API. Timestamps are UTC unix seconds.
-- No BEGIN/COMMIT here: db.migrate wraps each file in its own transaction.

CREATE TABLE items (
    item_id    INTEGER PRIMARY KEY,
    name       TEXT    NOT NULL,
    members    INTEGER NOT NULL CHECK (members IN (0, 1)),
    -- /mapping omits these for some items.
    buy_limit  INTEGER,
    lowalch    INTEGER,
    highalch   INTEGER,
    value      INTEGER,
    updated_at INTEGER NOT NULL
) STRICT;

-- No FK to items: /latest carries ids that /mapping doesn't list.
CREATE TABLE latest (
    item_id    INTEGER PRIMARY KEY,
    high       INTEGER,
    high_time  INTEGER,
    low        INTEGER,
    low_time   INTEGER,
    fetched_at INTEGER NOT NULL
) STRICT;

-- Keyed (ts, item_id): the screener reads "last K buckets for all items" (a ts range) every
-- minute, and retention deletes a ts range. Per-item history goes through the (item_id, ts) index.
CREATE TABLE bucket_5m (
    ts       INTEGER NOT NULL,
    item_id  INTEGER NOT NULL,
    avg_high REAL,
    high_vol INTEGER NOT NULL,
    avg_low  REAL,
    low_vol  INTEGER NOT NULL,
    PRIMARY KEY (ts, item_id)
) STRICT, WITHOUT ROWID;
CREATE INDEX bucket_5m_item_ts ON bucket_5m (item_id, ts);

CREATE TABLE bucket_1h (
    ts       INTEGER NOT NULL,
    item_id  INTEGER NOT NULL,
    avg_high REAL,
    high_vol INTEGER NOT NULL,
    avg_low  REAL,
    low_vol  INTEGER NOT NULL,
    PRIMARY KEY (ts, item_id)
) STRICT, WITHOUT ROWID;
CREATE INDEX bucket_1h_item_ts ON bucket_1h (item_id, ts);

-- An item absent from a bucket means "no trades" only if the bucket was fetched; this log is
-- what tells that apart from "never fetched".
CREATE TABLE fetch_log (
    endpoint    TEXT    NOT NULL CHECK (endpoint IN ('5m', '1h')),
    ts          INTEGER NOT NULL,
    fetched_at  INTEGER NOT NULL,
    http_status INTEGER NOT NULL,
    n_items     INTEGER NOT NULL,
    PRIMARY KEY (endpoint, ts)
) STRICT, WITHOUT ROWID;

CREATE TABLE poll_state (
    endpoint   TEXT PRIMARY KEY,
    last_ok_at INTEGER,
    last_error TEXT,
    etag       TEXT
) STRICT;
