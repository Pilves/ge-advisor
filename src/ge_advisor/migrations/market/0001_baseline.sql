-- Market schema v1, generated from the combined schema at version 28.
-- Apply as a numbered migration inside the runner's transaction.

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
, icon TEXT) STRICT;

CREATE TABLE latest (
    item_id    INTEGER PRIMARY KEY,
    high       INTEGER,
    high_time  INTEGER,
    low        INTEGER,
    low_time   INTEGER,
    fetched_at INTEGER NOT NULL
) STRICT;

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

CREATE TABLE fetch_log (
    endpoint    TEXT    NOT NULL CHECK (endpoint IN ('5m', '1h')),
    ts          INTEGER NOT NULL,
    fetched_at  INTEGER NOT NULL,
    http_status INTEGER NOT NULL,
    n_items     INTEGER NOT NULL, revised INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (endpoint, ts)
) STRICT, WITHOUT ROWID;

CREATE TABLE poll_state (
    endpoint   TEXT PRIMARY KEY,
    last_ok_at INTEGER,
    last_error TEXT,
    etag       TEXT
) STRICT;

PRAGMA user_version = 1;
