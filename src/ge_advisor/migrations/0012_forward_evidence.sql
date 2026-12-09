-- Forward decisions are recorded before their outcome window, including idle decisions.
-- Comparisons share a decision, available cash, slots, eligible universe and lot sizes.
CREATE TABLE paper_runs (
    id INTEGER PRIMARY KEY,
    created_at INTEGER NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('session', 'overnight')),
    horizon_h REAL NOT NULL CHECK (horizon_h > 0),
    capital_budget INTEGER NOT NULL,
    free_slots INTEGER NOT NULL,
    engine_version TEXT NOT NULL,
    protocol TEXT NOT NULL,
    UNIQUE (mode, created_at)
) STRICT;

CREATE TABLE paper_run_items (
    run_id INTEGER NOT NULL REFERENCES paper_runs(id),
    strategy TEXT NOT NULL CHECK (strategy IN ('model', 'margin')),
    rec_id INTEGER NOT NULL REFERENCES recommendations(id),
    PRIMARY KEY (run_id, strategy, rec_id)
) STRICT, WITHOUT ROWID;

CREATE INDEX paper_run_items_rec ON paper_run_items(rec_id);

CREATE TABLE paper_scenarios (
    rec_id INTEGER NOT NULL REFERENCES recommendations(id),
    scenario TEXT NOT NULL CHECK (scenario IN ('base', 'half_capture')),
    capture REAL NOT NULL,
    evaluated_at INTEGER NOT NULL,
    buy_qty REAL NOT NULL,
    sell_qty REAL NOT NULL,
    sold_profit REAL NOT NULL,
    unsold_cost REAL NOT NULL,
    exit_price INTEGER,
    marked_profit REAL,
    PRIMARY KEY (rec_id, scenario)
) STRICT, WITHOUT ROWID;
