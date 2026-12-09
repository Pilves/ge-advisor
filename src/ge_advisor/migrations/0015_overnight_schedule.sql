-- v3 Overnight decisions freeze both entry and the later play-session exit.
-- Nullable fields preserve the timing and outcomes of earlier protocols.
ALTER TABLE paper_runs ADD COLUMN buy_end_at INTEGER;
ALTER TABLE paper_runs ADD COLUMN sell_start_at INTEGER;
ALTER TABLE paper_runs ADD COLUMN sell_end_at INTEGER;
ALTER TABLE paper_runs ADD COLUMN schedule_tz TEXT;
