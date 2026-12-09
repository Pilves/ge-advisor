-- Rows changed or added by re-fetches after a bucket was first seen with data, summed over all
-- re-polls. Recon saw a 5m bucket first served with 426 items where its neighbours had ~1,450, so a
-- first copy can be partial; this column is how the quality report shows it.
ALTER TABLE fetch_log ADD COLUMN revised INTEGER NOT NULL DEFAULT 0;
