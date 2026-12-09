-- Earlier outcomes were frozen per item, without a shared market snapshot for both baskets.
-- Preserve their values and distinguish their evidence policy from atomic run scoring.
ALTER TABLE paper_runs ADD COLUMN scoring_policy TEXT NOT NULL DEFAULT 'per_item_v1';
