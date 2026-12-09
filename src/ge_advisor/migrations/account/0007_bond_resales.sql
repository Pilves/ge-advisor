-- A GE-bought bond must be converted before resale. Bridge records its GE fills but
-- does not observe the conversion charge. Preserve gross proceeds, tax and purchase cost.
-- Snapshot fill pairs are immutable. Readers disregard their historical bond profit estimates.
UPDATE event_trips SET profit_gp = NULL WHERE item_id = 13190;
-- These profit cells are the only difference between folds 5 and 6. Open lots,
-- attribution and the event cursor already have the correct state.
UPDATE event_ledger_state SET version = 6 WHERE version = 5;
