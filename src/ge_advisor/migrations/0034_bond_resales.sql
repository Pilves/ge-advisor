-- Apply the same derived-profit correction to combined databases before the account split.
UPDATE event_trips SET profit_gp = NULL WHERE item_id = 13190;
UPDATE event_ledger_state SET version = 6 WHERE version = 5;
