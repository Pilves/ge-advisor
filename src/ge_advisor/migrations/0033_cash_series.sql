-- Cash over time, for the record only (r68 R3): one row per GE Bridge save whose inventory or bank
-- cash differs from the previous row's, so idle-cash time can be measured. Nothing in the app
-- reads it; rows older than 30 days are pruned (ge_bridge.save).

-- ts: the save's saved_at. inventory_cash: coins carried, NULL while logged out or not loaded.
-- bank_cash: coins in the bank as GE Bridge last saw them, NULL when the bank was not loaded.
CREATE TABLE cash_series (
    ts INTEGER PRIMARY KEY CHECK (ts >= 0),
    inventory_cash INTEGER CHECK (inventory_cash IS NULL OR inventory_cash >= 0),
    bank_cash INTEGER CHECK (bank_cash IS NULL OR bank_cash >= 0)
) STRICT;
