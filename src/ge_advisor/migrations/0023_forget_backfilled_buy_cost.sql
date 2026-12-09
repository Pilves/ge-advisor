-- 0021 backfilled unit_cost by joining ge_bridge_buy_slots on (slot, episode). That table holds
-- only each slot's current offer, and episode is not an offer identity, so older observations
-- received the price of whatever later occupied the slot, often a sell of another item. Backfilled
-- and correctly recorded rows cannot be told apart, and the table is a 24-hour memory, so every
-- existing cost becomes 0, which readers treat as unknown.
UPDATE ge_bridge_buy_observations SET unit_cost = 0;
