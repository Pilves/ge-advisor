ALTER TABLE ge_bridge_buy_observations
    ADD COLUMN unit_cost INTEGER NOT NULL DEFAULT 0 CHECK (unit_cost >= 0);

UPDATE ge_bridge_buy_observations
SET unit_cost = COALESCE(
    (SELECT CASE WHEN slot.filled > 0 AND slot.spent > 0
        THEN slot.spent / slot.filled +
            CASE WHEN slot.spent % slot.filled >= slot.filled / 2 + slot.filled % 2
                THEN 1 ELSE 0 END
        ELSE NULL END
     FROM ge_bridge_buy_slots AS slot
     WHERE slot.slot = ge_bridge_buy_observations.slot
       AND slot.episode = ge_bridge_buy_observations.episode),
    (SELECT slot.price
     FROM ge_bridge_buy_slots AS slot
     WHERE slot.slot = ge_bridge_buy_observations.slot
       AND slot.episode = ge_bridge_buy_observations.episode),
    0
);
