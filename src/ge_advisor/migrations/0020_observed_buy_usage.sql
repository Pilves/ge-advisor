-- These are observed slot counters, not reconstructed trades or cash movements.
CREATE TABLE ge_bridge_buy_slots (
    slot INTEGER PRIMARY KEY CHECK (slot BETWEEN 0 AND 7),
    episode INTEGER NOT NULL CHECK (episode >= 0),
    state TEXT NOT NULL CHECK (state IN (
        'EMPTY', 'BUYING', 'BOUGHT', 'SELLING', 'SOLD', 'CANCELLED_BUY', 'CANCELLED_SELL'
    )),
    item_id INTEGER NOT NULL CHECK (item_id >= 0),
    price INTEGER NOT NULL CHECK (price >= 0),
    qty INTEGER NOT NULL CHECK (qty >= 0),
    filled INTEGER NOT NULL CHECK (filled BETWEEN 0 AND qty),
    spent INTEGER NOT NULL CHECK (spent >= 0),
    source_at INTEGER NOT NULL CHECK (source_at >= 0),
    detected_at INTEGER NOT NULL CHECK (detected_at >= 0)
) STRICT;

CREATE TABLE ge_bridge_buy_observations (
    id INTEGER PRIMARY KEY,
    slot INTEGER NOT NULL CHECK (slot BETWEEN 0 AND 7),
    episode INTEGER NOT NULL CHECK (episode >= 1),
    item_id INTEGER NOT NULL CHECK (item_id > 0),
    qty INTEGER NOT NULL CHECK (qty > 0),
    source_at INTEGER NOT NULL CHECK (source_at >= 0),
    detected_at INTEGER NOT NULL CHECK (detected_at >= 0),
    expires_at INTEGER NOT NULL CHECK (expires_at > source_at AND expires_at > detected_at),
    basis TEXT NOT NULL CHECK (basis IN (
        'first_observation', 'fill_increase', 'new_offer', 'uncertain_baseline'
    )),
    UNIQUE (slot, source_at)
) STRICT;
CREATE INDEX ge_bridge_buy_observations_expiry ON ge_bridge_buy_observations(expires_at);

-- Keep already accepted positive evidence visible immediately after upgrade. Snapshot times
-- are existing source/server observations; migration execution does not restart the cooldown.
INSERT INTO ge_bridge_buy_slots
    (slot, episode, state, item_id, price, qty, filled, spent, source_at, detected_at)
SELECT
    json_extract(s.value, '$.slot'),
    CASE WHEN json_extract(s.value, '$.state') IN ('BUYING', 'BOUGHT', 'CANCELLED_BUY')
        THEN 1 ELSE 0 END,
    json_extract(s.value, '$.state'), json_extract(s.value, '$.item_id'),
    json_extract(s.value, '$.price'), json_extract(s.value, '$.qty'),
    json_extract(s.value, '$.filled'), json_extract(s.value, '$.spent'),
    g.saved_at, g.checked_at
FROM ge_bridge_snapshot g, json_each(g.data_json, '$.slots') s
WHERE json_extract(g.data_json, '$.logged_in') = 1
    AND json_extract(g.data_json, '$.ge_loaded') = 1
    AND json_extract(s.value, '$.seen') = 1;

INSERT INTO ge_bridge_buy_observations
    (slot, episode, item_id, qty, source_at, detected_at, expires_at, basis)
SELECT slot, episode, item_id, filled, source_at, detected_at,
    max(source_at, detected_at) + 14400, 'first_observation'
FROM ge_bridge_buy_slots
WHERE state IN ('BUYING', 'BOUGHT', 'CANCELLED_BUY') AND filled > 0;
