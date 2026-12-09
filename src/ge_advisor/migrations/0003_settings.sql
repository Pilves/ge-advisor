-- Owner-edited values from the Settings page: Params overrides ("params.<field>") and the opening
-- liquid. One JSON scalar per key; a Params field without a row uses its code default.
CREATE TABLE settings (
    key        TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
) STRICT;
