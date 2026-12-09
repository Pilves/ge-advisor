-- The ML slot (DECISIONS 182): a shown ML pick is a recommendation like any other, marked with
-- the id of the model that chose it, and a buy linked to it carries that id. Additive only; rows
-- from before, and every engine row, are NULL.
ALTER TABLE screener_recommendations ADD COLUMN ml_model TEXT
    CHECK (ml_model IS NULL OR length(ml_model) BETWEEN 1 AND 80);
ALTER TABLE event_offer_links ADD COLUMN ml_model TEXT
    CHECK (ml_model IS NULL OR length(ml_model) BETWEEN 1 AND 80);
