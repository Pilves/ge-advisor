-- One immutable sample per recorded exposure. Existing rows have no per-exposure forecast.
ALTER TABLE recommendation_exposures ADD COLUMN forecast_json TEXT
    CHECK (forecast_json IS NULL OR json_valid(forecast_json));
-- Preserve the selected attribution sample after its source exposure expires.
ALTER TABLE event_offer_links ADD COLUMN forecast_json TEXT
    CHECK (forecast_json IS NULL OR json_valid(forecast_json));
