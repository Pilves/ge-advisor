-- The wiki's image file name for each item, from /mapping, for the item pictures on the pages.
ALTER TABLE items ADD COLUMN icon TEXT;
-- /mapping is fetched conditionally; forget its ETag so the next poll returns the full list and
-- fills the new column instead of answering "unchanged".
UPDATE poll_state SET etag = NULL WHERE endpoint = 'mapping';
