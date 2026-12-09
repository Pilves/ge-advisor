"""Item pictures: the OSRS Wiki's image for an item, loaded by the visitor's browser.

The file name comes from /mapping (`items.icon`); the app itself never fetches an image.
"""

import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote

from ge_advisor import db
from ge_advisor.config import Config

WIKI_IMAGES = "https://oldschool.runescape.wiki/images/"
# /mapping changes with game updates; an hour-old picture list is fine.
_TTL_S = 3600


def url(icon: str | None) -> str | None:
    """'Abyssal dagger (p++).png' -> the wiki's URL for it; None when the item has no picture."""
    if not icon:
        return None
    return WIKI_IMAGES + quote(icon.replace(" ", "_"), safe="")


class Icons:
    """item id -> picture URL, read from the database at most once an hour."""

    def __init__(self, cfg: Config | str | Path) -> None:
        self._cfg = cfg if isinstance(cfg, Config) else Config(db_path=Path(cfg))
        self._lock = threading.Lock()
        self._loaded_at = float("-inf")
        self._urls: dict[int, str] = {}

    def __call__(self, item_id: int | None) -> str | None:
        return self.lookup()(item_id) if item_id is not None else None

    def lookup(self) -> Callable[[int], str | None]:
        """Capture one mapping for a whole page, including an empty mapping before ingest."""
        if time.monotonic() - self._loaded_at > _TTL_S:
            self._load()
        return self._urls.get

    def _load(self) -> None:
        with self._lock:
            if time.monotonic() - self._loaded_at <= _TTL_S:
                return
            # Its own short read-only connection: this runs on whichever request thread asks.
            urls: dict[int, str] = {}
            try:
                conn = db.market_connection(self._cfg, readonly=True)
                try:
                    rows = conn.execute("SELECT item_id, icon FROM items WHERE icon IS NOT NULL")
                    urls = {item_id: url(icon) for item_id, icon in rows}
                finally:
                    conn.close()
            except sqlite3.Error:
                pass  # no database or no column yet: pages render without pictures
            # An empty list (before the first /mapping after the upgrade) is retried on the next
            # request rather than kept for an hour.
            self._urls = urls
            self._loaded_at = time.monotonic() if urls else float("-inf")
