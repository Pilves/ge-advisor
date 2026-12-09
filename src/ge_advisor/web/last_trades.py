"""The last instant-sell and instant-buy price of the items on Flip's rows, with when each traded.

They are the wiki's /latest `low` (someone sold at once) and `high` (someone bought at once) as
ingest stored them. The read opens the shared market file alone, never an account's store, so a
page can ask for any item without reaching anyone's data. Sections render them when served (not
when computed), and GET /flip/prices answers the same rows for the ids a page shows, so the page
can update the numbers in place when a newer poll lands (static/last-trades.js).
"""

import json
import re
from contextlib import closing

from ge_advisor import db
from ge_advisor.config import Config
from ge_advisor.market import PRICE_MAX_AGE_S

MAX_IDS = 200  # more item rows than a Flip page shows; bounds the query string
OLD_S = PRICE_MAX_AGE_S  # a side older than this looks old, as on the Market page


def parse_ids(text: str) -> list[int]:
    """Item ids from "1,2,3". Raises ValueError for anything else or more than MAX_IDS."""
    parts = text.split(",") if text else []
    if len(parts) > MAX_IDS or not all(re.fullmatch("[0-9]{1,10}", p) for p in parts):
        raise ValueError(f"ids must be up to {MAX_IDS} comma-separated item ids")
    ids = [int(p) for p in parts]
    if not all(0 < i <= 2**31 - 1 for i in ids):
        raise ValueError("ids must be item ids")
    return ids


def read(cfg: Config, item_ids) -> dict[int, dict]:
    """item id -> {"low", "low_time", "high", "high_time"} for the ids that /latest has. A side
    without both a price and a time is None in both."""
    ids = sorted({int(i) for i in item_ids})
    if not ids:
        return {}
    with closing(db.market_connection(cfg, readonly=True)) as conn:
        rows = conn.execute(
            "SELECT item_id, low, low_time, high, high_time FROM latest"
            " WHERE item_id IN (SELECT value FROM json_each(?))",
            (json.dumps(ids),),
        ).fetchall()
    out = {}
    for item_id, low, low_time, high, high_time in rows:
        if low is None or low_time is None:
            low = low_time = None
        if high is None or high_time is None:
            high = high_time = None
        out[item_id] = {"low": low, "low_time": low_time, "high": high, "high_time": high_time}
    return out


class Reader:
    """The templates' `last_trades(ids)`, bound to one app's market file."""

    old_s = OLD_S

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg

    def __call__(self, item_ids) -> dict[int, dict]:
        return read(self._cfg, item_ids)
