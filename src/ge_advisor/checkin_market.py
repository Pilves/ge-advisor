"""Read-only public GE charts. Market work may be shared. Account state is never cached."""

import hashlib
import json
import logging
import threading
from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass
from math import ceil

from ge_advisor import db, quality, reference_data
from ge_advisor.engine import checkins as rules
from ge_advisor.engine import visit_rank
from ge_advisor.engine.checkins import HOUR
from ge_advisor.engine.filters import TRADEABLE_BOND
from ge_advisor.ingest import bucket_stale_after_s

log = logging.getLogger(__name__)


class Unavailable(ValueError):
    """No executable plan when evidence is stale or incomplete."""


@dataclass(frozen=True, slots=True)
class Product:
    name: str
    family: int
    limit: int | None
    members: bool
    exempt: bool


@dataclass(frozen=True, slots=True)
class Chart:
    at: int
    last: int
    count: int
    catalogue: int
    items: dict[int, Product]
    menus: tuple[rules.Market, ...]
    asks: dict[int, dict[str, int]]


def catalogue(conn, now):
    rows = conn.execute("SELECT item_id,name,buy_limit,members,updated_at FROM items").fetchall()
    stamp = max((row[4] for row in rows), default=0)
    if not 0 < stamp < now:
        raise Unavailable("The item catalogue has no usable timestamp.")
    limits = {row[0]: row[2] for row in rows}
    keys = {}
    for group in reference_data.load_buy_limit_groups():
        if len({limits.get(item) for item in group.item_ids}) != 1:
            limits.update(dict.fromkeys(group.item_ids))
        keys.update(dict.fromkeys(group.item_ids, -group.group_id))
    exempt = reference_data.load_tax_exempt()
    return stamp, {
        i: Product(name, keys.get(i, i), limits[i], bool(members), i in exempt)
        for i, name, _, members, _ in rows
    }


def receipts(conn, at, now, cfg):
    """Discard suspect or late publications before the chart reaches the strategy."""
    start = at - HOUR * rules.HISTORY
    if start < cfg.model_epoch:
        raise Unavailable("Seventeen days of exchange history are required.")
    rows = conn.execute(
        "SELECT ts,fetched_at,n_items FROM fetch_log WHERE endpoint='1h' AND n_items>0 "
        "AND http_status=200 AND ts>=? AND ts<? AND fetched_at<? ORDER BY ts",
        (start - 2 * quality.TRAILING_N * HOUR, at, now),
    )
    seen = {}
    for t, when, n in rows:
        if t % HOUR or when < t + HOUR:
            continue
        past = [
            (u, seen[u][1])
            for u in range(t - 2 * quality.TRAILING_N * HOUR, t, HOUR)
            if u in seen and seen[u][0] <= when
        ]
        if t not in quality.flag_suspects([*past, (t, n)], cfg.suspect_share):
            seen[t] = (when, n)
    known = {t: v for t, v in seen.items() if t >= start}
    if (
        len(known) < rules.HISTORY * 0.8
        or now - max(known) > bucket_stale_after_s("1h", cfg)
        or sum(t >= at - 24 * HOUR for t in known) < 20
    ):
        raise Unavailable("Hourly market history is incomplete or out of date.")
    return known


def chart_rows(conn, at, known, items, recipes):
    """Scan only this bounded time range in the primary key's sequential order.

    The newest day also contains every possible sale price. Avoid keeping older rows
    for inactive items that cannot pass the entry screen.
    """
    start = at - rules.HISTORY * HOUR
    reader = conn.cursor()
    reader.row_factory = None
    data = {}
    recent = at - 24 * HOUR
    query = (
        "SELECT ts,item_id,avg_low,low_vol,avg_high,high_vol FROM bucket_1h WHERE ts>=? AND ts<?"
    )
    for t, key, low, lv, high, hv in reader.execute(query, (recent, at)):
        if t not in known:
            continue
        if key not in data:
            data[key] = [rules.EMPTY] * rules.HISTORY
        data[key][(t - start) // HOUR] = rules.Bar(
            int(low or 0), ceil(low or 0), lv, int(high or 0), hv
        )
    eligible = {}
    asks = {}
    for key, values in data.items():
        product = items.get(key)
        if not product or key == TRADEABLE_BOND:
            continue
        prices = {r: rules.prices(values[-24:], product.exempt, r) for r in recipes}
        # Even rejected entries need a sale quote if they are already held.
        asks[key] = {recipe: ask for recipe, (_, ask) in prices.items()}
        if not product.limit or sum(bool(r.low and r.high) for r in values[-6:]) < 3:
            continue
        if any(
            bid > 0 and rules.unit_profit(bid, ask, product.exempt) > 0 and 10 * ask <= 16 * bid
            for bid, ask in prices.values()
        ):
            eligible[key] = values
    # Unary + keeps the scan in timestamp order. Probing the secondary item index
    # separately for hundreds of thousands of rows costs more than a sequential scan.
    if eligible:
        filtered = query + " AND +item_id IN (SELECT value FROM json_each(?))"
        args = (start, recent, json.dumps(list(eligible)))
        for t, key, low, lv, high, hv in reader.execute(filtered, args):
            if t in known:
                eligible[key][(t - start) // HOUR] = rules.Bar(
                    int(low or 0), ceil(low or 0), lv, int(high or 0), hv
                )
    return eligible, asks


def load_chart(conn, at, now, cfg, buy, sell, recipes, known=None):
    known = receipts(conn, at, now, cfg) if known is None else known
    stamp, items = catalogue(conn, now)
    data, asks = chart_rows(conn, at, known, items, recipes)
    out = []
    for key in sorted(data):
        item = items[key]
        out.extend(
            rules.screen(key, item.family, item.limit, item.exempt, data[key], buy, sell, recipes)
        )
    return Chart(at, max(known), len(known), stamp, items, tuple(out), asks)


class Charts:
    """Bounded cache keyed only by public receipts, catalogue and visit intervals."""

    def __init__(self):
        self._data = OrderedDict()
        self._lock = threading.Lock()

    def get(self, cfg, now, buy, sell, recipes):
        at = now // HOUR * HOUR
        with self._lock, closing(db.market_connection(cfg, readonly=True)) as conn:
            conn.execute("BEGIN")
            known = receipts(conn, at, now, cfg)
            stamp = conn.execute("SELECT max(updated_at) FROM items").fetchone()[0]
            key = (cfg.db_path, at, buy, sell, tuple(recipes), stamp, tuple(known.items()))
            if key not in self._data:
                value = load_chart(conn, at, now, cfg, buy, sell, recipes, known)
                self._data[key] = value
                if len(self._data) > 4:
                    self._data.popitem(last=False)
            self._data.move_to_end(key)
            return self._data[key]


def weights(folder, checksum, now):
    """Only serve the tested, pinned, non-executable market-only file."""
    if folder is None:
        return None
    try:
        path = folder / (checksum + ".json")
        if path.stat().st_size > 2_000_000:
            raise ValueError("Check-in weights are too large")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError("Check-in weight digest changed")
        model = json.loads(data)
        visit_rank.validate(model)
        if now < model["fit"]["cutoff"]:
            raise ValueError("Model training cutoff is in the future")
        return model
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as exc:
        log.warning("Check-in model unavailable (%s)", type(exc).__name__)
        return None
