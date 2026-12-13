"""Optional adapter for the independent, archived engine-lab account simulator.

Its orders can reprice and its inventory can remain on sale beyond two hours. Put the
pinned research tree on PYTHONPATH after this checkout. Only this diagnostic needs it.
"""

import json
from collections import Counter
from functools import partial
from pathlib import Path

from ge_advisor import settings
from ml.roundtrip.market import HOUR, STEP, digest
from ml.roundtrip.quotes import STALE, _buckets
from ml.roundtrip.selection import family
from ml.roundtrip.wallet import EXEMPT, Accounting, mark_price
from ml.selloff_execution import Bar, Side

REVISION = "d5fdfd1cc3d430eb507c93986e5e7cd13b317d84"
PINS = {
    "live.py": "f60a2b40c32aed5485714b8ac01d30f1cc27a16065e8a435c44a21b31aa56aa2",
    "g0b.json": "472131f7cad812351eb998c0d700100d1e4a65271b440e6288591189435dc73f",
    "patience.json": "7af33689ba901c12a4b17a96c4ae6bae6cde8937ce476e78b60efbde8ae3f58b",
    "his_selling.json": "7e1919fa622b9df5f17d0e1713c84a531afde774d12c05b7e2f52385af092c13",
}


def wrapper(market, stop):
    try:
        from research.engine_lab import live
    except ImportError as error:
        raise ValueError(f"Add the engine lab at {REVISION} to PYTHONPATH") from error
    root = Path(live.__file__).parent
    if any(digest(root / path) != checksum for path, checksum in PINS.items()):
        raise ValueError(f"Use the unmodified engine lab at {REVISION}")
    tables = {p: json.loads((root / p).read_bytes()) for p in PINS if p.endswith(".json")}
    return partial(Managed, live=live, tables=tables, bars=Bars(market, live), stop=stop)


class Bars:
    """Match the lab's missing-bar deadline. Later receipts cannot provide retroactive fills."""

    def __init__(self, market, live):
        self.market = market
        self.known = {
            market.start + i * STEP: int(t)
            for i, t in enumerate(market.five.seen)
            if 0 < t < market.start + (i + 2) * STEP + live.LAG
        }
        self.history = live.history_reader(self, self.known)
        self.arrived = live.known_at(self.known)

    def get(self, item, ts):
        if ts not in self.known:
            return None
        grid = self.market.five
        low, lv, high, hv = grid.bars[grid.index(ts), self.market.index[item]].item()
        return Bar(Side(low, lv) if lv else None, Side(high, hv) if hv else None)

    def recent(self, ts, window, count=None):
        grid = self.market.five
        pos = grid.known(ts, window)
        if count:
            pos = pos[-count:]
        times = (self.market.start + pos * STEP).tolist()

        def read(item):
            return _buckets(times, grid.bars[pos, self.market.index[item]])

        return read, (not times or ts - times[-1] > STALE)


class Managed(Accounting):
    def __init__(self, capital, slots, capture, *, live, tables, bars, stop):
        self.params = settings.load_params("session")
        if capture == "g0b":
            weights = tables["g0b.json"]
            buy, sell = weights["buy"], weights["sell"]
            patience, haircut = tables["patience.json"], tables["his_selling.json"]
        elif capture in ("0.5", "1.0"):
            buy = sell = float(capture)
            patience = haircut = None
        else:
            raise ValueError("Unknown managed execution")
        self.account = live.Account(capital, slots, buy, sell, "engine", patience, haircut)
        self.bars, self.stop = bars, stop
        self.grid = True
        self.capital, self.slots = capital, slots
        self.peak, self.drawdown = capital, 0
        self.gain, self.count = Counter(), Counter()
        self.processed = self.occupied = 0

    @property
    def cash(self):
        return self.account.cash

    @property
    def free(self):
        if not (self.account.freed or self.grid):
            return 0
        return self.slots - len(self.account.open)

    @property
    def positions(self):
        return {family(t.item_id) for t in self.account.open.values()}

    @property
    def used(self):
        counted = Counter()
        for _, _, item, qty, *_ in self.account.debits:
            counted[family(item)] += qty
        return counted

    def place(self, ts, orders):
        rows = [
            dict(
                ts=ts,
                item_id=o.item_id,
                bid=o.bid,
                ask=o.ask,
                qty=o.qty,
                limit_remaining=o.remaining,
                family=("group", -o.family) if o.family < 0 else ("item", o.family),
            )
            for o in orders
        ]
        self.account.place(ts, rows, EXEMPT, self.bars.history)

    def advance(self, market, ts, *, final=False):
        self.occupied += len(self.account.open) * STEP
        self.grid = ts % 1800 == 30
        self.account.settle(ts, self.bars, self.bars.arrived)
        if final or ts >= self.stop:
            return
        recent, stale = self.bars.recent(ts, 6 * HOUR, self.params.k_recent)

        def since(item, start):
            read, _ = self.bars.recent(ts, ts - start)
            return read(item)

        self.account.manage(ts, recent, since, self.bars.history, stale, self.params)

    def holdings(self):
        return self.account.holdings()

    def equity(self, market, ts):
        a = self.account
        for t in a.closed[self.processed :]:
            self.gain[t.item_id] += t.proceeds - t.spent
        self.processed = len(a.closed)
        gain = self.gain.copy()
        prices = {i: mark_price(market, ts, i) for i in self.holdings()}
        value = a.value(prices)
        for t in a.open.values():
            gain[t.item_id] += (
                t.proceeds - t.spent + min(t.held_cost, t.held * prices.get(t.item_id, 0))
            )
        return self.balance(
            gain,
            value["reserved_gp"],
            value["held_cost_gp"],
            value["primary_gp"] - self.cash - value["reserved_gp"],
        )

    def result(self, daily):
        orders = [*self.account.closed, *self.account.open.values()]
        self.count.update(
            bids=len(orders),
            filled_bids=sum(t.bought > 0 for t in orders),
            raised=sum(t.raises > 0 for t in orders),
            bought_gp=sum(t.spent for t in orders),
        )
        return super().result(daily)
