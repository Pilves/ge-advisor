"""Sensitivity of credited volume to the distance from a rounded GE offer."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ml.checkin_exit.execution import BLOCK
from ml.checkin_exit.replay import SPLICE
from ml.roundtrip.market import HOUR, STEP

DENOMINATOR = 100_000
TREATMENTS = {
    "original": ("original", "original", 1),
    "gradual": ("gradual", "gradual", 1),
    "buys": ("gradual", "original", 1),
    "sales": ("original", "gradual", 1),
    "cautious": ("cautious", "cautious", 1),
    "whole": ("whole", "whole", 1),
    "late30": ("gradual", "gradual", 6),
    "late60": ("gradual", "gradual", 12),
}


@dataclass(frozen=True)
class Setting:
    better: int
    buy: int
    sell: int
    treatment: str

    def side(self, buying):
        rule = TREATMENTS[self.treatment]
        return rule[0 if buying else 1], rule[2], self.better, self.buy if buying else self.sell


def weight(rule, delta, better, equal):
    """Integer hundredths of the selected rate in thousandths."""
    if rule not in ("original", "gradual", "whole", "cautious") or not 0 <= equal <= better <= 1000:
        raise ValueError("Check scenario")
    if delta >= 100:
        return better * 100
    if delta <= -100:
        return 0
    if delta < 0:
        return equal * (100 + delta) if rule == "gradual" else 0
    if delta == 0 or rule == "whole":
        return equal * 100
    if rule == "original":
        return better * 100
    return (100 - delta) * equal + delta * better


def supply(events, limit, setting):
    """Retain the original first-fill allowance, remainder and four-hour reset."""
    mode, skip, better, equal = setting
    if limit < 0:
        raise ValueError("Invalid allowance")
    total = used = expires = remainder = 0
    for pos, qty, delta in events:
        if pos < skip:
            continue
        if limit:
            if pos >= expires:
                used = expires = 0
            if used >= limit:
                continue
        available = qty * weight(mode, delta, better, equal)
        units, remainder = divmod(available + remainder, DENOMINATOR)
        if limit and units:
            if not expires:
                expires = pos + 1 + BLOCK
            units = min(units, limit - used)
            used += units
            if used == limit:
                remainder = 0
        total += units
    return total


def prints(market, t, end, item, price, buy):
    """All valid bars within a single tick or better, including unrounded averages."""
    if price == 0:
        return ()
    g = market.five
    first, stop = g.index(t), g.index(end)
    if t % STEP or end % STEP or first < 0 or stop > len(g.seen) or stop <= first:
        raise ValueError("Incomplete market history")
    data = g.bars[first:stop, market.index[item]]
    quote = data["low" if buy else "high"]
    size = data["lv" if buy else "hv"]
    receipt = g.seen[first:stop]
    valid = (
        (receipt > 0)
        & (receipt < t + (np.arange(stop - first) + 1) * STEP + 30)
        & (quote > 0)
        & (size > 0)
    )
    pos = np.flatnonzero(valid)
    cents = np.rint(quote[pos] * 100).astype(np.int64)
    if not np.array_equal(quote[pos], cents / 100):
        raise ValueError("A published mean exceeds two decimal places")
    deltas = (price * 100 - cents) if buy else (cents - price * 100)
    use = deltas > -100
    return tuple(zip(pos[use].tolist(), size[pos[use]].tolist(), deltas[use].tolist(), strict=True))


class Exchange:
    def __init__(self, early, later):
        self.early = early
        self.later = later
        self.capacity = lru_cache(maxsize=60000)(self.capacity)
        self.paths = lru_cache(maxsize=24000)(self.paths)

    def market(self, t):
        return self.early if t < SPLICE else self.later

    def paths(self, t, item, price, buy):
        return prints(self.market(t).market, t, t + 12 * HOUR, item, price, buy)

    def capacity(self, t, item, price, limit, setting):
        return supply(self.paths(t, item, price, bool(limit)), limit, setting)

    def units(self, order, t, setting):
        if order.at + 12 * HOUR != t:
            raise ValueError("Expected fixed twelve-hour intervals")
        price = order.bid if order.buying else order.ask
        limit = order.limit if order.buying else 0
        return min(order.qty, self.capacity(order.at, order.item, price, limit, setting))
