"""Settlement input for decisions made manually at the start of a visit."""

from functools import lru_cache
from math import ceil

import numpy as np

from ge_advisor.engine import checkins as rules
from ml.checkin_study.charts import BOND, OFFSET
from ml.roundtrip.market import DAY, HOUR, STEP
from ml.roundtrip.wallet import mark_price

CAPTURES = (2, 10, 20)
SETTINGS = ((2, False), (10, False), (20, False), (10, True))


def eligible(grid, start, stop):
    """The completed interval at the next visit can settle the old offer.

    Each new offer starts after one five-minute posting interval. No bar is
    consumed by a buy and a sale in the same visit.
    """
    first = grid.index(start) + 1
    end = grid.index(stop)
    if start % HOUR or stop % HOUR or first < 1 or end > len(grid.seen) or end <= first:
        raise ValueError("Check scheduled full-hour visits")
    receipts = grid.seen[first:end]
    mask = (receipts > 0) & (receipts < grid.start + (np.arange(first, end) + 1) * STEP + 30)
    return slice(first, end), mask


class Tape:
    def __init__(self, market):
        self.market = market
        self.prices = lru_cache(maxsize=16384)(self.prices)
        self.mark = lru_cache(maxsize=64000)(self.mark)
        self.bond = lru_cache(maxsize=256)(self.bond)
        self.slice = lru_cache(maxsize=256)(self.slice)
        self.volume = lru_cache(maxsize=65536)(self.volume)

    def prices(self, t, item):
        g = self.market.hour
        j = self.market.index[item]
        end = g.index(t)
        if t % HOUR or end < 24 or end > len(g.seen):
            raise ValueError("Invalid repricing clock")
        seen = g.seen[end - 24 : end]
        good = (seen > 0) & (seen < t + OFFSET)
        if not good[-3:].any() or good.sum() < 20:
            return {}
        rows = [
            rules.Bar(int(low), ceil(low), int(lv), int(high), int(hv)) if ok else rules.EMPTY
            for (low, lv, high, hv), ok in zip(
                g.bars[end - 24 : end, j].tolist(), good, strict=True
            )
        ]
        from ml.roundtrip.wallet import EXEMPT

        return {k: rules.prices(rows, item in EXEMPT, k)[1] for k in rules.RECIPES}

    def mark(self, t, item):
        return mark_price(self.market, t + OFFSET, item)

    def bond(self, t):
        """Latest high rounded up and a full-day volume-weighted reference."""
        g = self.market.five
        i = g.known(t + OFFSET, DAY + OFFSET)
        rows = g.bars[i, self.market.index[BOND]]
        good = (rows["high"] > 0) & (rows["hv"] > 0)
        if not good.any() or t - (g.start + int(i[good][-1]) * STEP) > HOUR:
            raise ValueError("Missing renewal price")
        return (
            ceil(float(rows["high"][good][-1])),
            ceil(float(np.average(rows["high"][good], weights=rows["hv"][good]))),
        )

    def slice(self, t, end):
        return eligible(self.market.five, t, end)

    def volume(self, t, end, item, price, buy, strict):
        if price <= 0:
            return 0
        part, ok = self.slice(t, end)
        data = self.market.five.bars[part, self.market.index[item]]
        if buy:
            valid = (data["low"] > 0) & (data["low"] <= price)
            if strict:
                valid &= data["low"] < price
            return int(data["lv"][ok & valid].sum())
        valid = data["high"] > price if strict else data["high"] >= price
        return int(data["hv"][ok & valid].sum())

    def volumes(self, t, end, items, prices, buy):
        part, ok = self.slice(t, end)
        index = np.array([self.market.index[i] for i in items], dtype=np.int64)
        data = self.market.five.bars[part, index]
        positive = ok[:, None] & (prices > 0)
        if buy:
            return np.where(
                positive & (data["low"] > 0) & (data["low"] <= prices), data["lv"], 0
            ).sum(axis=0)
        return np.where(positive & (data["high"] >= prices), data["hv"], 0).sum(axis=0)
