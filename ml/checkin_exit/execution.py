"""Simulated funding and fills for a single visit with unchanged standing bids."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ge_advisor.engine import visit_sizes
from ml.roundtrip.market import STEP


@dataclass(frozen=True)
class Share:
    """Thousandths of public quantity on strictly better and exactly equal prints."""

    better: int
    equal: int

    def __post_init__(self):
        if not (0 <= self.equal <= self.better <= 1000):
            raise ValueError("Invalid participation")

    @property
    def key(self):
        return f"{self.better}-{self.equal}"


MAIN = Share(100, 100)
SLOW = Share(20, 20)
FAST = Share(200, 200)
CROWDED = Share(100, 10)
STRICT = Share(100, 0)
SETTINGS = (MAIN, CROWDED, STRICT, SLOW, FAST, Share(100, 22), Share(100, 50))
MIX = ((MAIN, 4), (CROWDED, 2), (SLOW, 1), (FAST, 1))
BLOCK = visit_sizes.WINDOW // STEP


def purchase_path(rows, available, bid):
    eligible = available & (rows["lv"] > 0) & (rows["low"] > 0) & (rows["low"] <= bid)
    return tuple(
        (int(k), int(rows["lv"][k]), bool(rows["low"][k] == bid)) for k in np.flatnonzero(eligible)
    )


def supply(path, limit, rate):
    """Date each new limit from the end of the first bar with a purchase."""
    if limit < 1:
        raise ValueError("Expected a positive GE allowance")
    total = used = ending = remainder = 0
    for bar, units, exact in path:
        if bar >= ending:
            used = ending = 0
        if used == limit:
            continue
        take, remainder = divmod(remainder + units * (rate.equal if exact else rate.better), 1000)
        if take:
            if not ending:
                ending = bar + 1 + BLOCK
            bought = min(limit - used, take)
            used += bought
            total += bought
            if used == limit:
                remainder = 0
    return total


def interest(rows, available, prices):
    """Use actual five-minute achieved prices, without rounding exact and better together."""
    ask = np.asarray(prices, dtype=np.int64)[:, None]
    high = rows["high"]
    size = rows["hv"]
    good = available & (size > 0)
    better = ((good & (high > ask)) * size).sum(axis=1)
    equal = ((good & (high == ask)) * size).sum(axis=1)
    return better, equal


def absorb(market, qty, rate):
    better, equal = market
    return np.minimum(qty, (better * rate.better + equal * rate.equal) // 1000)


def targets(volumes, qty, bid, mark):
    if min(qty, bid) < 1 or mark < 0:
        raise ValueError("Invalid account")
    sold = sum(weight * absorb(volumes, qty, r) for r, weight in MIX)
    fraction = sold / (qty * sum(v for _, v in MIX))
    loss = (1 - fraction) * max(0, bid - mark) / bid
    return fraction, loss


def rows_for(tape, t, end, item):
    window, valid = tape.slice(t, end)
    return tape.market.five.bars[window, tape.market.index[item]], valid


class Trades:
    """Share only public market quantities across accounts in one decision period."""

    def __init__(self, tape, limits):
        self.tape = tape
        self.limits = limits
        self.buy = lru_cache(None)(self.buy)
        self.quantities = lru_cache(None)(self.quantities)

    def buy(self, t, end, item, bid, rate):
        path = purchase_path(*rows_for(self.tape, t, end, item), bid)
        return supply(path, self.limits[item], rate)

    def quantities(self, t, end, item, ask):
        better, equal = interest(*rows_for(self.tape, t, end, item), (ask,))
        return int(better[0]), int(equal[0])

    def sell(self, t, end, item, ask, rate):
        better, equal = self.quantities(t, end, item, ask)
        return (better * rate.better + equal * rate.equal) // 1000
