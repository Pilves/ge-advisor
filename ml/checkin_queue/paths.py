"""Closed historical purchase and resale windows at two possible queue shares."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ge_advisor.engine import checkins
from ge_advisor.engine.tax import net_proceeds, off_round_ask
from ml.checkin_exit import execution as run
from ml.checkin_exit.replay import SPLICE
from ml.checkin_study.charts import OFFSET
from ml.checkin_study.tape import eligible
from ml.roundtrip.market import DAY, HOUR, STEP
from ml.roundtrip.wallet import EXEMPT

MAIN, CROWDED = run.MAIN, run.CROWDED
SHARES = MAIN, CROWDED
(
    BID,
    ASK,
    CREDIT,
    MARK,
    CHEAPER,
    SAME_BID,
    HIGHER,
    SAME_ASK,
    BUY_MAIN,
    BUY_CROWDED,
    SELL_MAIN,
    SELL_CROWDED,
) = range(12)
FIELDS = 12


def _quartile(values, good, n):
    """Same lower order statistic as the production integer quotes, one per item."""
    whole = values.astype(np.int64)
    keep = good & (whole > 0)
    size = keep.sum(axis=0)
    ordered = np.sort(np.where(keep, whole, np.iinfo(np.int64).max), axis=0)
    row = ((size - 1) * n // 100).clip(min=0)
    return np.where(size >= 12, ordered[row, np.arange(len(size))], 0)


def quotes(grid, items, at):
    stop = grid.index(at)
    if at % HOUR or stop < 24 or stop > len(grid.seen):
        raise ValueError("Decision requires a full day of closed bars")
    seen = grid.seen[stop - 24 : stop]
    good = (seen > 0) & (seen < at + OFFSET)
    if good.sum() < 20 or not good[-3:].any():
        return np.zeros((2, len(items)), dtype=np.int64), 0
    data = grid.bars[stop - 24 : stop][good]
    low = _quartile(data["low"], data["lv"] > 0, 25)
    high = _quartile(data["high"], data["hv"] > 0, 75)
    both = (low > 0) & (high > 0)
    asks = np.array([off_round_ask(int(p), i in EXEMPT) for i, p in zip(items, high, strict=True)])
    return np.where(both, (low, asks), 0), int(seen[good].max())


def last_marks(grid, items, at):
    end = grid.index(at)
    start = end - DAY // STEP
    if start < 0 or end > len(grid.seen) or at % HOUR:
        raise ValueError("Mark needs 24 closed hours")
    seen = grid.seen[start:end]
    good = (seen > 0) & (seen < at + OFFSET)
    data = grid.bars[start:end]
    traded = good[:, None] & (data["lv"] > 0)
    last = len(seen) - 1 - np.argmax(traded[::-1], axis=0)
    lows = np.where(traded.any(axis=0), data["low"][last, np.arange(len(items))], 0)
    marks = [net_proceeds(int(p), i in EXEMPT) for i, p in zip(items, lows, strict=True)]
    return np.array(marks), int(seen[good].max(initial=0))


def purchases(through, same, limits):
    """Apply the four-hour block to every item, independently for each rate.

    Every fractional remainder is kept in thousandths of a unit until the order
    reaches its allowance. No volume during the block can be used after it.
    """
    if through.shape != same.shape or through.ndim != 2 or through.shape[1] != len(limits):
        raise ValueError("Mismatched volume grids")
    if np.any(limits < 0) or np.any(through < 0) or np.any(same < 0):
        raise ValueError("Bad allowance or volume")
    result = np.zeros((len(limits), len(SHARES)), dtype=np.int64)
    left = np.zeros_like(result)
    used = np.zeros_like(result)
    release = np.zeros_like(result)
    exact = np.array([s.equal for s in SHARES])
    better = np.array([s.better for s in SHARES])
    for k in range(len(through)):
        if not (through[k].any() or same[k].any()):
            continue
        due = k >= release
        used[due] = 0
        available = limits[:, None] - used
        amount = through[k, :, None] * better + same[k, :, None] * exact
        fill, left = np.divmod(amount + left, 1000)
        fill = np.minimum(fill, available)
        release[due & (fill > 0)] = k + 1 + run.BLOCK
        used += fill
        result += fill
        left[used == limits[:, None]] = 0
    return result


def volumes(grid, t, end, prices, *, buy):
    window, valid = eligible(grid, t, end)
    rows = grid.bars[window]
    price = rows["low" if buy else "high"]
    size = rows["lv" if buy else "hv"]
    good = valid[:, None] & (prices > 0) & (price > 0) & (size > 0)
    crossed = price < prices if buy else price > prices
    through = np.where(good & crossed, size, 0)
    same = np.where(good & (price == prices), size, 0)
    return through, same, int(grid.seen[window][valid].max(initial=0))


@dataclass(frozen=True)
class Paths:
    data: np.ndarray
    latest: int


class Archive:
    """Cache full markets, so item selection at a later clock cannot affect past prices."""

    def __init__(self, early, later=None):
        if later is not None and later.ids != early.ids:
            raise ValueError("Different market columns")
        self.early = early
        self.later = later
        self.ids = early.ids
        self.columns = early.index
        self.quotes = lru_cache(maxsize=256)(self.quotes)
        self.marks = lru_cache(maxsize=256)(self.marks)
        self.cycle = lru_cache(maxsize=256)(self.cycle)
        self.limits = lru_cache(maxsize=16)(self.limits)

    def market(self, at):
        return self.later if self.later is not None and at >= SPLICE else self.early

    def quotes(self, at):
        return quotes(self.market(at).hour, self.ids, at)

    def marks(self, at):
        return last_marks(self.market(at).five, self.ids, at)

    def limits(self, stamp):
        rows = self.early.catalogues[stamp]
        limits = {row[0]: row[3] or 0 for row in rows}
        return np.array([limits.get(item, 0) for item in self.ids], dtype=np.int64)

    def cycle(self, t, buy, sell, stamp):
        mid = t + HOUR * buy
        end = mid + HOUR * sell
        (bids, _), tb = self.quotes(t)
        (_, asks), ts = self.quotes(mid)
        marks, tm = self.marks(end)
        data = np.zeros((len(self.ids), FIELDS), dtype=np.int64)
        data[:, BID] = bids
        data[:, ASK] = asks
        data[:, CREDIT] = [
            net_proceeds(int(p), i in EXEMPT) for i, p in zip(self.ids, asks, strict=True)
        ]
        data[:, MARK] = marks
        lower, same, ti = volumes(self.market(t).five, t, mid, bids, buy=True)
        data[:, CHEAPER] = lower.sum(axis=0)
        data[:, SAME_BID] = same.sum(axis=0)
        data[:, BUY_MAIN : BUY_CROWDED + 1] = purchases(lower, same, self.limits(stamp))
        higher, equal, to = volumes(self.market(mid).five, mid, end, asks, buy=False)
        data[:, HIGHER] = higher.sum(axis=0)
        data[:, SAME_ASK] = equal.sum(axis=0)
        for j, rate in enumerate(SHARES):
            data[:, SELL_MAIN + j] = (
                data[:, HIGHER] * rate.better + data[:, SAME_ASK] * rate.equal
            ) // 1000
        last = max(tb, ts, tm, ti, to)
        if last >= end + OFFSET:
            raise ValueError("Incomplete sale clock")
        data.flags.writeable = False
        return Paths(data, last)

    def history(self, t, buy, sell, stamp, offers):
        if buy < 4 or sell < 4 or buy + sell > 24 or t % HOUR:
            raise ValueError("Use full-hour pairs spanning at most one day")
        indices = [self.columns[o.item_id] for o in offers]
        if not np.array_equal(self.limits(stamp)[indices], [o.limit for o in offers]):
            raise ValueError("Chart and GE limits disagree")
        rows = [self.cycle(t - d * DAY, buy, sell, stamp) for d in range(1, checkins.DAYS + 1)]
        latest = max(p.latest for p in rows)
        if latest >= t + OFFSET:
            raise ValueError("Feature receipt extends beyond the decision")
        return Paths(np.stack([p.data[indices] for p in rows], axis=1), latest)
