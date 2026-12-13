"""Read a single evening and its history for either pricing or later settlement."""

from dataclasses import dataclass

import numpy as np

from ml.morning_exit.clock import GRACE, HISTORY_DAYS, SETTLE, visible
from ml.overnight.menu import START
from ml.overnight.outcomes import BARS, BUY
from ml.roundtrip.market import DAY, STEP
from ml.roundtrip.wallet import mark_price


@dataclass(frozen=True)
class Night:
    """Shared five-minute clocks and item columns. Only a settlement has closing marks."""

    at: int
    items: np.ndarray
    starts: np.ndarray
    receipts: np.ndarray
    low: np.ndarray
    lv: np.ndarray
    high: np.ndarray
    hv: np.ndarray
    marks: np.ndarray | None = None

    def __post_init__(self):
        size = len(self.starts), len(self.items)
        if (
            self.at % DAY != START
            or self.starts.ndim != 1
            or self.starts.shape != self.receipts.shape
            or len(np.unique(self.starts)) != len(self.starts)
            or (self.starts % STEP).any()
            or self.items.ndim != 1
            or (np.diff(self.items) <= 0).any()
            or any(data.shape != size for data in (self.low, self.lv, self.high, self.hv))
            or (self.marks is not None and self.marks.shape != self.items.shape)
        ):
            raise ValueError("Inconsistent overnight market data")

    def column(self, item_ids):
        where = np.searchsorted(self.items, item_ids)
        if (where >= len(self.items)).any() or (self.items[where] != item_ids).any():
            raise ValueError("Missing overnight item")
        return where

    def settlement(self):
        """Only intervals delivered before the original settlement deadline may fill."""
        want = self.at + np.arange(BARS) * STEP
        order = np.argsort(self.starts)
        found = np.searchsorted(self.starts[order], want)
        if (found >= len(order)).any() or not np.array_equal(self.starts[order[found]], want):
            raise ValueError("Incomplete overnight archive")
        rows = order[found]
        stamps = self.receipts[rows]
        return (stamps > 0) & (stamps < want + STEP + GRACE), rows


def night(market, at, item_ids, *, settle=False):
    """Read up to the 03:50 public bar for pricing. Only training needs later sales."""
    if at % DAY != START:
        raise ValueError("Evening orders must start at 20:00 UTC")
    items = np.array(sorted(set(map(int, item_ids))), dtype=np.int64)
    if not len(items):
        raise ValueError("Need at least one menu item")
    cols = [market.index[int(i)] for i in items]
    grid = market.five
    rows = []
    for back in range(HISTORY_DAYS, -1, -1):
        first = grid.index(at - back * DAY)
        stop = first + (BARS if settle or back else BUY - 1)
        if first < 0 or stop > len(grid.seen):
            if not back:
                raise ValueError("Archive does not cover this evening")
            continue
        rows.append(np.arange(first, stop, dtype=np.int64))
    idx = np.concatenate(rows)
    starts = grid.start + idx * STEP
    receipts = grid.seen[idx]
    marks = None
    if settle:
        marks = np.array([mark_price(market, at + SETTLE, int(i)) for i in items], dtype=np.int64)
    else:
        usable = visible(starts, receipts, at)
        idx, starts, receipts = idx[usable], starts[usable], receipts[usable]
    bars = grid.bars[np.ix_(idx, cols)]
    return Night(
        at=at,
        items=items,
        starts=starts,
        receipts=receipts,
        low=np.ascontiguousarray(bars["low"], dtype=np.float64),
        lv=np.ascontiguousarray(bars["lv"], dtype=np.int64),
        high=np.ascontiguousarray(bars["high"], dtype=np.float64),
        hv=np.ascontiguousarray(bars["hv"], dtype=np.int64),
        marks=marks,
    )
