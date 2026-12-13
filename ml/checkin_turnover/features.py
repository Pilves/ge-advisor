"""Observations at bid time and outcomes after the next two visits."""

from dataclasses import dataclass

import numpy as np

from ml.checkin_queue import features as base
from ml.checkin_queue import paths
from ml.checkin_study.charts import OFFSET
from ml.roundtrip.market import DAY, HOUR, STEP

LOOKBACK = (1, 6, 12)
RECENT = tuple(
    f"{side}_{measure}_{hours}h"
    for hours in LOOKBACK
    for side in ("bid", "ask")
    for measure in ("through", "same", "near", "distance", "active")
)
EXTRA = (
    "clock",
    "weekend",
    "relative_size",
    "stack_value",
    "edge_gp",
    "edge_value",
    "relative_bid",
    "relative_ask",
    "matching_bid",
    "matching_ask",
    "queue",
    "bought_depth",
    "sold_depth",
    "empty",
    "still_listed",
    "complete_recent",
    "same_weekday",
    "past_ticks",
    "past_edge",
    "positive",
    "negative",
    "last_edge",
    "last_ticks",
)
COLUMNS = base.FEATURES + RECENT + EXTRA
HEADS = ("net", "ticks", "complete")
LEVELS = tuple(s.equal for s in paths.SHARES)
GAP = 12 * HOUR


def recent(grid, t, indices, bids, asks):
    """Where the last twelve hours actually traded relative to each proposed quote."""
    last = grid.index(t)
    width = GAP // STEP
    if last < width or last > len(grid.seen) or t % HOUR:
        raise ValueError("Check decision clock")
    seen = grid.seen[last - width : last]
    good = (seen > 0) & (seen < t + OFFSET)
    bars = grid.bars[last - width : last, indices]
    variables = []
    for h in LOOKBACK:
        n = h * HOUR // STEP
        for sign, side, vol, p in ((1, "low", "lv", bids), (-1, "high", "hv", asks)):
            price = bars[side][-n:]
            size = bars[vol][-n:]
            valid = good[-n:, None] & (price > 0) & (size > 0)
            q = np.where(valid, size, 0)
            total = np.maximum(1, q.sum(axis=0))
            distance = sign * (p - price)
            variables.extend(
                (
                    np.where(distance > 0, q, 0).sum(axis=0) / total,
                    np.where(distance == 0, q, 0).sum(axis=0) / total,
                    np.where(abs(distance) < 1, q, 0).sum(axis=0) / total,
                    np.where(valid, distance * q, 0).sum(axis=0) / total / p,
                    valid.mean(axis=0),
                )
            )
    return np.column_stack(variables), int(seen[good].max(initial=0))


@dataclass(frozen=True)
class Snapshot:
    t: int
    stamp: int
    menu: base.Menu
    asks: np.ndarray
    items: np.ndarray
    indices: np.ndarray
    near: np.ndarray
    latest: int

    @classmethod
    def create(cls, archive, t, offers, stamp):
        if any(o.buy_hours != 12 or o.sell_hours != 12 for o in offers):
            raise ValueError("Use the twice daily visits")
        history = archive.history(t, 12, 12, stamp, offers)
        menu = base.Menu.create(offers, history)
        items = np.array([o.item_id for o in offers])
        indices = np.array([archive.columns[i] for i in items])
        asks = np.array([o.ask for o in offers])
        near, last = recent(archive.market(t).five, t, indices, menu.bid, asks)
        latest = max(history.latest, last)
        if latest >= t + OFFSET:
            raise ValueError("Late observation")
        return cls(t, stamp, menu, asks, items, indices, near, latest)


def outcome(records, qty, potential, case):
    bought, _, held, gp = base.outcome(records, qty, case)
    ticks = 1 + (bought > 0).astype(np.int64) + (held > 0)
    complete = (bought > 0) & (held == 0)
    return gp / np.maximum(1, potential), ticks, complete


@dataclass(frozen=True)
class Design:
    features: np.ndarray
    empirical: np.ndarray
    frequency: np.ndarray


def design(snapshot, item, qty):
    """Each candidate gets the same two scenarios, independent of wallet outcomes."""
    m = snapshot.menu
    d = m.data[item]
    standard = base.features(m, item, qty)
    size = qty[:, None]
    current = m.bid[item]
    ask = snapshot.asks[item]
    margin = m.edge[item]
    potential = margin * qty
    static = [
        standard,
        snapshot.near[item],
        np.full(len(qty), snapshot.t % DAY // HOUR),
        np.full(len(qty), int((snapshot.t // DAY + 3) % 7 >= 5)),
        qty / m.maximum[item],
        qty * current,
        margin,
        potential,
        np.median(d[:, :, paths.BID], axis=1) / current - 1,
        np.median(d[:, :, paths.ASK], axis=1) / ask - 1,
        (d[:, :, paths.BID] == current[:, None]).mean(axis=1),
        (d[:, :, paths.ASK] == ask[:, None]).mean(axis=1),
    ]
    blocks = []
    empirical = []
    completed = []
    for case, level in enumerate(LEVELS):
        buy = d[:, :, paths.BUY_MAIN + case]
        sell = d[:, :, paths.SELL_MAIN + case]
        ratio, ticks, success = outcome(d, size, potential[:, None], case)
        empirical.append(ratio.sum(axis=1) * potential / (12 * ticks.sum(axis=1)))
        completed.append(success.mean(axis=1))
        blocks.append(
            np.column_stack(
                [
                    *static,
                    np.full(len(qty), level),
                    np.median(buy, axis=1) / qty,
                    np.median(sell, axis=1) / qty,
                    (ticks == 1).mean(axis=1),
                    (ticks == 3).mean(axis=1),
                    success[:, :3].mean(axis=1),
                    success[:, [6, 13]].mean(axis=1),
                    ticks.mean(axis=1),
                    ratio.mean(axis=1),
                    (ratio > 0).mean(axis=1),
                    (ratio < 0).mean(axis=1),
                    ratio[:, 0],
                    ticks[:, 0],
                ]
            )
        )
    features = np.vstack(blocks)
    if features.shape != (2 * len(qty), len(COLUMNS)) or not np.isfinite(features).all():
        raise ValueError("Invalid design matrix")
    return Design(features, np.stack(empirical), np.stack(completed))


def targets(snapshot, item, qty, future):
    """The next day's mark is a label, never a feature of this order."""
    rows = future.data[snapshot.indices[item]]
    if not np.array_equal(rows[:, paths.BID], snapshot.menu.bid[item]):
        raise ValueError("Different entry quote")
    potential = snapshot.menu.edge[item] * qty
    blocks = []
    for case in range(len(LEVELS)):
        rate, ticks, complete = outcome(rows, qty, potential, case)
        blocks.append(np.column_stack([np.clip(rate, -2, 2), ticks, complete]))
    return np.vstack(blocks)
