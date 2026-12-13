"""Causal alternatives to an announced calendar. Uses the price tape only."""

import numpy as np

from ml.roundtrip.market import DAY, HOUR, STEP

PER_HOUR = HOUR // STEP
WINDOW = 2 * PER_HOUR
TRAIL = 7 * DAY // STEP


def new_items(market, stop):
    """First positive volume *receipt*, ignoring the archive's left-censored first week.

    The rule compares a timestamp with this table only after the receipt, so removing
    future observations leaves that decision unchanged.
    """
    grid = market.five
    first = np.full(len(market.ids), stop, dtype=np.int64)
    for i in np.flatnonzero((grid.seen > 0) & (grid.seen < stop)):
        row = grid.bars[i]
        active = (row["lv"] > 0) | (row["hv"] > 0)
        first[active] = np.minimum(first[active], grid.seen[i])
    return {
        item: int(t)
        for item, t in zip(market.ids, first, strict=True)
        if market.start + 7 * DAY <= t < stop
    }


def count_declines(grid, ts):
    """Count low-side VWAP drops between adjacent rolling hours ending at this screen."""
    i = grid.index(ts)
    if i < WINDOW or i > len(grid.seen):
        return None
    seen = grid.seen[i - WINDOW : i]
    if (seen <= 0).any() or (seen >= ts).any():
        return None
    bars = grid.bars[i - WINDOW : i].reshape(2, PER_HOUR, -1)
    vol = bars["lv"].sum(axis=1)
    amount = (bars["lv"] * bars["low"]).sum(axis=1)
    valid = (vol[0] >= 10) & (vol[1] >= 10) & (amount[0] > 0) & (amount[1] > 0)
    return int(np.count_nonzero(valid & (20 * amount[1] * vol[0] <= 19 * amount[0] * vol[1])))


def rolling_alerts(counts, start, stop):
    """A missing decision does not fire or count toward the historical threshold."""
    alerts, triggers = set(), {}
    first = start - 2 * HOUR + STEP
    values = np.array([counts[t] for t in range(first - 7 * DAY, stop, STEP)], dtype=float)
    until = 0
    for i, t in enumerate(range(first, stop, STEP), TRAIL):
        if np.isfinite(values[i]):
            prior = values[i - TRAIL : i]
            history = prior[np.isfinite(prior)]
            if len(history) >= TRAIL // 2:
                threshold = float(np.quantile(history, 0.95))
                if values[i] > threshold:
                    triggers[t] = (int(values[i]), threshold)
                    until = t + 2 * HOUR
        if t >= start and t < until:
            alerts.add(t)
    return alerts, triggers


def compute(market, start, stop):
    """All eligible decisions are at 30 seconds after a five-minute boundary."""
    if start % STEP or stop % STEP or start >= stop or stop > market.stop:
        raise ValueError("Invalid signal period")
    first = start - 7 * DAY - 2 * HOUR + STEP + 30
    if first < market.start + 2 * HOUR:
        raise ValueError("Insufficient signal prehistory")
    counts = {ts: count_declines(market.five, ts) for ts in range(first, stop, STEP)}
    alerts, triggers = rolling_alerts(counts, start + 30, stop)
    return {
        "first": new_items(market, stop),
        "alerts": sorted(alerts),
        "triggers": triggers,
        "counts": counts,
    }
