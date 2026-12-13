"""Smoothed item results from independent two-hour opportunities.

Only a published outcome can influence another bid. The lookup is generated afresh
before each training day and frozen at the model cutoff for every evaluation day.
"""

import numpy as np
import pandas as pd

from ml.roundtrip.market import DAY
from ml.roundtrip.outcomes import HORIZON

WINDOW = 14 * DAY
PRIOR = 12  # one day's worth of non-overlapping opportunities
FIELDS = (
    "past_log_count",
    "past_arrival",
    "past_win",
    "past_sold",
    "past_stock",
    "past_duration",
    "past_return",
)
INPUTS = (
    "ts",
    "item_id",
    "available",
    "arrive",
    "sold",
    "held",
    "loss",
    "hours",
    "bid",
    "unit_profit",
)


def summarize(data, boundary):
    """One stack per item and two-hour UTC block, at the first scheduled menu."""
    f = data.loc[
        (data.ts % HORIZON == 30)
        & (data.ts >= boundary - WINDOW)
        & (data.ts + HORIZON < boundary)
        & (data.available < boundary)
    ]
    if f.empty:
        return {}
    if (f.available <= f.ts).any() or f.duplicated(["ts", "item_id"]).any():
        raise ValueError("Invalid history clock or duplicate item opportunities")
    net = (f.sold * f.unit_profit) / f.bid - f.loss
    values = pd.DataFrame(
        {
            "past_arrival": f.arrive,
            "past_win": (net > 0).astype(float),
            "past_sold": f.sold,
            "past_stock": f.held,
            "past_duration": f.hours,
            "past_return": net,
        }
    )
    by_item = values.groupby(f.item_id)
    count = by_item.size()
    # Deviations from the pooled mean. A previously unseen item is the all-zero row.
    diff = by_item.mean() - values.mean()
    table = diff.mul(count / (count + PRIOR), axis=0)
    table.insert(0, FIELDS[0], np.log1p(count))
    if tuple(table) != FIELDS or not np.isfinite(table.to_numpy()).all():
        raise ValueError("Invalid memory estimate")
    return {str(k): row.tolist() for k, row in zip(table.index, table.to_numpy(), strict=True)}


def lookup(table, items):
    """The ID locates the evidence. Only numeric results enter a decision tree."""
    unknown = [0.0] * len(FIELDS)
    rows = [table.get(str(item), unknown) for item in items]
    return pd.DataFrame(rows, columns=FIELDS, dtype=float)


def chronological(data, cutoff):
    """A later receipt, including a backfill for an old offer, waits for the next day."""
    source = data.loc[:, list(INPUTS)]
    if not source.ts.is_monotonic_increasing or (source.ts >= cutoff).any():
        raise ValueError("Expected dated training rows before cutoff")
    candidates = source.loc[source.ts % HORIZON == 30]
    prior = [
        lookup(summarize(candidates, int(day * DAY)), block.item_id)
        for day, block in source.groupby(source.ts // DAY, sort=True)
    ]
    return pd.concat(prior, ignore_index=True), summarize(candidates, cutoff)
