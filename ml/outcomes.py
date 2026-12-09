"""Outcome labels, kept apart from the features so the two can be checked against each other.
Pure Python (tested without the ml dependency group).

Features at a decision time t read only buckets known at t (engine/shadow.py: a 5m bucket from
315 s after its start). Outcomes start after t:

- a real offer's: its own fills, all at or after placement (the event log's exact fills);
- a synthetic market bid's (R22 T2): crossing in the 5m buckets that start after t, so the bucket
  in progress at t, and every bucket a feature read, are skipped.
"""

from collections.abc import Mapping

from ge_advisor.engine.features import BUCKET_5M
from ge_advisor.engine.model import Bucket

FILL_HORIZONS_S = (300, 900, 3600)
MARKET_BUCKETS = {300: 1, 900: 3, 3600: 12}


def first_fill_label(placed: int, first_fill: int | None, stop: int, horizon: int) -> int | None:
    """1: the first fill came within `horizon`; 0: the offer was watched that long without one;
    None: its clock stopped earlier without a fill (cancelled, logged out, cleared, or the log
    ends), so the label is censored. `first_fill` counts only if seen by `stop`."""
    if first_fill is not None and first_fill <= stop and first_fill - placed <= horizon:
        return 1
    return 0 if stop - placed >= horizon else None


def first_outcome_bucket(t: int) -> int:
    """The first 5m bucket a synthetic bid decided at `t` can fill in: the one starting after t."""
    return (t // BUCKET_5M + 1) * BUCKET_5M


def crossing_labels(
    t: int, five: Mapping[int, Bucket], bid: int, newest: int
) -> dict[int, int | None]:
    """Per horizon, 1 when some outcome bucket's instant-sell average is at or under `bid` (with
    trades), else 0; None when the window runs past `newest`, the newest stored bucket start.
    Model-free and strict: it under-counts fills near the touch (R22 §5)."""
    first = first_outcome_bucket(t)
    out = {}
    for horizon, n in MARKET_BUCKETS.items():
        starts = [first + BUCKET_5M * k for k in range(n)]
        if starts[-1] > newest:
            out[horizon] = None
            continue
        out[horizon] = int(
            any(
                (b := five.get(s)) is not None
                and b.low_vol > 0
                and b.avg_low is not None
                and b.avg_low <= bid
                for s in starts
            )
        )
    return out
