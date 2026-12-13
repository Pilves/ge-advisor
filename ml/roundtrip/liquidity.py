"""Volume near a posted price, with the same two-tick grid as the R19 simulator."""

import numpy as np

from ge_advisor.engine.fill import TOUCH_CAPTURE, TOUCH_EDGES_BP


def accessible(price, volume, limit, buy):
    """Eligible flow before queueing. A mean price need not be an individual print.

    Split low-priced volume over its adjacent integer ticks. For small ticks use the
    engine's empirical touch curve, omitting the unbounded outer tail. Apply the 50%
    grid capture only after clearing the joined queue.
    """
    q = limit[:, None]
    gap = (q - price) if buy else (price - q)
    bands = np.searchsorted(TOUCH_EDGES_BP, gap * 10000 / q, side="right")
    share = np.take((0, *TOUCH_CAPTURE[1:]), bands)
    return volume * np.where(q < 1000, np.clip(1 + gap, 0, 1), share)


def queue(price, volume, limit, buy, flow):
    """Two minutes of preceding hourly flow ahead of a joined large-tick quote."""
    if buy:
        joined = (volume[:, -1] > 0) & (limit <= np.rint(price[:, -1]))
    else:
        # Median of the last three bucket means with prints. Zero rows are absent.
        recent = np.where(volume[:, -3:] > 0, price[:, -3:], 0)
        a, b, c = np.sort(recent, axis=1).T
        median = np.where(a > 0, b, np.where(b > 0, (b + c) / 2, c))
        joined = (c > 0) & (limit >= np.rint(median))
    return np.where(joined & (limit < 1000), flow[:, -12:].sum(axis=1) / 30, 0)


def pressure(price, volume, limit, buy):
    """Compute historical evidence for the limit irrespective of the next quote size."""
    flow = accessible(price, volume, limit, buy)
    ahead = queue(price, volume, limit, buy, flow)
    pace = flow * np.where(limit < 1000, 0.5, 1.0)[:, None]
    recent = pace[:, -12:]
    s = recent.sum(axis=1)
    return {
        "queue": np.log1p(ahead),
        "pace": np.log1p(s),
        "regular": np.log1p(s - recent.max(axis=1)),
        "recent": np.log1p(recent[:, -3:].sum(axis=1)),
        "pace6h": np.log1p(pace.sum(axis=1)),
        "trades": (recent >= 1).sum(axis=1),
        "acceleration": np.log((6 * s + 1) / (pace.sum(axis=1) + 1)),
    }
