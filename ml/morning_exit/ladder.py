"""Candidate asks and the shortest recent window with enough trades on each side."""

import warnings

import numpy as np

from ge_advisor.engine.tax import ROUND_ASK_MAX, TAX_CAP, TAX_RATE_PERCENT
from ml.morning_exit.clock import BUY

# Percentage steps around the morning instant-buy reference H.
STEPS = {
    "ref-5": -0.05,
    "ref-3": -0.03,
    "ref-2": -0.02,
    "ref-1": -0.01,
    "ref-0.5": -0.005,
    "ref+0.5": 0.005,
    "ref+1": 0.01,
    "ref+2": 0.02,
    "ref+3": 0.03,
}
LEVELS = (
    "planned",
    "ref-5",
    "ref-3",
    "ref-2",
    "ref-1",
    "ref-0.5",
    "refresh",
    "ref+0.5",
    "ref+1",
    "ref+2",
    "ref+3",
    "low",
    "breakeven",
)
RULES = (*LEVELS, "refresh_floor")  # every fixed rule, in the order that breaks selection ties
# Reference windows in hours before 04:00, with the prints each needs.
WINDOWS = ((1, 3), (2, 3), (4, 3), (8, 3), (8, 1))


def net_proceeds(price, exempt):
    price = np.asarray(price, dtype=np.int64)
    if (price < 0).any():
        raise ValueError("Negative price")
    tax = np.minimum(price * TAX_RATE_PERCENT // 100, TAX_CAP)
    return price - np.where(exempt, 0, tax)


def break_even(cost, exempt):
    """Smallest ask whose net proceeds cover `cost`."""
    cost = np.asarray(cost, dtype=np.int64)
    ask = np.minimum(cost * 100 // (100 - TAX_RATE_PERCENT), cost + TAX_CAP)
    ask = np.where(exempt, cost, ask)
    for _ in range(4):  # the floor in the tax makes the closed form off by a step at most
        ask = ask + (net_proceeds(ask, exempt) < cost)
    for _ in range(4):
        ask = ask - ((ask > 0) & (net_proceeds(np.maximum(ask - 1, 0), exempt) >= cost))
    lower = net_proceeds(np.maximum(ask - 1, 0), exempt)
    if (net_proceeds(ask, exempt) < cost).any() or ((ask > 0) & (lower >= cost)).any():
        raise ValueError("Break-even walk did not converge")
    return ask


def off_round(ask, exempt):
    """Undercut by one GP at a taxable round price when that preserves net proceeds."""
    ask = np.asarray(ask, dtype=np.int64)
    keep = np.asarray(exempt, dtype=bool) | (ask < 50) | (ask > ROUND_ASK_MAX) | (ask % 50 != 0)
    return np.where(keep, ask, ask - 1)


def reference(prices):
    """Median of the visible prints in the shortest recent window that has enough of them.

    `prices` is [96, m] for bars 20:00..03:55 with NaN wherever a bar was not visible or had no
    trade on that side. Returns (reference[m] with NaN when nothing printed, window hours[m]).
    """
    if prices.shape[0] != BUY:
        raise ValueError("Expected the 96 bars before 04:00")
    m = prices.shape[1]
    ref = np.full(m, np.nan)
    hours = np.zeros(m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for window, need in WINDOWS:
            tail = prices[BUY - window * 12 :]
            pick = np.isnan(ref) & ((~np.isnan(tail)).sum(axis=0) >= need)
            if pick.any():
                ref[pick] = np.nanmedian(tail[:, pick], axis=0)
                hours[pick] = window
    return ref, hours


def ladder(high_ref, low_ref, planned, bid, exempt):
    """Candidate asks per position.

    Center the steps on the plan if the high is missing. A missing low is ineligible.
    For repeated prices, keep the first valid level. This gives the plan priority.
    """
    planned = np.asarray(planned, dtype=np.int64)
    bid = np.asarray(bid, dtype=np.int64)
    exempt = np.asarray(exempt, dtype=bool)
    base = np.where(np.isnan(high_ref), planned, high_ref)
    n = len(planned)
    asks = np.empty((n, len(LEVELS)), dtype=np.int64)
    valid = np.ones((n, len(LEVELS)), dtype=bool)
    for k, name in enumerate(LEVELS):
        if name == "planned":
            asks[:, k] = planned
        elif name == "refresh":
            asks[:, k] = np.rint(base).astype(np.int64) - 1
        elif name == "low":
            valid[:, k] = ~np.isnan(low_ref)
            asks[:, k] = np.where(valid[:, k], np.rint(np.nan_to_num(low_ref)), planned)
        elif name == "breakeven":
            asks[:, k] = break_even(bid, exempt)
        else:
            asks[:, k] = np.rint(base * (1 + STEPS[name])).astype(np.int64)
    asks[:, 1:] = off_round(np.maximum(asks[:, 1:], 1), exempt[:, None])
    distinct = valid.copy()
    for k in range(1, len(LEVELS)):
        same = (asks[:, :k] == asks[:, k : k + 1]) & valid[:, :k]
        distinct[:, k] &= ~same.any(axis=1)
    return asks, valid, distinct


def rule_asks(asks, valid):
    """One ask per position for each fixed rule in `RULES`; a missing level keeps the plan."""
    planned = asks[:, :1]
    fixed = np.where(valid, asks, planned)
    floor = np.maximum(fixed[:, LEVELS.index("refresh")], fixed[:, LEVELS.index("breakeven")])
    return np.concatenate([fixed, floor[:, None]], axis=1)
