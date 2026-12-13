"""Portable action values for accepting or cancelling a proposed bid increase."""

import math

import numpy as np

from ml.exported_trees import raw_score
from ml.revision.decision import FIELDS
from ml.roundtrip.outcomes import HORIZON

SCHEMA = "bid-increase-v1"
HEADS = ("upside", "downside", "extra_hours")
PRICE_OF_TIME = {"learned": 15_000, "unpriced": 0}
STAKE = FIELDS.index("new_stake")


def validate(fitted):
    fit = fitted.get("fit", {})
    if (
        fitted.get("schema") != SCHEMA
        or fitted.get("features") != list(FIELDS)
        or set(fitted.get("heads", ())) != set(HEADS)
        or not isinstance(fit.get("cutoff"), int)
        or not 0 < fit.get("last_issue", 0) < fit["cutoff"] - HORIZON
        or not fit["last_issue"] < fit.get("last_receipt", 0) < fit["cutoff"]
        or fit.get("scales") != [0.5, 1.0]
        or fit.get("time_prices") != PRICE_OF_TIME
        or fit.get("horizon") != HORIZON
    ):
        raise ValueError("Incompatible or undated revision model")


def one(head, x):
    """Traverse the same exported splits as the matrix scorer for one open offer."""
    value = head["base"]
    for tree in head["trees"]:
        row = tree[0]
        while len(row) > 1:
            feature, threshold, left, right = row
            row = tree[left if x[feature] <= threshold else right]
        value += row[0]
    return value


def values(heads, x):
    if len(x) != len(FIELDS) or not np.isfinite(x).all() or x[STAKE] <= 0:
        raise ValueError("Incomplete action evidence")
    up, down, extra = (one(heads[name], x) for name in HEADS)
    if not all(map(math.isfinite, (up, down, extra))):
        raise ValueError("Nonfinite action score")
    gp = x[STAKE] * (math.exp(min(up, 0)) - math.exp(min(down, 0)))
    return gp, max(-2.25, min(2.25, extra))


def batch(heads, x):
    up, down, extra = (raw_score(heads[name], x) for name in HEADS)
    gp = x[:, STAKE] * (np.exp(np.minimum(up, 0)) - np.exp(np.minimum(down, 0)))
    return gp, np.clip(extra, -2.25, 2.25)


def decide(heads, x, policy):
    value, hours = values(heads, x)
    return value > PRICE_OF_TIME[policy] * hours
