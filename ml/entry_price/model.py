"""Value a one-GP bid change relative to the original repricing forecast."""

import hashlib
import json

import numpy as np
import pandas as pd

from ml.entry_price.labels import CHANGES, OUTCOMES, eligible
from ml.exported_trees import raw_score
from ml.merchant_groups import model as grouped
from ml.resale import model as resale
from ml.roundtrip.outcomes import HORIZON

SCHEMA = "paired-entry-price-v1"
PIN = "2de1b71dc8d6e5a5afbef1e2d330c8077382f66e6305b941eaed35b0f7150565"
ARMS = ("original", "lower", "higher", "price_only", "joint")


def validate(estimator):
    context = estimator.get("fit", {})
    if (
        estimator.get("schema") != SCHEMA
        or estimator.get("features") != list(resale.FIELDS)
        or set(estimator.get("heads", ())) != set(CHANGES)
        or any(set(h) != set(OUTCOMES) for h in estimator["heads"].values())
        or context.get("scales") != [0.5, 1.0]
        or context.get("horizon") != HORIZON
        or not isinstance(context.get("cutoff"), int)
        or not 0 < context.get("last_issue", 0) < context["cutoff"] - HORIZON
        or not context["last_issue"] < context.get("last_receipt", 0) < context["cutoff"]
        or not 0
        < estimator.get("higher", 0)
        <= estimator.get("lower", 0)
        <= context.get("orders", 0)
    ):
        raise ValueError("Invalid bid response model or training period")


def load(weights, reference, *, expected=None):
    raw = weights.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("The bid response weights have changed")
    estimator = json.loads(raw)
    validate(estimator)
    saved = reference.read_bytes()
    if hashlib.sha256(saved).hexdigest() != estimator.get("reference"):
        raise ValueError("Unexpected baseline for these paired bid responses")
    base = json.loads(saved)
    resale.validate(base)
    if estimator["fit"] != base["fit"] or set(estimator["pairs"]) != set(base["sources"]["panels"]):
        raise ValueError("Expected the same training orders")
    return estimator, base


def estimates(raw, bid, edge, qty):
    """Use actual whole-GP terms and bound predicted fractions before valuation."""
    forecasts = {k: np.clip(raw[k], *resale.BOUNDS[k]) for k in OUTCOMES}
    gp = qty * edge * forecasts["gain"] - qty * bid * forecasts["damage"]
    pending = forecasts["pending"]
    hours = np.maximum(forecasts["occupied"], 2 * pending)
    score = gp / (hours + 0.25 * pending)
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite bid predictions")
    return pd.DataFrame(dict(gp=gp, hours=hours, pending=pending, score=score))


def expand(orders, data, original, differences, allocation):
    """Expand a sizing ladder without changing the ex-ante market features.

    A single optimizer considers one row per price and stack. Policies assign a zero
    score to unavailable prices. A family still occupies at most one funded slot.
    """
    if (
        type(allocation) is not int
        or allocation < 1
        or len(orders) != len(data)
        or orders.duplicated(["ts", "item_id", "qty"]).any()
        or not orders.qty.between(2, orders.buy_limit).all()
        or not (orders.bid * orders.qty).eq(orders.cost).all()
        or not orders.cost.between(1, allocation).all()
        or not orders.unit_profit.gt(0).all()
        or any(orders[k].dtype.kind != "i" for k in ("bid", "unit_profit", "qty", "cost"))
    ):
        raise ValueError("Expected unique integer bids, quantities and feasible costs")
    orders = orders.reset_index(drop=True)
    data = np.asarray(data, dtype=float)
    if data.shape != (len(orders), len(resale.FIELDS)) or not np.isfinite(data).all():
        raise ValueError("Invalid entry evidence")
    raw = {k: resale.project(original[k], data, k) for k in OUTCOMES}
    price = orders.bid.to_numpy()
    profit = orders.unit_profit.to_numpy()
    qty = orders.qty.to_numpy()
    baseline = estimates(raw, price, profit, qty)
    center = pd.concat([orders, baseline], axis=1)
    center["change"] = 0
    for name in ARMS:
        center[name] = center.score
    alternatives = [center]
    for name, change in CHANGES.items():
        use = eligible(price, profit, change) & ((price + change) * qty <= allocation)
        if not use.any():
            continue
        center.loc[use, name] = 0.0
        terms = orders.loc[use].reset_index(drop=True)
        terms["change"] = change
        terms["bid"] += change
        terms["unit_profit"] -= change
        terms["cost"] = terms.bid * terms.qty
        args = terms.bid.to_numpy(), terms.unit_profit.to_numpy(), terms.qty.to_numpy()
        initial = {k: v[use] for k, v in raw.items()}
        fixed = estimates(initial, *args)
        x = data[use]
        adjusted = {k: initial[k] + raw_score(differences[name][k], x) for k in OUTCOMES}
        changed = pd.concat([terms, estimates(adjusted, *args)], axis=1)
        for key in ARMS:
            changed[key] = 0.0
        changed[name] = changed.score
        reference = baseline.score.to_numpy()[use]
        # An exact tie at this size retains the standard price.
        changed["price_only"] = np.where(fixed.score == reference, 0.0, fixed.score)
        changed["joint"] = np.where(changed.score == reference, 0.0, changed.score)
        alternatives.append(changed)
    return pd.concat(alternatives, ignore_index=True)


def options(market, frame, estimator, base, capital, slots):
    validate(estimator)
    resale.validate(base)
    if (
        estimator["fit"] != base["fit"]
        or not 1 <= slots <= 8
        or capital < 1
        or not frame.ts.ge(base["fit"]["cutoff"]).all()
    ):
        raise ValueError("Check clock, baseline model, capital and slots")
    orders, data = grouped.candidates(market, frame, base, capital, slots)
    if orders.empty:
        return pd.DataFrame(columns=["ts"])
    return expand(
        orders,
        data,
        base["heads"]["repriced"],
        estimator["heads"],
        min(capital, 2 * (capital // slots)),
    )
