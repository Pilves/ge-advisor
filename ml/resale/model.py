"""Estimate captured spread, damage and time under two different order policies."""

import numpy as np
import pandas as pd

from ml.exported_trees import raw_score
from ml.merchant import memory
from ml.merchant.model import fields
from ml.roundtrip.outcomes import HORIZON

FIELDS = fields("combined")
POLICIES = ("resting", "repriced")
BOUNDS = {"gain": (0, 1), "damage": (0, 2), "occupied": (1 / 12, 2), "pending": (0, 1)}
SCHEMA = "resale-terms-v1"


def project(trees, x, head):
    raw = raw_score(trees, x)
    low, high = BOUNDS[head]
    prediction = raw if head == "occupied" else np.exp(np.minimum(np.log(high), raw))
    return np.clip(prediction, low, high)


def validate(model):
    fit = model.get("fit", {})
    if (
        model.get("schema") != SCHEMA
        or model.get("features") != list(FIELDS)
        or set(model.get("heads", ())) != set(POLICIES)
        or any(set(h) != set(BOUNDS) for h in model["heads"].values())
        or not isinstance(fit.get("cutoff"), int)
        or not 0 < fit.get("last_issue", 0) < fit["cutoff"] - HORIZON
        or not fit["last_issue"] < fit.get("last_receipt", 0) < fit["cutoff"]
        or fit.get("horizon") != HORIZON
        or fit.get("scales") != [0.5, 1.0]
        or not isinstance(model.get("memory"), dict)
    ):
        raise ValueError("Invalid resale model or training horizon")


def estimates(model, frame, design, qty):
    """Both policies see identical terms, sizes and public market evidence."""
    validate(model)
    if (frame.ts < model["fit"]["cutoff"]).any():
        raise ValueError("Training must finish before the first recommendation")
    qty = np.asarray(qty)
    if qty.shape != (len(frame),) or qty.dtype.kind not in "iu" or (qty <= 0).any():
        raise ValueError("Expected positive stack sizes")
    lookup = memory.lookup(model["memory"], frame.item_id)
    inputs = pd.concat([design.reset_index(drop=True), lookup], axis=1)
    if not inputs.columns.is_unique or tuple(inputs) != FIELDS:
        raise ValueError("Feature mismatch")
    x = inputs.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite evidence")
    terms = {}
    for key in POLICIES:
        heads = model["heads"][key]
        estimates = {h: project(heads[h], x, h) for h in BOUNDS}
        hours = np.maximum(estimates["occupied"], 2 * estimates["pending"])
        gain = qty * frame.unit_profit.to_numpy() * estimates["gain"]
        damage = qty * frame.bid.to_numpy() * estimates["damage"]
        terms[key] = pd.DataFrame(
            {
                "gain_gp": gain,
                "loss_gp": damage,
                "hours": hours,
                "pending": estimates["pending"],
                "score": (gain - damage) / (hours + 0.25 * estimates["pending"]),
            }
        )
    return terms


def options(market, frame, estimator, capital, slots, *, fills=None):
    """Offer the same size ladder without extrapolating a personal ten-minute cap."""
    from ml.merchant.model import inputs
    from ml.roundtrip import selection

    if fills is not None or estimator.get("variant") not in POLICIES:
        raise ValueError("Choose a public direct-value policy")
    raw, indices, qty = selection.sizes(frame, capital, slots)
    if raw.empty:
        return pd.DataFrame()
    orders, design = inputs(market, raw, indices, qty)
    estimates_by_policy = estimates(estimator, orders, design, qty)
    values = estimates_by_policy[estimator["variant"]]
    result = orders[["ts", "item_id", "family", "buy_limit", "bid", "ask", "unit_profit"]].copy()
    result["qty"] = qty
    result["cost"] = qty * orders.bid.to_numpy()
    result["gp"] = values.gain_gp - values.loss_gp
    result["hours"] = values.hours
    result["p_pending"] = values.pending
    result["priority"] = values.score
    for name in ("profit_bars", "daily_sell_runs"):
        result[name] = design[name]
    return result
