"""Portable refits with an explicit feature contract and the same conditional outcomes."""

import numpy as np
import pandas as pd

from ml.merchant import memory, signals
from ml.roundtrip import features, selection
from ml.roundtrip import model as base
from ml.roundtrip.outcomes import HORIZON

SCHEMA = "merchant-v1"
VARIANTS = ("charts", "memory", "combined")


def fields(variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown merchant model")
    chart_fields = () if variant == "memory" else signals.FIELDS
    history_fields = () if variant == "charts" else memory.FIELDS
    return features.FIELDS + chart_fields + history_fields


def validate(model):
    fit = model.get("fit", {})
    variant = model.get("variant")
    if (
        model.get("schema") != SCHEMA
        or model.get("features") != list(fields(variant))
        or set(model.get("heads", ())) != set(base.HEADS)
        or fit.get("execution") != "queue"
        or fit.get("carry_minutes") != 15
        or fit.get("horizon") != HORIZON
        or not isinstance(fit.get("cutoff"), int)
        or not 0 < fit.get("last_issue", 0) < fit["cutoff"] - HORIZON
        or not fit["last_issue"] < fit.get("last_receipt", 0) < fit["cutoff"]
        or not isinstance(model.get("memory"), dict)
        or (variant == "charts" and model["memory"])
    ):
        raise ValueError("Incompatible or undated merchant model")


def inputs(market, frame, indices, qty, *, charts=True):
    """Reuse quote-level work across the sizing ladder."""
    proposals = frame.iloc[indices].reset_index(drop=True)
    prior = features.evidence(market, frame)
    standard = features.design(proposals, prior.iloc[indices], qty)
    if charts:
        observations = signals.evidence(market, frame)
        chart = signals.design(observations.iloc[indices], qty)
        standard = pd.concat([standard, chart], axis=1)
    return proposals, standard


def predict(model, frame, design, qty):
    validate(model)
    if not frame.ts.ge(max(model["fit"]["cutoff"], model.get("table_as_of", 0))).all():
        raise ValueError("Cannot predict before the training cutoff")
    if model["variant"] != "charts":
        past = memory.lookup(model["memory"], frame.item_id)
        design = pd.concat([design.reset_index(drop=True), past], axis=1)
    if len(frame) != len(qty) or len(design) != len(qty) or not design.columns.is_unique:
        raise ValueError("Inconsistent action matrix")
    x = design[model["features"]].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite merchant evidence")
    heads = {name: base.project(model["heads"][name], x, name, "queue") for name in base.HEADS}
    return base.combine(pd.DataFrame(heads), qty, "queue")


def actions(market, model, frame, predictions, qty, fills):
    """Keep pricing, sizing, owner adjustment and inventory charge fixed."""
    cols = ["ts", "item_id", "family", "buy_limit", "bid", "ask", "unit_profit"]
    orders = frame[cols].reset_index(drop=True)
    orders["qty"] = qty
    orders["cost"] = qty * orders.bid.to_numpy()
    orders["gp"] = base.value(frame, qty, predictions)
    orders["rate"] = orders.gp.to_numpy() / predictions.hours.to_numpy()
    orders["rule"] = selection.native_ranks(frame, qty, np.iinfo(np.int64).max)
    joined = pd.concat([orders, predictions], axis=1)
    return selection.prioritize(market, joined, model, fills)


def options(market, frame, model, capital, slots, *, fills=None):
    """A drop-in offline paper planner for a selected feature set."""
    raw, indices, qty = selection.sizes(frame, capital, slots)
    if raw.empty:
        return pd.DataFrame()
    proposals, design = inputs(market, raw, indices, qty, charts=model["variant"] != "memory")
    y = predict(model, proposals, design, qty)
    result = actions(market, model, proposals, y, qty, fills)
    if model["variant"] != "memory":
        for key in ("profit_bars", "loss_after_touch", "daily_sell_runs", "tick_room"):
            result[key] = design[key].to_numpy()
    return result
