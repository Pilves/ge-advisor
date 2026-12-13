"""Score matched order sizes with any fitted subset and with the complete pool."""

import hashlib
import json

import numpy as np
import pandas as pd

from ml.merchant import memory
from ml.merchant.model import inputs
from ml.merchant_groups import groups
from ml.resale import model as resale
from ml.roundtrip import selection


def load(reference, folder, masks):
    """Every candidate must use the same observations and the same feature definitions."""
    raw = reference.read_bytes()
    base = json.loads(raw)
    resale.validate(base)
    ref = hashlib.sha256(raw).hexdigest()
    if not masks or len(set(masks)) != len(masks):
        raise ValueError("Choose distinct subsets")
    fitted = {}
    checks = {"reference": ref}
    training = None
    for m in masks:
        key = groups.key(m)
        raw = (folder / (key + ".json")).read_bytes()
        v = json.loads(raw)
        meta = v["training"]
        if training is None:
            training = meta
        if (
            v["schema"] != "repriced-groups-v1"
            or v["mask"] != m
            or v["features"] != list(groups.fields(m))
            or v["groups"] != groups.included(m)
            or set(v["heads"]) != set(resale.BOUNDS)
            or meta != training
            or meta["reference"] != ref
            or meta["cutoff"] != base["fit"]["cutoff"]
            or meta["orders"] != base["fit"]["orders"]
            or (m == groups.ALL and v["heads"] != base["heads"]["repriced"])
        ):
            raise ValueError("Incompatible or unverified group model")
        checks[key] = hashlib.sha256(raw).hexdigest()
        fitted[m] = v
    return base, fitted, checks


def matrix(base, orders, design):
    """Only numeric evidence enters trees. The item ID looks up the dated prior."""
    if not orders.ts.ge(base["fit"]["cutoff"]).all():
        raise ValueError("Use evidence from after training")
    lookup = memory.lookup(base["memory"], orders.item_id)
    data = pd.concat([design.reset_index(drop=True), lookup], axis=1)
    if (
        len(data) != len(orders)
        or tuple(data) != resale.FIELDS
        or not np.isfinite(data.to_numpy(dtype=float)).all()
    ):
        raise ValueError("Unexpected grouped inputs")
    return data


def terms(candidate, data, spread, costs):
    """Gain and damage have the same caps and denomination as the earlier experiment."""
    x = data.loc[:, candidate["features"]].to_numpy(dtype=float)
    heads = candidate["heads"]
    y = {k: resale.project(heads[k], x, k) for k in resale.BOUNDS}
    gp = spread * y["gain"] - costs * y["damage"]
    occupied = np.maximum(y["occupied"], 2 * y["pending"])
    return gp, occupied, y["pending"]


def scores(fitted, data, spread, costs):
    result = {}
    total_gp = np.zeros(len(data))
    total_hours = np.zeros(len(data))
    for mask, candidate in sorted(fitted.items()):
        gp, occupied, pending = terms(candidate, data, spread, costs)
        duration = occupied + 0.25 * pending
        result[groups.key(mask)] = gp / duration
        total_gp += gp
        total_hours += duration
    if set(fitted) == set(groups.MASKS):
        result["pool"] = total_gp / total_hours
    return pd.DataFrame(result)


def candidates(market, frame, base, capital, slots):
    """Keep pricing, sizing, family exclusions and integer GP costs fixed."""
    if frame.empty:
        return pd.DataFrame(columns=["ts"]), pd.DataFrame(columns=resale.FIELDS)
    raw, indices, qty = selection.sizes(frame, capital, slots)
    if raw.empty:
        return pd.DataFrame(columns=["ts"]), pd.DataFrame(columns=resale.FIELDS)
    orders, design = inputs(market, raw, indices, qty)
    data = matrix(base, orders, design)
    actions = orders[["ts", "item_id", "family", "buy_limit", "bid", "ask", "unit_profit"]].copy()
    actions["qty"] = qty
    actions["cost"] = qty * orders.bid.to_numpy()
    return actions, data


def action_table(market, frame, base, fitted, capital, slots):
    actions, data = candidates(market, frame, base, capital, slots)
    if actions.empty:
        return actions
    spread = actions.qty.to_numpy() * actions.unit_profit.to_numpy()
    prediction = scores(fitted, data, spread, actions.cost.to_numpy())
    return pd.concat([actions, prediction], axis=1)


def as_estimator(base, candidate):
    """Reuse the paper planner by expressing splits in its original feature order.

    Each split still reads the same named input. Unused columns have no effect.
    The original model and its other pricing policy remain untouched.
    """
    resale.validate(base)
    mask = candidate["mask"]
    if (
        candidate["features"] != list(groups.fields(mask))
        or candidate["training"]["cutoff"] != base["fit"]["cutoff"]
        or candidate["training"]["orders"] != base["fit"]["orders"]
        or set(candidate["heads"]) != set(resale.BOUNDS)
    ):
        raise ValueError("Incompatible training sample or features")
    columns = [resale.FIELDS.index(k) for k in candidate["features"]]

    def translate(node):
        if len(node) == 1:
            return node.copy()
        if len(node) != 4 or type(node[0]) is not int or not 0 <= node[0] < len(columns):
            raise ValueError("Invalid feature index for this group")
        return [columns[node[0]], *node[1:]]

    converted = {
        label: {
            **head,
            "trees": [[translate(node) for node in tree] for tree in head["trees"]],
        }
        for label, head in candidate["heads"].items()
    }
    return {
        **base,
        "variant": "repriced",
        "heads": {**base["heads"], "repriced": converted},
    }
