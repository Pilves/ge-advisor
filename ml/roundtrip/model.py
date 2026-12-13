"""Portable predictions of executed volume, unsold exposure, markdown and slot time."""

import numpy as np
import pandas as pd

from ml.exported_trees import raw_score
from ml.roundtrip.features import FIELDS, design
from ml.roundtrip.outcomes import HORIZON

SCHEMA = "session-roundtrip-v1"
HEADS = ("arrive", "purchase", "complete", "inventory", "markdown", "linger", "pending", "sales")
EMPTY_HOURS = {"cross": 1 / 3, "queue": 1 / 6}


def bounds(name, execution):
    if name == "linger":
        return (0 if execution == "cross" else 1 / 12), 2 - EMPTY_HOURS[execution]
    return 0, 1


def project(head, x, name, execution):
    raw = raw_score(head, x)
    if name == "linger":
        return np.clip(raw, *bounds(name, execution))
    return np.exp(np.minimum(raw, 0.0))


def combine(y, qty, execution):
    """Convert conditional predictions to marginal units, time and event probabilities.

    Every buyer gets at least one unit. An order left with stock necessarily
    occupied the entire horizon. A sale with stock left can sell at most q-1 units.
    Apply these restrictions even where independently fitted heads disagree.
    """
    qty = np.asarray(qty, dtype=np.int64)
    arrive = y.arrive.to_numpy()
    bought = arrive * np.maximum(1 / qty, y.purchase.to_numpy())
    scale = bought / (y.complete + y.inventory).to_numpy()
    sold = scale * y.complete.to_numpy()
    held = scale * y.inventory.to_numpy()
    pending = np.clip(
        arrive * y.pending.to_numpy(),
        np.maximum(held, arrive - sold * qty),
        np.minimum(arrive, held * qty),
    )
    closed = arrive - pending
    # On a path with both events, at least one unit was sold and one remains.
    any_sale = np.clip(
        arrive * y.sales.to_numpy(),
        np.maximum(closed, (sold * qty - closed) / np.maximum(1, qty - 1)),
        np.minimum.reduce([arrive, sold * qty, closed + qty * (pending - held)]),
    )
    empty = EMPTY_HOURS[execution]
    hours = empty + arrive * y.linger.to_numpy()
    minimum = empty + closed * bounds("linger", execution)[0] + pending * (2 - empty)
    result = pd.DataFrame(
        {
            "sold": sold,
            "held": held,
            "markdown": y.markdown.to_numpy(),
            "hours": np.minimum(2, np.maximum(minimum, hours)),
            "p_buy": arrive,
            "p_sale": np.maximum(closed, any_sale),
            "p_closed": closed,
            "p_pending": pending,
        }
    )
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Non-finite round-trip forecast")
    return result


def validate(model):
    """Reject incompatible models and weights with a label beyond the claimed cutoff."""
    meta = model.get("fit", {})
    if (
        model.get("schema") != SCHEMA
        or set(model.get("heads", ())) != set(HEADS)
        or meta.get("execution") not in EMPTY_HOURS
        or meta.get("horizon", HORIZON) != HORIZON
        or not 0 <= meta.get("carry_minutes", 0) <= 120
        or not isinstance(meta.get("cutoff"), int)
    ):
        raise ValueError("Invalid round-trip model")
    if model.get("features") != list(FIELDS):
        raise ValueError("Wrong feature schema")
    if (
        "last_issue" in meta
        and meta["last_issue"] + HORIZON >= meta["cutoff"]
        or "last_receipt" in meta
        and meta["last_receipt"] >= meta["cutoff"]
    ):
        raise ValueError("Training labels cross the fit cutoff")


def predict(model, frame, prior, qty):
    """Expected fractions refer to a posted stack, including unsuccessful bids."""
    validate(model)
    if not frame.ts.ge(model["fit"]["cutoff"]).all():
        raise ValueError("Cannot grade an issue before the training cutoff")
    features = design(frame, prior, qty)
    if tuple(features) != FIELDS:
        raise ValueError("Wrong feature schema")
    x = features.to_numpy(dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Expected finite input features")
    execution = model["fit"]["execution"]
    result = pd.DataFrame(
        {name: project(model["heads"][name], x, name, execution) for name in HEADS}
    )
    return combine(result, qty, execution)


def value(frame, qty, predictions):
    """GP won on completed units less the after-tax markdown on residual stock."""
    revenue = frame.unit_profit.to_numpy() * predictions.sold.to_numpy()
    damage = frame.bid.to_numpy() * predictions.held.to_numpy() * predictions.markdown.to_numpy()
    return qty * (revenue - damage)
