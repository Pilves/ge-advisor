"""Portable conditional forecasts and price/rank controls for an evening board."""

import numpy as np
import pandas as pd

from ml.exported_trees import raw_score
from ml.overnight.menu import INPUTS, SLOTS
from ml.overnight.outcomes import HORIZON, TRAIN

SCHEMA = "overnight-v1"
HEADS = ("purchase", "held", "markdown")
FIXED = {"one": 1, "three": 3, "eight": 8}
ARMS = ("native", *FIXED, "ml_rank", "depth_only", "joint")


def validate(model):
    fit = model.get("fit", {})
    if (
        model.get("schema") != SCHEMA
        or model.get("features") != list(INPUTS)
        or set(model.get("heads", ())) != set(HEADS)
        or fit.get("captures") != list(TRAIN)
        or not isinstance(fit.get("cutoff"), int)
        or not 0 < fit.get("last_issue", 0) < fit["cutoff"] - HORIZON - 30
        or not fit["last_issue"] < fit.get("last_receipt", 0) < fit["cutoff"]
        or not 0 < fit.get("last_catalogue", 0) < fit["cutoff"]
    ):
        raise ValueError("Incompatible or undated overnight model")


def score(model, frame):
    validate(model)
    if not frame.ts.ge(model["fit"]["cutoff"]).all():
        raise ValueError("Cannot predict before the training cutoff")
    x = frame[list(INPUTS)].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite overnight inputs")
    values = {}
    for key in HEADS:
        raw = raw_score(model["heads"][key], x)
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite overnight scores")
        values[key] = np.exp(np.minimum(raw, 0))
    p = pd.DataFrame(values, index=frame.index)
    p["expected_gp"] = (
        frame.qty
        * p.purchase
        * ((1 - p.held) * frame.unit_profit - p.held * frame.bid * p.markdown)
    )
    return frame.join(p)


def pick(rows, arm):
    """Choose one fully funded board. Tie breaks prefer the native bid, then lower depth."""
    if arm not in ARMS:
        raise ValueError("Unknown overnight policy")
    if rows.empty:
        return rows
    if rows.capital.nunique() != 1 or rows.ts.nunique() != 1 or not rows.index.is_unique:
        raise ValueError("Need one dated, funded board")
    original = rows.loc[rows.native_pick & (rows.depth == 5)]
    if arm == "native":
        chosen = original
    elif arm in FIXED:
        choices = rows.loc[rows.native_pick & (rows.depth == FIXED[arm])]
        chosen = pd.concat([choices, original]).drop_duplicates("item_id")
    else:
        subset = rows if arm != "ml_rank" else rows.loc[rows.depth == 5]
        ranked = (
            subset.assign(alt=subset.depth != 5)
            .sort_values(
                ["expected_gp", "item_id", "alt", "depth"], ascending=[False, True, True, True]
            )
            .drop(columns="alt")
        )
        if arm == "depth_only":
            chosen = ranked.loc[ranked.native_pick].drop_duplicates("item_id")
        else:
            chosen = ranked.loc[ranked.expected_gp > 0].drop_duplicates("family").head(SLOTS)
    if arm in (*FIXED, "depth_only") and set(chosen.item_id) != set(original.item_id):
        raise ValueError("A price-only control changed the native items")
    if (
        len(chosen) > SLOTS
        or chosen.family.duplicated().any()
        or not ((chosen.qty > 0) & (chosen.qty <= 2 * chosen.buy_limit)).all()
        or (chosen.bid * chosen.qty > rows.capital.iloc[0] // SLOTS).any()
    ):
        raise ValueError("Overnight board violates a slot or allowance constraint")
    return chosen
