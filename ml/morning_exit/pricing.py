"""Price every filled position from the original evening board and decision-time receipts."""

import numpy as np
import pandas as pd

from ml.exported_trees import raw_score
from ml.morning_exit import features
from ml.morning_exit.clock import DAY, SETTLE, SLOTS, START
from ml.morning_exit.ladder import LEVELS, RULES, STEPS, WINDOWS, rule_asks

SCHEMA = "morning-exit-v1"
HEADS = ("sold", "markdown")
DELTAS = (0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, None)  # None never leaves the default
LADDER = {"levels": list(LEVELS), "steps": STEPS, "windows": [list(w) for w in WINDOWS]}


def validate(weights):
    decision = weights.get("decision", {})
    heads = set(weights.get("heads", ()))
    inputs = weights.get("features", ())
    fit = weights.get("fit", {})
    if (
        weights.get("schema") != SCHEMA
        or weights.get("ladder") != LADDER
        or not inputs
        or not set(inputs) <= set(features.ALL)
        or len(set(inputs)) != len(inputs)
        or heads not in ({"sold", "markdown"}, {"value"})
        or decision.get("default") not in RULES
        or "delta" not in decision
        or isinstance(decision["delta"], bool)
        or decision["delta"] not in DELTAS
        or type(fit.get("cutoff")) is not int
        or fit.get("version") != "v2"
    ):
        raise ValueError("Incompatible morning weights")


def checked_board(weights, offers, bought, night, menu):
    """Match a single account's issued offers and require an eligible completed fit."""
    fit = weights["fit"]
    if (
        "fold" in fit
        or night.at % DAY != START
        or not 0 < fit.get("last_issue", 0) < fit["cutoff"] - SETTLE
        or not fit["last_issue"] < fit.get("last_receipt", 0) < fit["cutoff"] <= night.at
        or not 0 < fit.get("last_catalogue", 0) < fit["cutoff"]
    ):
        raise ValueError("Use a completed fit from before the evening board")
    if (
        not 0 < len(offers) <= SLOTS
        or not offers.index.is_unique
        or not menu.index.is_unique
        or not menu.ts.eq(night.at).all()
        or not offers.index.isin(menu.index).all()
        or not all(k in offers for k in menu)
        or not offers[list(menu)].equals(menu.loc[offers.index])
        or offers.item_id.duplicated().any()
        or offers.family.duplicated().any()
        or offers.capital.nunique() != 1
        or not ((offers.qty > 0) & (offers.qty <= 2 * offers.buy_limit)).all()
        or (offers.qty * offers.bid > offers.capital // SLOTS).any()
    ):
        raise ValueError("Expected distinct offers from one evening board")
    if isinstance(bought, pd.Series) and not bought.index.equals(offers.index):
        raise ValueError("Fill counts and offers have different indices")
    if not isinstance(bought, (pd.Series, np.ndarray)):
        bought = list(bought)
        if any(isinstance(v, (bool, np.bool_)) for v in bought):
            raise ValueError("Expected integer filled quantities")
    units = np.asarray(bought)
    if (
        units.shape != (len(offers),)
        or units.dtype.kind not in "iu"
        or (units < 0).any()
        or (units > offers.qty.to_numpy()).any()
    ):
        raise ValueError("Expected integer filled quantities within each offer")
    return units.astype(np.int64)


def predict(weights, table):
    """Predicted sold share, markdown share and value per GP of cost for every ladder level."""
    validate(weights)
    n, levels, _ = table.x.shape
    x = table.columns(weights["features"]).reshape(n * levels, -1)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite pricing inputs")
    if "value" in weights["heads"]:
        value = raw_score(weights["heads"]["value"], x).reshape(n, levels)
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite price predictions")
        return dict(value=value)
    sold = np.clip(raw_score(weights["heads"]["sold"], x), 0, 1).reshape(n, levels)
    markdown = np.maximum(raw_score(weights["heads"]["markdown"], x), 0).reshape(n, levels)
    value = table.margin * sold - markdown
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite price predictions")
    return dict(sold=sold, markdown=markdown, value=value)


def default_level(table, rule):
    """Ladder index of the fixed rule's ask for each position."""
    ask = rule_asks(table.asks, table.valid)[:, RULES.index(rule)]
    match = table.distinct & (table.asks == ask[:, None])
    if not (match.sum(axis=1) == 1).all():
        raise ValueError("A fixed rule left the ladder")
    return match.argmax(axis=1)


def decide(table, value, rule, delta):
    """Keep the default level unless another level's predicted value beats it by `delta`.

    Ties in predicted value go to the default, then to the higher ask.
    """
    if rule not in RULES or isinstance(delta, bool) or delta not in DELTAS:
        raise ValueError("Unknown fixed rule or switch threshold")
    if value.shape != table.asks.shape or not np.isfinite(value).all():
        raise ValueError("Need one finite score per candidate ask")
    rows = np.arange(len(value))
    default = default_level(table, rule)
    if delta is None:
        return default, default
    scored = np.where(table.distinct, value, -np.inf)
    top = scored.max(axis=1)
    tied = scored == top[:, None]
    highest = np.where(tied, table.asks, -1).argmax(axis=1)
    best = np.where(tied[rows, default], default, highest)
    switch = (top - scored[rows, default] >= delta) & (best != default)
    return np.where(switch, best, default), default


def quote(weights, offers, bought, night, menu, exempt, *, delta="weights", default="weights"):
    """One ask per offer. Offers that bought nothing are returned unlisted at the planned ask."""
    validate(weights)
    rule = weights["decision"]["default"] if default == "weights" else default
    delta = weights["decision"]["delta"] if delta == "weights" else delta
    bought = checked_board(weights, offers, bought, night, menu)
    table = features.build(offers, bought, night, menu, exempt)
    scores = predict(weights, table)
    level, base = decide(table, scores["value"], rule, delta)
    rows = np.arange(len(offers))
    listed = bought > 0
    result = pd.DataFrame(
        dict(
            item_id=offers.item_id.to_numpy(),
            bought=bought,
            listed=listed,
            planned_ask=table.asks[:, 0],
            default_level=np.array(LEVELS)[base],
            default_ask=table.asks[rows, base],
            level=np.where(listed, np.array(LEVELS)[level], "unfilled"),
            ask=np.where(listed, table.asks[rows, level], table.asks[:, 0]),
            switched=listed & (level != base),
            value=scores["value"][rows, level],
            default_value=scores["value"][rows, base],
        ),
        index=offers.index,
    )
    for head in ("sold", "markdown"):
        if head in scores:
            result[head] = scores[head][rows, level]
    return result
