"""Finite-horizon entry scores on already observed, fundable order menus."""

import hashlib
import json
from numbers import Integral

import numpy as np
import pandas as pd

from ml.exported_trees import raw_score
from ml.merchant import memory
from ml.merchant.model import inputs
from ml.resale import model as resale
from ml.roundtrip import selection
from ml.roundtrip.market import HOUR, STEP
from ml.roundtrip.outcomes import HORIZON

SCHEMA = "slot-time-v1"
PIN = "2f0d79ab5cc700fdcc647f7e6f3579c917556b2ed3bb08d3a703b67d2a5e80f3"
SCREENS = HOUR // STEP
DEADLINES = np.arange(1, SCREENS)
COLUMNS = tuple(f"free_{k * STEP // 60}" for k in DEADLINES)
POLICIES = ("hourly", "profit", "mean", "release")


def validate(estimator):
    fit = estimator.get("fit", {})
    if (
        estimator.get("schema") != SCHEMA
        or estimator.get("features") != list(resale.FIELDS)
        or estimator.get("step") != STEP
        or set(estimator.get("heads", ())) != set(COLUMNS)
        or fit.get("scales") != [0.5, 1.0]
        or fit.get("horizon") != HORIZON
        or not isinstance(fit.get("cutoff"), int)
        or not 0 < fit.get("last_issue", 0) < fit["cutoff"] - HORIZON
        or not fit["last_issue"] < fit.get("last_receipt", 0) < fit["cutoff"]
        or not fit.get("orders", 0) > 0
    ):
        raise ValueError("Invalid release model or training clock")


def load(weights, reference, *, expected=None):
    raw = weights.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Unexpected release weights")
    estimator = json.loads(raw)
    validate(estimator)
    original = reference.read_bytes()
    if hashlib.sha256(original).hexdigest() != estimator.get("reference"):
        raise ValueError("Mismatched repriced weights")
    base = json.loads(original)
    resale.validate(base)
    if estimator["fit"] != base["fit"]:
        raise ValueError("Use identical underlying training orders")
    return estimator, base


def probabilities(estimator, x):
    """Estimate the CDF of the first free screen, including empty cancellations."""
    validate(estimator)
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(resale.FIELDS) or not np.isfinite(x).all():
        raise ValueError("Invalid release inputs")
    values = np.column_stack([raw_score(estimator["heads"][name], x) for name in COLUMNS])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite release predictions")
    return np.maximum.accumulate(np.clip(values, 0.0, 1.0), axis=1)


def deterministic(hours):
    """CDF under the approximation that the mean occupied time is exact."""
    duration = np.asarray(hours, dtype=float)
    if (
        duration.ndim != 1
        or not np.isfinite(duration).all()
        or (duration < STEP / HOUR).any()
        or (duration > HORIZON / HOUR).any()
    ):
        raise ValueError("Expected bounded occupied hours")
    return (duration[:, None] <= DEADLINES / SCREENS).astype(float)


def continuation(gp, cdf, families, costs, capital, slots, chances):
    """Value each possible first order using only the menu that is visible now.

    V[j] is the average gain per slot on a fresh board with j screens left.
    Releasing with k screens elapsed gives V[j-k]. GP already includes the
    two-hour terminal mark, even for an order that cannot be replaced in time.
    """
    gp = np.asarray(gp, dtype=float)
    cdf = np.asarray(cdf, dtype=float)
    costs = np.asarray(costs)
    families = np.asarray(families)
    if (
        not isinstance(chances, Integral)
        or not 1 <= chances <= SCREENS
        or not isinstance(slots, Integral)
        or not 1 <= slots <= 8
        or not isinstance(capital, Integral)
        or capital < 1
        or gp.ndim != 1
        or families.shape != gp.shape
        or costs.shape != gp.shape
        or costs.dtype.kind not in "iu"
        or (costs <= 0).any()
        or cdf.shape != (len(gp), len(DEADLINES))
        or not np.isfinite(gp).all()
        or not np.isfinite(cdf).all()
        or (cdf < 0).any()
        or (cdf > 1).any()
        or (np.diff(cdf, axis=1) < 0).any()
    ):
        raise ValueError("Invalid release distribution, budget or entry horizon")
    mass = np.diff(cdf, axis=1, prepend=0.0)
    value = np.zeros(chances)
    score = gp.copy()
    for remaining in range(1, chances):
        picks = selection.optimize(families, costs, score, capital, slots)
        value[remaining] = score[list(picks)].sum() / slots
        extra = mass[:, :remaining] @ value[remaining:0:-1]
        # Never rescue a negative wager with hypothetical future orders.
        score = np.where(gp > 0, gp + extra, gp)
    return score


def rank(menu, capital, slots, chances):
    if menu.empty:
        return menu
    if menu.ts.nunique() != 1 or menu.duplicated(["item_id", "qty"]).any():
        raise ValueError("Use one distinct menu per ranking")
    result = menu.copy()
    args = (menu.family.to_numpy(), menu.cost.to_numpy(), capital, slots, chances)
    gp = menu.profit.to_numpy()
    result["release"] = continuation(gp, menu.loc[:, list(COLUMNS)].to_numpy(), *args)
    result["mean"] = continuation(gp, deterministic(menu.hours), *args)
    return result


def proposals(market, frame, estimator, base, capital, slots):
    """Build the same item and size ladder used by the earlier repriced ranker."""
    if frame.empty:
        return pd.DataFrame()
    validate(estimator)
    resale.validate(base)
    if base["fit"] != estimator["fit"] or not frame.ts.ge(estimator["fit"]["cutoff"]).all():
        raise ValueError("Incompatible model dates")
    raw, indices, qty = selection.sizes(frame, capital, slots)
    if raw.empty:
        return pd.DataFrame()
    orders, design = inputs(market, raw, indices, qty)
    terms = resale.estimates(base, orders, design, qty)["repriced"]
    past = memory.lookup(base["memory"], orders.item_id)
    matrix = pd.concat([design.reset_index(drop=True), past], axis=1)
    if tuple(matrix) != resale.FIELDS:
        raise ValueError("Unexpected release feature order")
    forecasts = probabilities(estimator, matrix.to_numpy(dtype=float))
    actions = orders[["ts", "item_id", "family", "buy_limit", "bid", "ask", "unit_profit"]].copy()
    actions["qty"] = qty
    actions["cost"] = qty * orders.bid.to_numpy()
    actions["profit"] = terms.gain_gp - terms.loss_gp
    actions["hours"] = terms.hours
    actions["p_pending"] = terms.pending
    actions["hourly"] = terms.score
    actions["profit_bars"] = design.profit_bars.to_numpy()
    actions["daily_sell_runs"] = design.daily_sell_runs.to_numpy()
    actions[list(COLUMNS)] = forecasts
    if (actions.qty > actions.buy_limit).any():
        raise ValueError("Oversized order in release menu")
    return actions
