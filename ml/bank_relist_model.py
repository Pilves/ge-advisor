"""Estimate the additional fraction of a banked lot sold by listing one clock sooner."""

import math

import numpy as np
from sklearn.linear_model import Ridge

from ge_advisor.engine.shadow import FIVE_KNOWN_S
from ge_advisor.engine.tax import net_proceeds

BUCKET = 300
HALF_HOUR = 1800
SCHEMA = "banked-original-ask-relist-v1"
FEATURES = (
    "recent_fill_fraction",
    "earlier_fill_fraction",
    "recent_total_flow",
    "earlier_total_flow",
    "recent_price_to_ask",
    "earlier_price_to_ask",
    "last_price_to_ask",
    "age_last_buyer_bucket",
    "recent_active_buckets",
    "log_notional",
)


def lot_features(ts, item_id, bid, ask, qty, records, receipts, exempt=False):
    """Return causal predictors and the lower of unit cost and after-tax last seller price."""
    if min(bid, ask, qty) <= 0:
        raise ValueError("Held lots require positive unit cost, ask and quantity")
    newest = (ts - FIVE_KNOWN_S - 1) // BUCKET * BUCKET
    grid = range(newest - 23 * BUCKET, newest + BUCKET, BUCKET)
    high = []
    last_low = None
    for start in grid:
        when = receipts.get(start)
        if when is None or when < start + BUCKET or when >= ts:
            return None
        bar = records.get((item_id, start))
        if bar is None:
            continue
        if bar.low:
            last_low = int(math.floor(bar.low.price))
        if bar.high:
            high.append((start, bar.high.price, bar.high.volume))
    if not high or last_low is None:
        return None

    last_start, last_high, _ = high[-1]

    def side(samples, periods):
        volume = sum(v for _, _, v in samples)
        matching = sum(v // 2 for _, p, v in samples if p >= ask)
        vwap = sum(p * v for _, p, v in samples) / volume if volume else last_high
        return (
            min(1.0, matching / (periods * qty)),
            math.log1p(volume / (periods * qty)),
            math.log(vwap / ask),
        )

    boundary = newest - 5 * BUCKET
    recent = [row for row in high if row[0] >= boundary]
    earlier = [row for row in high if row[0] < boundary]
    rf, rv, rp = side(recent, 1)
    ef, ev, ep = side(earlier, 3)
    values = (
        rf,
        ef,
        rv,
        ev,
        rp,
        ep,
        math.log(last_high / ask),
        (newest - last_start) / BUCKET,
        len(recent),
        math.log(bid * qty),
    )
    mark = min(bid, net_proceeds(last_low, exempt))
    return dict(zip(FEATURES, values, strict=True)), mark


def fit(rows, cutoff):
    use = rows.loc[rows.known_at.lt(cutoff)].copy()
    if use.empty or (use.decision + 2 * HALF_HOUR > use.known_at).any():
        raise ValueError("No verifiable mature training decisions")
    x = use[list(FEATURES)].to_numpy(dtype=float)
    y = (use.now_units - use.later_units).to_numpy(dtype=float) / use.held
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.max(np.abs(y)) > 1:
        raise ValueError("Invalid training features or fractions")
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    ridge = Ridge(alpha=10, solver="svd").fit((x - center) / scale, y)
    return dict(
        schema=SCHEMA,
        features=list(FEATURES),
        cutoff=cutoff,
        rows=len(use),
        last_label_receipt=int(use.known_at.max()),
        center=center.tolist(),
        scale=scale.tolist(),
        coef=ridge.coef_.tolist(),
        intercept=float(ridge.intercept_),
    )


def predict_fraction(model, values):
    if model["schema"] != SCHEMA or model["features"] != list(FEATURES):
        raise ValueError("Incompatible relisting model")
    raw = model["intercept"] + sum(
        coef * (values[key] - mean) / scale
        for key, coef, mean, scale in zip(
            FEATURES, model["coef"], model["center"], model["scale"], strict=True
        )
    )
    return min(1.0, max(-1.0, raw))


def predict_increment(model, ts, item_id, bid, ask, qty, records, receipts, exempt=False):
    """Signed expected GP from moving a single half-hour ask one slot earlier."""
    if ts < model["cutoff"]:
        raise ValueError("Model training cutoff is after the decision")
    inputs = lot_features(ts, item_id, bid, ask, qty, records, receipts, exempt)
    if inputs is None:
        return None
    values, mark = inputs
    return predict_fraction(model, values) * qty * (net_proceeds(ask, exempt) - mark)
