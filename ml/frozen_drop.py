"""Read-only hourly session drop estimator for a dated engine ItemData."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ge_advisor.engine.model import ItemData

HOUR = 3600
CUTOFF = 1794355200  # 2026-11-11 00:00 UTC
SCHEMA = "session-drop-before-20261111-v1"
ARTIFACT = Path(__file__).with_name("artifacts") / "session-drop-20261111.json"
WEIGHT_SHA256 = "44e934dde5d7023667405592641c6c93b2460bd83a30a31908a13f37b22dd903"
FEATURES = ("log_change", "absolute_log_change", "log_spread", "seller_share")


def feature_block(low, sell, high, buy):
    """Six dated consecutive hourly rows, one column per item, oldest first."""
    valid = (
        np.isfinite(low)
        & np.isfinite(high)
        & np.isfinite(sell)
        & np.isfinite(buy)
        & (low > 0)
        & (high > 0)
        & (sell > 0)
        & (buy > 0)
    ).all(axis=0) & (low[-1] >= 100)
    ids = np.flatnonzero(valid)
    lows, sells, highs, buys = (a[:, ids] for a in (low, sell, high, buy))
    features = np.column_stack(
        (
            np.log(lows[-1] / lows[0]),
            np.abs(np.diff(np.log(lows), axis=0)).mean(axis=0),
            np.median(np.log(highs / lows), axis=0),
            sells.sum(axis=0) / (sells.sum(axis=0) + buys.sum(axis=0)),
        )
    )
    return ids, features


@dataclass(frozen=True)
class FrozenDrop:
    weights: tuple[float, ...]
    intercept: float

    def probability(self, item: ItemData, decision_ts: int) -> float | None:
        """Risk of a 3% decline from the reference on either next two hourly seller bars."""
        if type(decision_ts) is not int or decision_ts < CUTOFF or decision_ts % HOUR:
            return None
        needed = tuple(range(decision_ts - 7 * HOUR, decision_ts - HOUR, HOUR))
        if item.baseline_ts is None or not item.baseline_ts.issuperset(needed):
            return None
        rows = {bar.ts: bar for bar in item.baseline if bar.ts in needed}
        if len(rows) != len(needed):
            return None
        fields = ("avg_low", "low_vol", "avg_high", "high_vol")
        matrices = [
            np.asarray([getattr(rows[t], field) for t in needed], dtype=float).reshape(6, 1)
            for field in fields
        ]
        _, features = feature_block(*matrices)
        if not len(features):
            return None
        logit = float(features[0] @ self.weights + self.intercept)
        return math.exp(-float(np.logaddexp(0.0, -logit)))


def load_drop(path: Path = ARTIFACT, *, allow_reconstruction: bool = False) -> FrozenDrop | None:
    """Load a frozen public-market-time reconstruction. Strict receipt-time callers abstain."""
    if not allow_reconstruction:
        return None
    try:
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != WEIGHT_SHA256:
            return None
        doc = json.loads(data)
        weights = tuple(doc["weights"])
        intercept = doc["intercept"]
        if (
            doc["schema"] != SCHEMA
            or doc["cutoff"] != CUTOFF
            or tuple(doc["features"]) != FEATURES
            or doc["last_label_publication"] + 4 * HOUR >= CUTOFF
            or len(weights) != len(FEATURES)
            or not all(math.isfinite(x) for x in (*weights, intercept))
        ):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return FrozenDrop(weights, intercept)
