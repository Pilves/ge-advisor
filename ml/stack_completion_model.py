"""Estimate the probability that a posted sell stack sells in full and clears within two hours."""

import math
from numbers import Integral
from typing import NamedTuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ge_advisor import quality
from ge_advisor.config import Config
from ge_advisor.engine.fill import touch_volume
from ge_advisor.engine.model import Bucket
from ge_advisor.engine.shadow import BUCKET_5M, FIVE_KNOWN_S

WINDOW = 12
CONFIG = Config()


class Features(NamedTuple):
    log_touch_per_unit: float
    log_qty: float
    log_relative_ask: float
    reaching_fraction: float


def features(conn, ts, item_id, ask, qty):
    """Return four placement-time predictors, or None when the public buyer tape is unsupported."""
    if not all(
        isinstance(v, Integral) and not isinstance(v, bool) and v > 0
        for v in (ts, item_id, ask, qty)
    ):
        return None
    ts, item_id, ask, qty = map(int, (ts, item_id, ask, qty))
    last = (ts - FIVE_KNOWN_S) // BUCKET_5M * BUCKET_5M
    first = max(CONFIG.model_epoch, last - (WINDOW - 1) * BUCKET_5M)
    if last < first:
        return None
    # A final fetch_log row represents the latest retained response. A late re-fetch cannot
    # prove that the same contents were present at an earlier placement.
    counts = conn.execute(
        "SELECT ts,n_items FROM fetch_log WHERE endpoint='5m' AND ts BETWEEN ? AND ? "
        "AND ts % ?=0 AND fetched_at>=ts+? AND fetched_at<? "
        "AND http_status=200 AND n_items>0 AND revised=0 ORDER BY ts",
        (CONFIG.model_epoch, last, BUCKET_5M, BUCKET_5M, ts),
    ).fetchall()
    rejected = quality.flag_suspects(counts, CONFIG.suspect_share)
    admitted = {t for t, _ in counts if t >= first and t not in rejected}
    funded = []
    for t, high, vol in conn.execute(
        "SELECT ts,avg_high,high_vol FROM bucket_5m WHERE item_id=? "
        "AND ts BETWEEN ? AND ? ORDER BY ts",
        (item_id, first, last),
    ):
        if (
            t in admitted
            and high is not None
            and math.isfinite(high)
            and high > 0
            and vol
            and vol > 0
        ):
            funded.append(Bucket(t, high, vol, None, 0))
    if len(funded) < 6 or ts - (funded[-1].ts + BUCKET_5M) > 3 * BUCKET_5M:
        return None
    _, units = touch_volume(funded, ask, ask)
    return Features(
        math.log1p(units / qty),
        math.log1p(qty),
        math.log(ask / funded[-1].avg_high),
        sum(b.avg_high >= ask for b in funded) / len(funded),
    )


def fit(cases):
    """Fit both arms on the same unique (offer_id, placement features, resolved 0/1) cases.

    The caller selects only earlier cases whose entire outcome is known at fit time.
    Unknown labels and unsupported market tapes do not train either arm.
    """
    seen = set()
    values, labels = [], []
    for offer_id, row, label in cases:
        if offer_id in seen:
            raise ValueError("Duplicate owner offer in stack training")
        seen.add(offer_id)
        if row is None or label is None:
            continue
        if label not in (0, 1) or len(row) != len(Features._fields) or not np.isfinite(row).all():
            raise ValueError("Expected four finite placement features and a binary outcome")
        values.append(row)
        labels.append(int(label))
    if len(set(labels)) < 2:
        return None
    design = np.array(values, dtype=float)
    fitted = {}
    with threadpool_limits(limits=1):
        for name, cols in (("pace", 1), ("model", design.shape[1])):
            pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
            fitted[name] = pipeline.fit(design[:, :cols], labels)
    return fitted


def predict(models, row):
    """Return paired probabilities for the same ticket; None delegates to the caller's fallback."""
    if models is None or row is None:
        return None
    x = np.asarray(row, dtype=float).reshape(1, -1)
    if x.shape[1] != len(Features._fields) or not np.isfinite(x).all():
        raise ValueError("Expected four finite placement features")
    return {
        name: float(model.predict_proba(x[:, : model.n_features_in_])[0, 1])
        for name, model in models.items()
    }
