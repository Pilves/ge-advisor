"""Frozen paper test of early sell-price warnings (onset-v1, November 19, 2026).

All six latest observable sell bars must be above 97% of the current reference.
A hit also requires the unpublished pre-decision bar and the first five minutes
after the decision to clear that threshold, then a breach within minutes 5–30.
Labels concern bucket means, conditional on every required sell print being
observable. Individual trades, their sellers and actual order fills are unknown.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ml.selloff_data import BUCKET_S, HORIZON_S
from ml.split import DAY

VERSION = "onset-v1"
FREQUENCY_PRIOR = 20
# Expanding features for the general dip model must not change the frozen candidate.
FEATURES = [
    "log_price",
    "sell_pressure",
    "pressure_change",
    "momentum",
    "spread",
    "volatility",
    "log_sell_volume",
    "sell_volume_change",
    "past_low_ratio",
]
ID_COLUMNS = ["ts", "item_id", "reference_gp"]
OUTPUT_COLUMNS = [
    *ID_COLUMNS,
    "onset_probability",
    "onset_item_baseline",
    "onset_watch",
    "onset_baseline_watch",
]


def onset_labels(frame):
    """Return 1/0 for observable eligible windows and NaN for all other rows."""
    labels = pd.Series(np.nan, index=frame.index, name="onset")
    known = (
        frame.observed_history_clean.eq(True)
        & frame.blind_crossed.isin([0, 1])
        & frame.dumped.isin([0, 1])
        & frame.blind_known_ts.notna()
        & frame.outcome_known_ts.notna()
    )
    first = frame.first_cross_ts - frame.ts
    valid_cross = first.isin(range(0, HORIZON_S, BUCKET_S))
    complete = known & (frame.dumped.eq(0) | valid_cross)
    labels.loc[complete] = (
        frame.blind_crossed.eq(0) & frame.dumped.eq(1) & valid_cross & first.ge(BUCKET_S)
    )[complete].astype(float)
    return labels


def onset_forecasts(training_frame, candidates, cutoff):
    """Score eligible items using labels known strictly before cutoff.

    Returns None for insufficient training support. One paper watch per decision
    goes to the largest probability, with item ID breaking ties. Independently,
    the same budget goes to a historical item-frequency comparator. The returned
    frame's attrs record training support and the model version.
    """
    if (
        cutoff % HORIZON_S
        or (candidates.ts % HORIZON_S != 0).any()
        or (candidates.ts < cutoff).any()
    ):
        raise ValueError("Use aligned half-hour candidates at or after the training cutoff")
    if candidates.duplicated(["ts", "item_id"]).any():
        raise ValueError("Duplicate candidate item at a decision")
    # Only read labels from rows for which *both* target components had arrived.
    train = training_frame.loc[
        (training_frame.ts + HORIZON_S <= cutoff)
        & (training_frame.outcome_known_ts < cutoff)
        & (training_frame.blind_known_ts < cutoff)
    ].copy()
    train["onset"] = onset_labels(train)
    train = train[train.onset.notna()]
    y = train.onset.astype(int)
    decisions = train.ts.nunique()
    days = (train.ts // DAY).nunique()
    hits = int(y.sum())
    if decisions < 24 or days < 2 or hits < 50 or len(train) - hits < 200:
        return None

    eligible = candidates.loc[candidates.observed_history_clean.eq(True)].reset_index(drop=True)
    result = eligible[ID_COLUMNS].copy()
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=300))
    if not eligible.empty:
        with threadpool_limits(limits=1):
            model.fit(train[FEATURES], y)
            result["onset_probability"] = model.predict_proba(eligible[FEATURES])[:, 1]
        groups = train.groupby("item_id").onset.agg(["sum", "count"])
        prevalence = y.mean()
        prior = (groups["sum"] + FREQUENCY_PRIOR * prevalence) / (groups["count"] + FREQUENCY_PRIOR)
        result["onset_item_baseline"] = eligible.item_id.map(prior).fillna(prevalence)
        for score, flag in (
            ("onset_probability", "onset_watch"),
            ("onset_item_baseline", "onset_baseline_watch"),
        ):
            ranked = result.sort_values(["ts", score, "item_id"], ascending=[True, False, True])
            result[flag] = result.index.isin(ranked.drop_duplicates("ts").index)
    result = result.reindex(columns=OUTPUT_COLUMNS).astype(
        {"onset_watch": bool, "onset_baseline_watch": bool}
    )
    result.attrs.update(
        version=VERSION,
        training_cutoff=int(cutoff),
        training_rows=len(train),
        training_decisions=int(decisions),
        training_days=int(days),
        training_positives=hits,
    )
    return result
