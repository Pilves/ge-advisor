"""Paper-only ranking of confirmable onset-v1 price drops (coverage-v1).

A confirmable hit needs sell prints in the blind bar and all six future bars.
Train the observation model on clocks whose entire public feed had arrived,
including items with no target print. An item without all required prints has
unknown onset, even though it can no longer produce a confirmable hit.
"""

import argparse
import json
from datetime import UTC, date, datetime, time
from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ml.selloff import rate
from ml.selloff_data import BUCKET_S, HORIZON_S, MODEL_EPOCH, _fetches, _outcome_time
from ml.selloff_onset import onset_forecasts, onset_labels
from ml.snapshots import open_snapshot
from ml.split import DAY

VERSION = "coverage-v1"
ITEM_PRIOR = 20
COVERAGE_FEATURES = ["log_sell_volume", "spread", "volatility"]
WATCHES = ("coverage_watch", "coverage_baseline_watch", "onset_watch", "onset_baseline_watch")


def prepare_coverage_training(market_path, frame):
    """Attach the first time complete item observation could be judged for each clock.

    The frame must be from this immutable snapshot. Reuse the blind and six-bar
    final-vintage/quality checks used to build its target prices. A missing
    market feed makes the clock ungradable for every item.
    """
    with open_snapshot(Path(market_path), market_only=True) as conn:
        fetches = _fetches(conn, MODEL_EPOCH, 2**63 - 1)
    blind, future = {}, {}
    for ts in frame.ts.unique():
        ts = int(ts)
        blind[ts] = _outcome_time(fetches, ts - BUCKET_S, ts - BUCKET_S)
        future[ts] = _outcome_time(fetches, ts, ts + HORIZON_S - BUCKET_S)
    for component, times in (("blind_known_ts", blind), ("outcome_known_ts", future)):
        observed = frame.loc[frame[component].notna()]
        if not observed[component].eq(observed.ts.map(times)).all():
            raise ValueError("Target timestamps differ from the supplied market snapshot")
    mature = {t: max(blind[t], future[t]) for t in blind if None not in (blind[t], future[t])}
    return frame.assign(coverage_known_ts=frame.ts.map(mature))


def coverage_watches(training, candidates, cutoff):
    """Score forecast-time candidates without reading their targets.

    Use prepare_coverage_training on the training frame; candidates need only
    existing onset-v1 features. Return None if onset-v1 lacks training support.
    One watch per clock per rule, with smallest item ID breaking an exact tie.
    """
    result = onset_forecasts(training, candidates, cutoff)
    if result is None:
        return None
    train = training.loc[
        training.observed_history_clean.eq(True)
        & (training.ts + HORIZON_S <= cutoff)
        & (training.coverage_known_ts < cutoff)
    ].copy()
    train["covered"] = onset_labels(train).notna()
    if train.empty:
        return None
    # A feature-only logistic probability centers 20 pseudo-observations;
    # item-specific past successes and failures then update that estimate.
    eligible = candidates.loc[candidates.observed_history_clean.eq(True)].reset_index(drop=True)
    freq = train.groupby("item_id").covered.agg(["sum", "count"])
    prevalence = float(train.covered.mean())
    result["coverage_item_frequency"] = (
        eligible.item_id.map(freq["sum"]).fillna(0) + ITEM_PRIOR * prevalence
    ) / (eligible.item_id.map(freq["count"]).fillna(0) + ITEM_PRIOR)
    probability = pd.Series(prevalence, index=eligible.index)
    if not eligible.empty and train.covered.nunique() > 1:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=300))
        with threadpool_limits(limits=1):
            model.fit(train[COVERAGE_FEATURES], train.covered)
            probability = model.predict_proba(eligible[COVERAGE_FEATURES])[:, 1]
    result["coverage_probability"] = (
        eligible.item_id.map(freq["sum"]).fillna(0) + ITEM_PRIOR * probability
    ) / (eligible.item_id.map(freq["count"]).fillna(0) + ITEM_PRIOR)
    for conditional, joint, flag in (
        ("onset_probability", "joint_onset_probability", "coverage_watch"),
        ("onset_item_baseline", "joint_item_probability", "coverage_baseline_watch"),
    ):
        result[joint] = result.coverage_probability * result[conditional]
        order = result.sort_values(["ts", joint, "item_id"], ascending=[True, False, True])
        result[flag] = result.index.isin(order.drop_duplicates("ts").index)
    result.attrs.update(
        onset_version=result.attrs["version"],
        version=VERSION,
        coverage_training_rows=len(train),
        coverage_training_clocks=int(train.ts.nunique()),
        coverage_training_complete=int(train.covered.sum()),
    )
    return result


def _watch_summary(rows):
    complete = rows.onset.dropna()
    n, known, hits = len(rows), len(complete), int(complete.sum())
    return {
        "selected": n,
        "known": known,
        "early_hits": hits,
        "known_no_early_drop": known - hits,
        "unknown_early_drop": n - known,
        "unknown_item_prints": int((rows.feed_known & rows.onset.isna()).sum()),
        "unknown_feed": int((~rows.feed_known).sum()),
        "known_fraction": rate(known, n),
        "confirmed_hits_per_watch": rate(hits, n),
        "hit_fraction_bounds": [rate(hits, n), rate(hits + n - known, n)],
    }


def _calibration(target, score):
    if not len(target):
        return {"rows": 0, "brier": None, "bins": []}
    bands = pd.cut(score, bins=[0, 0.2, 0.4, 0.6, 0.8, 1], include_lowest=True, labels=False)
    return {
        "rows": len(target),
        "events": int(target.sum()),
        "brier": float(((target - score) ** 2).mean()),
        "bins": [
            {
                "lower": i / 5,
                "upper": (i + 1) / 5,
                "rows": len(part),
                "observed": int(part.sum()),
                "mean_forecast": float(score.loc[part.index].mean()),
            }
            for i, part in target.groupby(bands, sort=True)
        ],
    }


def evaluate(frame, cutoff):
    """Fit once before the UTC day. Rank all watches first; reveal outcomes second."""
    sample = frame.loc[frame.ts.between(cutoff, cutoff + DAY, inclusive="left")]
    if sample.empty:
        raise ValueError("No candidate clocks on this development day")
    scored = coverage_watches(frame, sample, cutoff)
    if scored is None or scored.empty:
        raise ValueError("Insufficient training support or eligible candidates")
    labels = sample.assign(onset=onset_labels(sample), feed_known=sample.coverage_known_ts.notna())
    rows = scored.merge(
        labels[["ts", "item_id", "onset", "feed_known"]],
        on=["ts", "item_id"],
        validate="one_to_one",
    ).sort_values(["ts", "item_id"])
    settled = rows[rows.feed_known]
    known = settled[settled.onset.notna()]
    selections = {flag: rows[rows[flag]].set_index("ts") for flag in WATCHES}
    by_clock = pd.DataFrame({flag: group.item_id for flag, group in selections.items()})
    decisions = [
        {"ts": int(ts), **{flag: int(row[flag]) for flag in WATCHES}}
        for ts, row in by_clock.iterrows()
    ]
    return {
        "version": VERSION,
        "study": "Previously examined development day. Market bucket prices only; no fills or GP.",
        "utc_day_start": int(cutoff),
        "coverage_features": COVERAGE_FEATURES,
        "coverage_item_prior_observations": ITEM_PRIOR,
        "training": scored.attrs,
        "candidate_rows": len(rows),
        "clocks": len(decisions),
        "complete_feed_clocks": int(settled.ts.nunique()),
        "settled_candidate_rows": len(settled),
        "observed_windows": len(known),
        "early_hits": int(known.onset.sum()),
        "watches": {flag: _watch_summary(group) for flag, group in selections.items()},
        "same_item_clocks": {
            f"{a}_and_{b}": int(by_clock[a].eq(by_clock[b]).sum())
            for a, b in combinations(WATCHES, 2)
        },
        "selections_by_clock": decisions,
        "calibration": {
            "complete_prints": _calibration(
                settled.onset.notna().astype(float), settled.coverage_probability
            ),
            "complete_prints_item_frequency": _calibration(
                settled.onset.notna().astype(float), settled.coverage_item_frequency
            ),
            # An incomplete item has no confirmable hit; its actual onset remains unknown.
            "confirmed_hit": _calibration(
                settled.onset.eq(1).astype(float), settled.joint_onset_probability
            ),
            "confirmed_hit_coverage_adjusted_item_baseline": _calibration(
                settled.onset.eq(1).astype(float), settled.joint_item_probability
            ),
            "onset_given_complete_prints": _calibration(known.onset, known.onset_probability),
            "onset_given_complete_prints_item_baseline": _calibration(
                known.onset, known.onset_item_baseline
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("frame", type=Path)
    parser.add_argument(
        "--date", type=date.fromisoformat, required=True, help="UTC development day"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cutoff = int(datetime.combine(args.date, time.min, UTC).timestamp())
    prepared = prepare_coverage_training(args.market, pd.read_parquet(args.frame))
    report = evaluate(prepared, cutoff)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
