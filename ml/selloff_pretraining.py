"""Fixed development comparison of training-only backfills for onset-v1.

Retrospective examples simulate the existing predictor and sell-price target
on complete old windows. They enter training only after the last required
vintage actually arrived. The evaluation and all selection clocks are real.
"""

import argparse
import json
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

import pandas as pd

from ge_advisor import quality
from ge_advisor.config import Config
from ge_advisor.engine.shadow import FIVE_KNOWN_S
from ml.selloff_bounds import bound_watches, paired_bounds
from ml.selloff_coverage import _calibration
from ml.selloff_data import (
    BUCKET_S,
    DIAGNOSTICS,
    FEATURE_COLUMNS,
    HORIZON_S,
    LOOKBACK,
    MODEL_EPOCH,
    OUTCOMES,
    _features,
    _label,
    _outcome_time,
)
from ml.selloff_onset import FREQUENCY_PRIOR, ID_COLUMNS, onset_forecasts, onset_labels
from ml.snapshots import open_snapshot
from ml.split import DAY

START = int(datetime(2026, 11, 10, tzinfo=UTC).timestamp())
STOP = int(datetime(2026, 11, 17, tzinfo=UTC).timestamp())
FIT = int(datetime(2026, 11, 19, tzinfo=UTC).timestamp())


def archive_training(market, start, stop, cutoff, actual_clocks):
    """Reconstruct old training examples from unrevised vintages available strictly before fit."""
    if (
        start < MODEL_EPOCH
        or not start < stop <= cutoff
        or any(t % HORIZON_S for t in (start, stop, cutoff))
    ):
        raise ValueError("Use post-epoch half-hour bounds ending before or at the fit cutoff")
    # _features' most recent usable bucket is two five-minute intervals before
    # the simulated clock. Also require every vintage in the quality warmup.
    lookback = (LOOKBACK + 1 + 2 * quality.TRAILING_N) * BUCKET_S
    frames = []
    suspect_share = Config().suspect_share
    with open_snapshot(Path(market), market_only=True) as conn:
        records = conn.execute(
            "SELECT ts, fetched_at, n_items FROM fetch_log WHERE endpoint='5m' AND http_status=200 "
            "AND n_items>0 AND revised=0 AND fetched_at >= ts+? AND fetched_at < ? "
            "AND ts>=? AND ts<? ORDER BY ts",
            (BUCKET_S, cutoff, max(MODEL_EPOCH, start - lookback), stop),
        )
        actual = {t: (when, n) for t, when, n in records}
        nominal = {t: (t + FIVE_KNOWN_S, n) for t, (_, n) in actual.items()}
        for ts in range(start, stop, HORIZON_S):
            if ts in actual_clocks:
                continue
            first, last = ts - lookback, ts + HORIZON_S - BUCKET_S
            window = range(first, last + 1, BUCKET_S)
            if not all(t in actual for t in window):
                continue
            if quality.flag_suspects([(t, actual[t][1]) for t in window], suspect_share):
                continue
            when = max(actual[t][0] for t in window) + 1
            # No duplicate historical live opportunities. Only late feature
            # vintages create a retrospective example, regardless of label lag.
            if when >= cutoff or all(
                actual[t][0] < ts for t in range(first, ts - BUCKET_S, BUCKET_S)
            ):
                continue
            if (
                _outcome_time(nominal, ts - BUCKET_S, ts - BUCKET_S) is None
                or _outcome_time(nominal, ts, last) is None
            ):
                continue
            candidates = _features(conn, nominal, ts)
            if candidates.empty:
                continue
            data = _label(conn, nominal, ts, candidates)
            # The nominal timestamps above are only for constructing the same
            # lagged features and outcomes. They may never gate admission to fit.
            data["archive_available_ts"] = when
            for label_time in ("outcome_known_ts", "blind_known_ts"):
                data[label_time] = data[label_time].where(data[label_time].isna(), when)
            frames.append(data)
    columns = [*FEATURE_COLUMNS, *OUTCOMES, *DIAGNOSTICS, "archive_available_ts"]
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)[columns]


def prepare_item_rates(market, realtime_frame, cutoff):
    """Freeze the replay's augmented item counts at the forward trial's actual cutoff."""
    archived = archive_training(market, START, STOP, cutoff, set(realtime_frame.ts))
    data = pd.concat([realtime_frame, archived], ignore_index=True)
    train = data.loc[
        (data.ts + HORIZON_S <= cutoff)
        & (data.outcome_known_ts < cutoff)
        & (data.blind_known_ts < cutoff)
    ].copy()
    train["onset"] = onset_labels(train)
    train = train.dropna(subset=["onset"])
    counts = train.groupby("item_id").onset.agg(["sum", "count"])
    hits, rows = int(train.onset.sum()), len(train)
    if train.ts.nunique() < 24 or (train.ts // DAY).nunique() < 2 or hits < 50 or rows - hits < 200:
        raise ValueError("Insufficient onset-v1 training support")
    archive_rows = int(train.archive_available_ts.notna().sum())
    if not archive_rows:
        raise ValueError("No qualifying retrospective training examples")
    return {
        "version": "archive-item-v1",
        "cutoff": int(cutoff),
        "prior_strength": FREQUENCY_PRIOR,
        "rows": rows,
        "hits": hits,
        "prevalence": hits / rows,
        "archive_rows": archive_rows,
        "item_counts": {
            str(i): [int(row["sum"]), int(row["count"])] for i, row in counts.iterrows()
        },
    }


def archive_watch(rates, scored):
    """Rank an already eligible forecast cohort with the frozen counts and onset-v1 tie rule."""
    if (scored.ts < rates["cutoff"]).any() or (scored.ts % HORIZON_S != 0).any():
        raise ValueError("Use half-hour clocks at or after the training cutoff")
    if scored.duplicated(["ts", "item_id"]).any():
        raise ValueError("Duplicate candidate item at a decision")
    prior = rates["prior_strength"]
    prevalence = rates["prevalence"]
    frequency = {
        int(item): (hits + prior * prevalence) / (total + prior)
        for item, (hits, total) in rates["item_counts"].items()
    }
    view = scored[["ts", "item_id"]].reset_index(drop=True)
    view["score"] = view.item_id.map(frequency).fillna(prevalence)
    ranked = view.sort_values(["ts", "score", "item_id"], ascending=[True, False, True])
    return pd.Series(
        view.index.isin(ranked.drop_duplicates("ts").index),
        index=scored.index,
        name="archive_item_watch",
    )


def compare(market, actual, extra):
    if extra.empty:
        raise ValueError("No qualifying retrospective training examples")
    if (
        extra.ts.isin(actual.ts).any()
        or extra.archive_available_ts.isna().any()
        or extra.archive_available_ts.ge(FIT).any()
        or not extra.ts.between(START, STOP, inclusive="left").all()
    ):
        raise ValueError("Retrospective rows overlap real clocks or lie outside the study bounds")
    sample = actual[actual.ts.between(FIT, FIT + DAY, inclusive="left")]
    # Scoring gets features only. Outcomes are joined after all four arms have
    # selected their watches at the identical forecast-time candidate clocks.
    held = sample[FEATURE_COLUMNS]
    scores = {}
    training = {}
    for arm, history in (
        ("actual", actual),
        ("augmented", pd.concat([actual, extra], ignore_index=True)),
    ):
        model = onset_forecasts(history, held, FIT)
        if model is None or model.empty:
            raise ValueError("Insufficient onset-v1 support or comparison clocks")
        training[arm] = dict(model.attrs)
        scores[arm] = model.rename(
            columns={col: f"{arm}_{col}" for col in model if col not in ID_COLUMNS}
        )
    combined = scores["actual"].merge(
        scores["augmented"], on=ID_COLUMNS, how="outer", indicator=True, validate="one_to_one"
    )
    if not combined["_merge"].eq("both").all():
        raise ValueError("The two fits must use identical candidates")
    combined = combined.merge(
        sample[ID_COLUMNS].assign(onset=onset_labels(sample)), on=ID_COLUMNS, validate="one_to_one"
    )
    known = combined.dropna(subset=["onset"])
    probabilities = [
        f"{fit}_{score}" for fit in scores for score in ("onset_probability", "onset_item_baseline")
    ]
    watches = [
        f"{fit}_{flag}" for fit in scores for flag in ("onset_watch", "onset_baseline_watch")
    ]
    chosen = combined[combined[watches].any(axis=1)].copy()
    graded = bound_watches(market, chosen[[*ID_COLUMNS, *watches]])
    bounds = {}
    for a, b in combinations(watches, 2):
        pair = paired_bounds(graded, a, b)
        bounds[f"{a}_minus_{b}"] = {k: v for k, v in pair.items() if k != "per_clock"}
    watch_summary = {}
    for flag in watches:
        arm = chosen[chosen[flag]].onset
        watch_summary[flag] = {
            "clocks": len(arm),
            "complete": int(arm.notna().sum()),
            "confirmed_hits": int(arm.sum()),
            "unknown": int(arm.isna().sum()),
        }
    labels = onset_labels(extra)
    return {
        "study": (
            "Training-only retrospective augmentation on the previously examined November 19 UTC "
            "development day. Public bucket prices only."
        ),
        "fit_cutoff": FIT,
        "training": training,
        "archive": {
            "first_origin": int(extra.ts.min()),
            "last_origin": int(extra.ts.max()),
            "first_available": int(extra.archive_available_ts.min()),
            "last_available": int(extra.archive_available_ts.max()),
            "clocks": int(extra.ts.nunique()),
            "candidate_rows": len(extra),
            "clean_rows": int(extra.observed_history_clean.eq(True).sum()),
            "known": int(labels.notna().sum()),
            "onsets": int(labels.sum()),
        },
        "development": {
            "clocks": int(combined.ts.nunique()),
            "candidates": len(combined),
            "known": len(known),
            "onsets": int(known.onset.sum()),
        },
        "conditional_onset_calibration": {
            col: _calibration(known.onset, known[col]) for col in probabilities
        },
        "watches": watch_summary,
        "partially_observed_paired_bounds": bounds,
        "selections": chosen[[*ID_COLUMNS, *watches]]
        .sort_values(["ts", "item_id"])
        .to_dict("records"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("frame", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    actual = pd.read_parquet(args.frame)
    old = archive_training(args.market, START, STOP, FIT, set(actual.ts))
    args.out.write_text(
        json.dumps(compare(args.market, actual, old), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
