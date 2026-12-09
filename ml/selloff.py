"""Offline forecasts of the lowest five-minute instant-sell average in the next half-hour."""

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from ml.split import DAY

HORIZON = 1800
RISK_SCORES = ("model", "pressure", "item_frequency", "prior_low_diagnostic", "climatology")
ALERT_SCORES = RISK_SCORES[:-1]
FREQUENCY_PRIOR = 20
ALERT_QUANTILE = 0.75


class InsufficientHistory(ValueError):
    """We do not have distinct periods or both training outcomes."""


def utc(t):
    return datetime.fromtimestamp(int(t), UTC).isoformat()


def time_argument(value):
    try:
        return int(value)
    except ValueError:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            raise ValueError("Include the UTC offset in the forecast time.") from None
        return int(dt.timestamp())


def windows(frame, as_of=None):
    """Freeze a training block, later threshold-calibration block and later test day(s)."""
    day = frame["ts"] // DAY * DAY
    if as_of is None:
        days = np.sort(day.unique())
        if len(days) < 3:
            raise InsufficientHistory("Need separate UTC dates for train, validation and test.")
        span = max(1, len(days) // 5)
        val_start, test_start = int(days[-2 * span]), int(days[-span])
    else:
        test_start = as_of // DAY * DAY
        days = np.sort(day[day < test_start].unique())
        if len(days) < 2:
            raise InsufficientHistory("Need training and validation dates before the forecast day.")
        val_start = int(days[-max(1, len(days) // 4)])
    # The archive may have fetched an outcome long after its nominal half-hour ended.
    train = frame[
        (frame.ts + HORIZON <= val_start)
        & (frame.outcome_known_ts < val_start)
        & frame.dumped.notna()
        & frame.realized_low_gp.notna()
    ]
    validation = frame[(frame.ts >= val_start) & (frame.ts < test_start)]
    return train, validation, val_start, test_start


def returns_bps(frame):
    return 10000 * (frame.realized_low_gp.to_numpy() / frame.reference_gp.to_numpy() - 1)


@dataclass
class Estimate:
    features: tuple
    clf: HistGradientBoostingClassifier
    pressure: LogisticRegression
    prior_low: LogisticRegression
    median: HistGradientBoostingRegressor
    low: HistGradientBoostingRegressor
    climatology: float
    frequency: pd.Series
    median_bps: float
    low_bps: float

    @classmethod
    def fit(cls, train, features):
        if train.dumped.nunique() < 2:
            raise InsufficientHistory("Training needs both observed drops and non-drops.")
        x, y = train[list(features)], train.dumped.astype(int)
        change = returns_bps(train)
        options = dict(
            learning_rate=0.08,
            max_iter=80,
            max_leaf_nodes=9,
            min_samples_leaf=60,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=28,
        )
        rows = train.groupby("item_id").dumped.agg(["sum", "count"])
        p = float(y.mean())
        frequency = (rows["sum"] + FREQUENCY_PRIOR * p) / (rows["count"] + FREQUENCY_PRIOR)
        with threadpool_limits(limits=1):
            clf = HistGradientBoostingClassifier(**options).fit(x, y)
            pressure = LogisticRegression().fit(x[["sell_pressure"]], y)
            # Post-hoc persistence benchmark; its scale expresses historical lows as % moves.
            prior_low = LogisticRegression().fit((x[["past_low_ratio"]] - 1) * 100, y)
            median = HistGradientBoostingRegressor(loss="quantile", quantile=0.5, **options)
            low = HistGradientBoostingRegressor(loss="quantile", quantile=0.1, **options)
            median.fit(x, change)
            low.fit(x, change)
        return cls(
            tuple(features),
            clf,
            pressure,
            prior_low,
            median,
            low,
            p,
            frequency,
            float(np.median(change)),
            float(np.quantile(change, 0.1)),
        )

    def score(self, frame):
        scored = frame.copy().reset_index(drop=True)
        x = scored[list(self.features)]
        with threadpool_limits(limits=1):
            scored["model"] = self.clf.predict_proba(x)[:, 1]
            scored["pressure"] = self.pressure.predict_proba(x[["sell_pressure"]])[:, 1]
            scored["prior_low_diagnostic"] = self.prior_low.predict_proba(
                (x[["past_low_ratio"]] - 1) * 100
            )[:, 1]
            scored["p50_bps"] = self.median.predict(x)
            scored["p10_bps"] = np.minimum(self.low.predict(x), scored.p50_bps)
        scored["climatology"] = self.climatology
        scored["item_frequency"] = scored.item_id.map(self.frequency).fillna(self.climatology)
        return scored


def thresholds(validation):
    peaks = validation.groupby("ts")[list(ALERT_SCORES)].max()
    if peaks.empty:
        raise InsufficientHistory("No eligible candidates during threshold calibration.")
    return {k: float(peaks[k].quantile(ALERT_QUANTILE, interpolation="higher")) for k in peaks}


def alert_mask(scored, column, threshold):
    # Use all decision-time candidates including trades whose outcomes will go unreported.
    ranked = scored.sort_values(["ts", column, "item_id"], ascending=[True, False, True])
    first = ranked.drop_duplicates("ts")
    return scored.index.isin(first.index[first[column] > threshold])


def rate(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def alerts(scored, column, threshold):
    picked = scored[alert_mask(scored, column, threshold)]
    hits = picked[picked.dumped == 1]
    known = int(picked.dumped.notna().sum())
    all_n = len(picked)
    unknown = all_n - known
    # These columns are outcomes used after selection; a blind bar may be unobserved.
    fresh = hits[hits.blind_crossed == 0]
    leads = ((fresh.first_cross_ts - fresh.ts) // 60).value_counts().sort_index()
    return {
        "selected": all_n,
        "known": known,
        "hits": len(hits),
        "false": known - len(hits),
        "unknown": unknown,
        "precision_known": rate(len(hits), known),
        "precision_bounds": [rate(len(hits), all_n), rate(len(hits) + unknown, all_n)],
        "recall_of_known_events": rate(len(hits), int((scored.dumped == 1).sum())),
        "selected_with_target_already_seen_in_past_halfhour": int(
            (picked.past_low_ratio <= 0.97).sum()
        ),
        "hits_with_target_already_seen_in_past_halfhour": int((hits.past_low_ratio <= 0.97).sum()),
        "hits_below_observed_past_halfhour_min": int(
            (hits.realized_low_gp / hits.reference_gp < hits.past_low_ratio).sum()
        ),
        "hits_already_crossed_in_blind_bar": int((hits.blind_crossed == 1).sum()),
        "hits_unknown_blind_bar": int(hits.blind_crossed.isna().sum()),
        "hits_clear_blind_bar": len(fresh),
        "clear_blind_bar_first_cross_bucket_start_minutes": {
            int(k): int(v) for k, v in leads.items()
        },
    }


def metrics(scored, model, limits):
    known = scored[scored.dumped.notna() & scored.realized_low_gp.notna()]
    result = {
        "eligible": len(scored),
        "known": len(known),
        "items": int(scored.item_id.nunique()),
        "decisions": int(scored.ts.nunique()),
        "events": int((known.dumped == 1).sum()),
        "alerts": {k: alerts(scored, k, limits[k]) for k in ALERT_SCORES},
    }
    # An item-frequency baseline may tie at its cutoff; also compare exactly one item
    # on every timestamp when the model raised an alert. These opportunities use no labels.
    alert_times = scored.loc[alert_mask(scored, "model", limits["model"]), "ts"]
    same_times = scored[scored.ts.isin(alert_times)]
    result["same_alert_times"] = {k: alerts(same_times, k, -1.0) for k in ALERT_SCORES}
    if known.empty:
        return result
    outcome = known.dumped.to_numpy(dtype=float)
    change = returns_bps(known)
    result["risk"] = {
        k: {
            "brier": float(np.mean((known[k] - outcome) ** 2)),
            "average_precision": (
                float(average_precision_score(outcome, known[k])) if outcome.any() else None
            ),
            "mean_probability": float(known[k].mean()),
        }
        for k in RISK_SCORES
    }
    result["median_price_mae_bps"] = {
        k: float(np.mean(np.abs(change - forecast)))
        for k, forecast in (
            ("model", known.p50_bps),
            ("train_median", model.median_bps),
            ("previous_halfhour_low", 10000 * (known.past_low_ratio - 1)),
            ("current", 0.0),
        )
    }
    result["lower_decile"] = {}
    for k, forecast in (("model", known.p10_bps), ("train_decile", model.low_bps)):
        diff = change - forecast
        result["lower_decile"][k] = {
            "below": float(np.mean(diff < 0)),
            "at_or_below": float(np.mean(diff <= 0)),
            "pinball_bps": float(np.mean(np.maximum(0.1 * diff, -0.9 * diff))),
        }
    return result


def evaluate(frame, features):
    train, validation, val_start, test_start = windows(frame)
    model = Estimate.fit(train, features)
    limits = thresholds(model.score(validation))
    scored = model.score(frame[frame.ts >= test_start])
    report = {
        "status": "evaluated",
        "risk_diagnostic_added_after_primary_evaluation": "prior_low_diagnostic",
        "resolved_target": "all six future buckets contain an observed instant-sell average",
        "train": {
            "eligible_known": len(train),
            "decisions": int(train.ts.nunique()),
            "events": int(train.dumped.sum()),
            "first_decision": utc(train.ts.min()),
            "last_outcome_known": utc(train.outcome_known_ts.max()),
        },
        "validation": {
            "start": utc(val_start),
            "eligible": len(validation),
            "decisions": int(validation.ts.nunique()),
            "thresholds": limits,
        },
        "test_start": utc(test_start),
        "test": metrics(scored, model, limits),
        "by_utc_date": {
            utc(day * DAY)[:10]: metrics(rows, model, limits)
            for day, rows in scored.groupby(scored.ts // DAY)
        },
    }
    days = list(report["by_utc_date"].values())
    differences = [
        d["risk"]["item_frequency"]["brier"] - d["risk"]["model"]["brier"]
        for d in days
        if "risk" in d
    ]
    report["test_days_with_labels"] = len(differences)
    report["day_mean_brier_gain_over_item_frequency"] = (
        float(np.mean(differences)) if differences else None
    )
    report["day_se_brier_gain_over_item_frequency"] = (
        float(np.std(differences, ddof=1) / np.sqrt(len(differences)))
        if len(differences) >= 2
        else None
    )
    return report


def forecast(frame, features, candidates, ts, item=None, limit=10):
    train, validation, val_start, _ = windows(frame, as_of=ts)
    base = {
        "as_of": int(ts),
        "as_of_utc": utc(ts),
        "horizon_end": int(ts + HORIZON),
        "target": "lowest five-minute instant-sell average in the next 30 minutes",
        "conditional_on": "positive sell observations in all six future five-minute buckets",
        "reference_bucket_start": int(ts - 600),
        "reference_bucket_end": int(ts - 300),
        "train_labels_before": int(val_start),
        "validation_before": int(ts // DAY * DAY),
        "eligible_items": len(candidates),
        "rows": [],
    }
    if candidates.empty:
        return base | {"status": "no_eligible_items"}
    if not (candidates.ts == ts).all() or candidates.item_id.duplicated().any():
        raise ValueError("Forecast candidates must be unique items at the requested time.")
    model = Estimate.fit(train, features)
    threshold = thresholds(model.score(validation))["model"]
    scored = model.score(candidates)
    scored["alert"] = alert_mask(scored, "model", threshold)
    scored = scored.sort_values(["model", "item_id"], ascending=[False, True])
    if item is not None:
        scored = scored[scored.item_id == item]
    for row in scored.head(limit).itertuples():
        p50 = max(1, round(row.reference_gp * (1 + row.p50_bps / 10000)))
        p10 = max(1, int(np.floor(row.reference_gp * (1 + row.p10_bps / 10000))))
        base["rows"].append(
            {
                "item_id": int(row.item_id),
                "reference_gp": float(row.reference_gp),
                "drop_probability": float(row.model),
                "item_frequency_probability": float(row.item_frequency),
                "prior_low_gp": float(row.reference_gp * row.past_low_ratio),
                "target_seen_in_past_halfhour": bool(row.past_low_ratio <= 0.97),
                "low_p50_gp": p50,
                "low_p10_gp": min(p50, p10),
                "alert": bool(row.alert),
            }
        )
    return base | {"status": "scored", "threshold": threshold}


def main(argv=None):
    from ml.selloff_data import FEATURES, features_at, make_frame

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path, help="Offline immutable market snapshot")
    parser.add_argument("--as-of", type=time_argument, help="UTC half-hour ISO time or Unix second")
    parser.add_argument("--item", type=int, help="Return only this item's forecast after ranking")
    parser.add_argument("--limit", type=int, default=10, help="Maximum forecast rows to print")
    parser.add_argument("--out", type=Path, help="Write JSON to a new file instead of stdout")
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error("--limit must be positive.")
    if args.as_of is None and args.item is not None:
        parser.error("--item requires --as-of.")
    if args.as_of is not None and args.as_of % HORIZON:
        parser.error("--as-of must be on a UTC half-hour.")
    try:
        frame = make_frame(args.db)
        if args.as_of is not None:
            candidates = features_at(args.db, args.as_of)
            report = forecast(frame, FEATURES, candidates, args.as_of, args.item, args.limit)
        else:
            report = evaluate(frame, FEATURES)
    except InsufficientHistory as e:
        report = {"status": "insufficient_history", "detail": str(e)}
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x") as f:
            f.write(payload + "\n")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
