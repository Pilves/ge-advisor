"""Fit and evaluate the registered 30-minute posted sell quantity forecast."""

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ge_advisor.fill_record import pace_h
from ml.owner_quantity_labels import HORIZON, offers
from ml.policy_fill.study import TRAIN_FREEZE
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot
from ml.stack_completion_model import WINDOW, features
from ml.stack_completion_study import ACCOUNT_SHA, EARLY_SHA, MARKET_SHA, NOON, covered_through

GAP = HORIZON + 300
TEST_START = TRAIN_FREEZE + GAP
DAY = NOON - 12 * 3600
EVENING = DAY + 18 * 3600 + 10 * 60
TEST_END = DAY + 21 * 3600 + 14 * 60 + 47
ARMS = ("model", "pace", "frequency")


@dataclass
class QuantityFit:
    model: object
    frequencies: dict
    pooled: float
    diagnostics: dict

    def frequency(self, item_id):
        return self.frequencies.get(item_id, self.pooled)

    def predict(self, conn, ts, item_id, ask, qty):
        """Score a posted or candidate ticket, returning None if its as-of market tape is thin."""
        if ts < TEST_START:
            raise ValueError("Owner quantity fit cannot score before its embargo")
        x = features(conn, ts, item_id, ask, qty)
        if x is None:
            return None
        raw = float(self.model.predict([x])[0])
        units = qty * math.expm1(x.log_touch_per_unit)
        hours = pace_h(qty, units, WINDOW)
        return {
            "model": max(0.0, min(1.0, raw)),
            "pace": min(1.0, HORIZON / (3600 * hours)),
            "frequency": self.frequency(item_id),
        }


def train(conn):
    inputs, targets = [], []
    frequencies = defaultdict(list)
    counts = Counter()
    through = min(covered_through(conn), TRAIN_FREEZE)
    for row in offers(conn, as_of=TRAIN_FREEZE):
        if row["placed_ms"] > (TRAIN_FREEZE - GAP) * 1000:
            continue
        counts["placed_before_cutoff"] += 1
        if row["placed_ms"] + HORIZON * 1000 > through * 1000:
            counts["excluded_immature"] += 1
            continue
        counts["eligible"] += 1
        if row["lower"] != row["upper"]:
            counts["interval_only"] += 1
            continue
        target = row["lower"] / row["total"]
        frequencies[row["item_id"]].append(target)
        counts["resolved"] += 1
        x = features(conn, row["placed_ms"] // 1000, row["item_id"], row["price"], row["total"])
        if x is not None:
            inputs.append(x)
            targets.append(target)
    if not inputs:
        raise ValueError("No earlier resolved owner placements with supported market features")
    counts["resolved_supported"] = len(inputs)
    pooled = fmean(y for group in frequencies.values() for y in group)
    shrunk = {i: (sum(ys) + 20 * pooled) / (len(ys) + 20) for i, ys in frequencies.items()}
    with threadpool_limits(limits=1):
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(inputs, targets)
    return QuantityFit(model, shrunk, pooled, dict(counts))


def fit_early(early: Path):
    if digest(early) != EARLY_SHA:
        raise ValueError("Expected the registered early physical owner training copy")
    with open_snapshot(early) as conn:
        return train(conn)


def paired_bounds(rows, control):
    """Absolute-loss difference is monotone between the two forecasts and flat outside."""
    if not rows:
        return None
    lower, upper = [], []
    for r in rows:
        endpoints = (r["lower"] / r["total"], r["upper"] / r["total"])
        ends = [abs(r["model"] - y) - abs(r[control] - y) for y in endpoints]
        lower.append(min(ends))
        upper.append(max(ends))
    return {"lower": fmean(lower), "upper": fmean(upper)}


def accuracy(rows, arm):
    if not rows:
        return None
    errors = [r[arm] - r["lower"] / r["total"] for r in rows]
    units = sum(r["total"] for r in rows)
    weighted = [e * r["total"] for e, r in zip(errors, rows, strict=True)]
    return {
        "mean_forecast": fmean(r[arm] for r in rows),
        "mean_observed": fmean(r["lower"] / r["total"] for r in rows),
        "mae": fmean(abs(e) for e in errors),
        "signed_error": fmean(errors),
        "unit_weighted_mae": sum(abs(w) for w in weighted) / units,
        "unit_weighted_signed_error": sum(weighted) / units,
        "forecast_units": sum(r["total"] * r[arm] for r in rows),
        "observed_units": sum(r["lower"] for r in rows),
        "posted_units": units,
    }


def summarize(rows):
    resolved = [r for r in rows if r["lower"] == r["upper"]]
    cancelled = [r for r in rows if r["cancelled"]]
    return {
        "placements": len(rows),
        "supported": sum(r["supported"] for r in rows),
        "resolved": len(resolved),
        "supported_resolved": sum(r["supported"] for r in resolved),
        "horizon_elapsed": sum(r["horizon_elapsed"] for r in rows),
        "posted_units": sum(r["total"] for r in rows),
        "execution_unit_bounds": [sum(r[k] for r in rows) for k in ("lower", "upper")],
        "resolution": dict(Counter(r["reason"] for r in rows)),
        "resolved_zero": sum(r["lower"] == 0 for r in resolved),
        "resolved_partial": sum(0 < r["lower"] < r["total"] for r in resolved),
        "definitely_full": sum(r["lower"] == r["total"] for r in rows),
        "possibly_full_including_definite": sum(r["upper"] == r["total"] for r in rows),
        "observed_cancellations": len(cancelled),
        "cancellation_status_unverified": sum(r["cancelled"] is None for r in rows),
        "cancelled_by_horizon": sum(bool(r["cancelled_in_time"]) for r in cancelled),
        "cancelled_by_horizon_with_partial_execution": sum(
            r["cancelled_in_time"] and 0 < r["lower"] < r["total"] for r in cancelled
        ),
        "accuracy_on_resolved": {arm: accuracy(resolved, arm) for arm in ARMS},
        "paired_mae_bounds": {arm: paired_bounds(rows, arm) for arm in ARMS[1:]},
        "utc_placement_hours": len({r["placed_ms"] // 3_600_000 for r in rows}),
        "utc_placement_dates": len({r["placed_ms"] // 86_400_000 for r in rows}),
    }


def hour_sensitivity(rows):
    resolved = [r for r in rows if r["lower"] == r["upper"]]
    hours = {r["placed_ms"] // 3_600_000 for r in resolved}
    result = {}
    for arm in ARMS[1:]:
        differences = [
            paired_bounds([r for r in resolved if r["placed_ms"] // 3_600_000 != h], arm)["lower"]
            for h in hours
            if len(hours) > 1
        ]
        result[arm] = [min(differences), max(differences)] if differences else None
    return {"resolved_placement_hours": len(hours), "paired_mae_range_omitting_one_hour": result}


def passes(summary):
    metrics = summary["accuracy_on_resolved"]
    return bool(summary["resolved"]) and all(
        metrics["model"]["mae"] < metrics[arm]["mae"]
        and summary["paired_mae_bounds"][arm]["upper"] < 0
        for arm in ARMS[1:]
    )


def window(ms):
    if TEST_START * 1000 <= ms < NOON * 1000:
        return "morning"
    if EVENING * 1000 <= ms <= TEST_END * 1000:
        return "evening"
    return None


def study(early, market, account):
    if digest(market) != MARKET_SHA or digest(account) != ACCOUNT_SHA:
        raise ValueError("Expected the registered later public market and owner copies")
    fitted = fit_early(early)
    windows = {"morning": [], "evening": []}
    with open_snapshot(market, account) as conn:
        through = covered_through(conn)
        for row in offers(conn):
            name = window(row["placed_ms"])
            if name is None:
                continue
            p = None
            if row["placement_time_known"]:
                p = fitted.predict(
                    conn, row["placed_ms"] // 1000, row["item_id"], row["price"], row["total"]
                )
            supported = p is not None
            if p is None:
                p = dict.fromkeys(ARMS, fitted.frequency(row["item_id"]))
            windows[name].append({**row, **p, "supported": supported})
    pooled = windows["morning"] + windows["evening"]
    cohorts = {
        name: {
            "supported": summarize([r for r in rows if r["supported"]]),
            "with_frequency_fallback": summarize(rows),
        }
        for name, rows in (*windows.items(), ("pooled", pooled))
    }
    return {
        "study": "posted_sell_quantity_30m",
        "training_sha256": EARLY_SHA,
        "test_market_sha256": MARKET_SHA,
        "test_owner_sha256": ACCOUNT_SHA,
        "fit_freeze_utc_s": TRAIN_FREEZE,
        "last_train_placement_utc_s": TRAIN_FREEZE - GAP,
        "first_issue_utc_s": TEST_START,
        "later_coverage_utc_s": through,
        "training": fitted.diagnostics,
        "training_pooled_mean": fitted.pooled,
        "windows": cohorts,
        "pooled_supported_sensitivity": hour_sensitivity([r for r in pooled if r["supported"]]),
        "both_windows_pass": all(passes(cohorts[name]["supported"]) for name in windows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("early", "market", "account", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = study(args.early, args.market, args.account)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
