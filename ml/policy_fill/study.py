"""Fit and validate a frozen first-fill probability adjustment on offline SQLite snapshots."""

import argparse
import json
import math
import statistics
from collections import Counter
from datetime import UTC, date, datetime, time
from pathlib import Path

from ml.outcomes import FILL_HORIZONS_S
from ml.snapshots import open_snapshot
from ml.split import EMBARGO_FILL_S

from .features import FROZEN, TABLE_VERSION, make_scorer
from .labels import offers
from .metrics import (
    PaceRates,
    adjust,
    brier_bounds,
    fit_offset,
    fit_pace,
    metrics,
    paired_intervals,
)

HORIZON = FILL_HORIZONS_S[0]
EMBARGO = EMBARGO_FILL_S
TRAIN_FREEZE = int(datetime(2026, 11, 19, 6, 40, tzinfo=UTC).timestamp())
VERSION = "r35-fill5-actual-policy-v1"
N_BOOTSTRAP = 2000
SEED = 28


def timestamp(t):
    return datetime.fromtimestamp(t, UTC).isoformat(timespec="seconds")


def read_data(path, start=0, end=None, *, account_db=None):
    with open_snapshot(path, account_db) as conn:
        cursor = conn.execute(
            "SELECT covered_to, skipped_lines FROM ge_bridge_event_cursor WHERE id=1"
        ).fetchone()
        if cursor is None or cursor["covered_to"] is None or cursor["skipped_lines"]:
            raise ValueError("This study requires a known event cursor without skipped lines")
        as_of = cursor["covered_to"]
        if end is not None and as_of > end:
            raise ValueError("Training requires an archive already frozen by the declared fit time")
        records = [
            r for r in offers(conn, horizon=HORIZON, as_of=end) if start <= r["placed_ts"] <= as_of
        ]
        counts = Counter(r["reason"] for r in records)
        mature = [
            r for r in records if r["placed_ts"] + HORIZON <= as_of and r["reason"] != "immature"
        ]
        if not mature:
            raise ValueError("No mature placements in this time window")
        scorer = make_scorer(conn)
        rows = [dict(r, **scorer(r)) for r in mature]
        if not all(math.isfinite(r["score"]) and 0 <= r["score"] <= 1 for r in rows):
            raise ValueError("Invalid frozen probability")
    known = [r for r in rows if r["label"] is not None]
    meta = {
        "archive": path.name,
        "event_cursor": as_of,
        "event_cursor_utc": timestamp(as_of),
        "placed": len(records),
        "mature": len(rows),
        "resolved": len(known),
        "hits": sum(r["label"] for r in known),
        "unknown_mature": len(rows) - len(known),
        "items_resolved": len({r["item_id"] for r in known}),
        "first_placement": min(r["placed_ts"] for r in rows),
        "last_mature_placement": max(r["placed_ts"] for r in rows),
        "reasons_all": dict(sorted(counts.items())),
        "recent_feed_buckets": dict(sorted(Counter(r["five_known12"] for r in rows).items())),
        "hourly_feed_buckets": dict(sorted(Counter(r["hour_known24"] for r in rows).items())),
    }
    return rows, meta


def train(path, *, account_db=None):
    rows, cohort = read_data(path, end=TRAIN_FREEZE, account_db=account_db)
    resolved = [r for r in rows if r["label"] is not None]
    if len({r["label"] for r in resolved}) < 2:
        raise ValueError("Training requires resolved hits and misses")
    labels = [r["label"] for r in resolved]
    offset = fit_offset(labels, [r["score"] for r in resolved])
    paces = fit_pace(labels, [r["pace"] for r in resolved])
    return {
        "model": VERSION,
        "base_model": TABLE_VERSION,
        "base_git": FROZEN,
        "horizon_seconds": HORIZON,
        "fit_freeze": TRAIN_FREEZE,
        "cohort": cohort,
        "log_odds_offset": offset,
        "pace": paces.as_dict(),
        "overall_rate": (sum(labels) + 1) / (len(labels) + 2),
    }


def read_model(path):
    model = json.loads(path.read_text())
    fixed = {
        "model": VERSION,
        "base_model": TABLE_VERSION,
        "base_git": FROZEN,
        "horizon_seconds": HORIZON,
        "fit_freeze": TRAIN_FREEZE,
    }
    if any(model.get(key) != value for key, value in fixed.items()):
        raise ValueError("Unsupported frozen model")
    return model


def predictions(model, rows):
    pace_rate = PaceRates.from_dict(model["pace"])
    return {
        "adjusted": [adjust(r["score"], model["log_odds_offset"]) for r in rows],
        "frozen": [r["score"] for r in rows],
        "pace": [pace_rate(r["pace"]) for r in rows],
        "constant": [model["overall_rate"]] * len(rows),
    }


def evaluate(path, model, *, from_day=None, account_db=None):
    start = max(model["fit_freeze"], model["cohort"]["last_mature_placement"] + EMBARGO)
    if from_day is not None:
        # A new, preselected UTC date allows a prospective test without recycling this holdout.
        start = max(start, int(datetime.combine(from_day, time.min, UTC).timestamp()))
    rows, cohort = read_data(path, start=start, account_db=account_db)
    if cohort["first_placement"] < start:
        raise ValueError("Test cohort overlaps the training embargo")
    mask = [i for i, r in enumerate(rows) if r["label"] is not None]
    labels = [rows[i]["label"] for i in mask]
    items = [rows[i]["item_id"] for i in mask]
    if len(set(labels)) < 2:
        raise ValueError("This holdout needs resolved hits and misses for the planned AUC")
    all_predictions = predictions(model, rows)
    known = {k: [p[i] for i in mask] for k, p in all_predictions.items()}
    performance = {
        k: metrics(labels, p) | {"predicted_rate": statistics.fmean(p)} for k, p in known.items()
    }
    comparisons = {}
    for baseline in ("frozen", "pace", "constant"):
        ci = paired_intervals(
            labels, known["adjusted"], known[baseline], items, draws=N_BOOTSTRAP, seed=SEED
        )
        ci["all_mature_brier_delta_bounds"] = brier_bounds(
            [r["label"] for r in rows], all_predictions["adjusted"], all_predictions[baseline]
        )
        comparisons[baseline] = ci
    bins = []
    for lower in (0, 0.25, 0.50, 0.75):
        group = [
            i
            for i, p in enumerate(known["adjusted"])
            if lower <= p and (p < lower + 0.25 or lower == 0.75)
        ]
        if group:
            bins.append(
                {
                    "lower": lower,
                    "upper": lower + 0.25,
                    "n": len(group),
                    "mean_prediction": statistics.fmean(known["adjusted"][i] for i in group),
                    "fill_rate": statistics.fmean(labels[i] for i in group),
                }
            )
    return {
        "model": VERSION,
        "base_git": FROZEN,
        "cohort": cohort,
        "test_start": start,
        "embargo_s": EMBARGO,
        "bootstrap_draws": N_BOOTSTRAP,
        "observed_rate": statistics.fmean(labels),
        "scores": performance,
        "candidate_minus_baseline": comparisons,
        "calibration_bins": bins,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    tr = commands.add_parser("train", help="Fit on the earlier frozen archive")
    tr.add_argument("db", type=Path)
    tr.add_argument(
        "--account-db", type=Path, help="private backup paired with a split market backup"
    )
    tr.add_argument("output", type=Path)
    ev = commands.add_parser("evaluate", help="Score later placements using the saved fit")
    ev.add_argument("db", type=Path)
    ev.add_argument(
        "--account-db", type=Path, help="private backup paired with a split market backup"
    )
    ev.add_argument("model", type=Path)
    ev.add_argument("output", type=Path)
    ev.add_argument(
        "--from-day", type=date.fromisoformat, help="Use only placements on/after this UTC date"
    )
    args = parser.parse_args()
    inputs = (
        [args.db]
        + ([args.account_db] if args.account_db is not None else [])
        + ([args.model] if args.cmd == "evaluate" else [])
    )
    if args.output.suffix != ".json" or any(args.output.resolve() == p.resolve() for p in inputs):
        parser.error("Choose a separate .json output file")
    result = (
        train(args.db, account_db=args.account_db)
        if args.cmd == "train"
        else evaluate(
            args.db, read_model(args.model), from_day=args.from_day, account_db=args.account_db
        )
    )
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(json.dumps(result["cohort"], sort_keys=True))


if __name__ == "__main__":
    main()
