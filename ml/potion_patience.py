"""Offline paired study of a longer sell window for native potion tickets."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ml.marked_ticket import DAY, midnight
from ml.ranker_refit_build import write_json
from ml.selloff_trial import digest

FEATURES = ["rank", "ln_bid", "ln_notional", "f8", "f5", "f7"]
ALPHA = 10.0
EMBARGO = 8 * 3600
SCHEMA = "potion-patience-ridge-v1"
METRICS = ("marked_gp", "realized_gp", "occupied_hours", "held")
ARMS = ("short", "patient")


def issue_window(frame, start, stop):
    if start >= stop or start % DAY or stop % DAY:
        raise ValueError("Expected an increasing UTC day window")
    rows = frame.loc[frame.ts.between(start, stop, inclusive="left")].copy()
    if rows.duplicated(["ts", "item_id"]).any() or rows.duplicated(["ts", "rank"]).any():
        raise ValueError("Duplicate ticket or native rank at one issue clock")
    for key in ("ts", "item_id", "rank", "bid", "ask", "qty"):
        values = rows[key].to_numpy(dtype=float)
        if not (np.isfinite(values) & (values > 0) & (values == np.floor(values))).all():
            raise ValueError(f"Invalid issue-time {key}")
    for key in ("is_potion", "ok"):
        if not rows[key].isin([True, False]).all():
            raise ValueError(f"Missing or invalid {key} flag")
        rows[key] = rows[key].astype(bool)
    return rows.sort_values(["ts", "rank"]).reset_index(drop=True)


def supported(rows):
    """Use one support mask for every arm, retaining zero fills and losses."""
    paired = rows.loc[rows.ok].copy()
    for key in ("known_at", "bought", *(f"{m}_{a}" for m in METRICS for a in ARMS)):
        if not np.isfinite(paired[key].to_numpy(dtype=float)).all():
            raise ValueError(f"Missing or invalid supported label {key}")
    if (paired.known_at < paired.ts).any() or not paired.bought.between(0, paired.qty).all():
        raise ValueError("Invalid supported label clock or bought quantity")
    for arm in ARMS:
        if (paired[f"occupied_hours_{arm}"] < 0).any() or not (
            paired[f"held_{arm}"].between(0, paired.bought).all()
        ):
            raise ValueError(f"Invalid occupied time or inventory in {arm} arm")
    return paired


def feature_matrix(rows):
    """Only original issue-time fields enter prediction, including on missed bids."""
    bid = rows.bid.to_numpy(dtype=float)
    qty = rows.qty.to_numpy(dtype=float)
    if (bid <= 0).any() or (qty <= 0).any():
        raise ValueError("Expected positive bid and quantity")
    matrix = np.column_stack(
        (rows["rank"], np.log(bid), np.log(bid * qty), rows.f8, rows.f5, rows.f7)
    )
    if not np.isfinite(matrix).all():
        raise ValueError("Missing or invalid issue-time predictor")
    return matrix


def incremental(rows, rate):
    return (rows.marked_gp_patient - rows.marked_gp_short) - rate * (
        rows.occupied_hours_patient - rows.occupied_hours_short
    )


def fit(frame, start, stop, cutoff):
    if stop > cutoff:
        raise ValueError("Training issue window crosses the fit information cutoff")
    issued = issue_window(frame, start, stop)
    before = issued.loc[issued.ts + EMBARGO < cutoff]
    paired = supported(before)
    mature = paired.loc[paired.known_at < cutoff]
    ref = mature.loc[mature["rank"] == 1]
    ref_hours = float(ref.occupied_hours_short.sum())
    if ref_hours <= 0:
        raise ValueError("No mature native rank-one occupied time for the slot rate")
    ref_gp = int(ref.marked_gp_short.sum())
    rate = max(0.0, ref_gp / ref_hours)
    train = mature.loc[mature.is_potion]
    if train.empty:
        raise ValueError("No supported mature potion tickets")
    x = feature_matrix(train)
    scale = StandardScaler().fit(x)
    y = incremental(train, rate)
    ridge = Ridge(alpha=ALPHA, solver="svd").fit(scale.transform(x), y)
    return {
        "schema": SCHEMA,
        "features": FEATURES,
        "alpha": ALPHA,
        "mean": scale.mean_.tolist(),
        "scale": scale.scale_.tolist(),
        "coef": ridge.coef_.tolist(),
        "intercept": float(ridge.intercept_),
        "threshold_gp": 0.0,
        "slot_gp_per_hour": rate,
        "training": {
            "issue_start": start,
            "issue_stop": stop,
            "info_cutoff": cutoff,
            "embargo_seconds": EMBARGO,
            "offered_rows": len(issued),
            "offered_potions": int(issued.is_potion.sum()),
            "embargoed_rows": len(issued) - len(before),
            "unsupported_before_cutoff_rows": len(before) - len(paired),
            "known_too_late_rows": len(paired) - len(mature),
            "potion_rows": len(train),
            "potion_clocks": int(train.ts.nunique()),
            "potion_items": int(train.item_id.nunique()),
            "potion_filled": int((train.bought > 0).sum()),
            "last_label_known_at": int(mature.known_at.max()),
            "native_rank_one": {
                "offered": int((issued["rank"] == 1).sum()),
                "used": len(ref),
                "filled": int((ref.bought > 0).sum()),
                "negative_marked": int((ref.marked_gp_short < 0).sum()),
                "marked_gp": ref_gp,
                "occupied_hours": ref_hours,
            },
        },
    }


def predict(model, rows):
    if model["schema"] != SCHEMA or model["features"] != FEATURES:
        raise ValueError("Incompatible potion patience model")
    x = (feature_matrix(rows) - model["mean"]) / model["scale"]
    return x @ model["coef"] + model["intercept"]


def compare(rows, choose, rate):
    totals = {}
    for metric in METRICS:
        result = np.where(choose, rows[f"{metric}_patient"], rows[f"{metric}_short"])
        totals[metric] = float(result.sum()) if metric == "occupied_hours" else int(result.sum())
    held = np.where(choose, rows.held_patient, rows.held_short)
    totals["banked_acquisition_gp"] = int((held * rows.bid).sum())
    totals["cash_gp"] = totals["realized_gp"] - totals["banked_acquisition_gp"]
    chosen = rows.loc[choose]
    change = incremental(chosen, rate)
    d_gp = totals["marked_gp"] - int(rows.marked_gp_short.sum())
    d_hours = totals["occupied_hours"] - float(rows.occupied_hours_short.sum())
    return {
        **totals,
        "patient_choices": len(chosen),
        "patient_choices_with_buys": int((chosen.bought > 0).sum()),
        "patient_choices_with_extra_hours": int(
            (chosen.occupied_hours_patient > chosen.occupied_hours_short).sum()
        ),
        "marked_delta_vs_short": d_gp,
        "extra_hours_vs_short": d_hours,
        "net_delta_vs_short": float(change.sum()),
        "net_after_slot_cost_gp": totals["marked_gp"] - rate * totals["occupied_hours"],
        "net_gp_per_patient_choice": float(change.mean()) if len(chosen) else None,
        "positive_patient_choices": int((change > 0).sum()),
        "negative_patient_choices": int((change < 0).sum()),
    }


def breakdown(rows, rate):
    compare_policies = {
        "always_short": np.zeros(len(rows), dtype=bool),
        "always_patient": np.ones(len(rows), dtype=bool),
        "selective": rows.choose_patient.to_numpy(dtype=bool),
    }
    arms = {name: compare(rows, choices, rate) for name, choices in compare_policies.items()}
    return {
        "paired": len(rows),
        "paired_clocks": int(rows.ts.nunique()),
        "paired_items": int(rows.item_id.nunique()),
        "filled": int((rows.bought > 0).sum()),
        "policies": arms,
        "selective_net_delta_vs_always_patient": arms["selective"]["net_delta_vs_short"]
        - arms["always_patient"]["net_delta_vs_short"],
    }


def concentration(rows, choose, rate):
    changed = rows.loc[choose].copy()
    changed["net"] = incremental(changed, rate)
    total = float(changed.net.sum())
    active = changed.loc[changed.net != 0]
    if active.empty:
        return {"nonzero_tickets": 0}
    best = active.loc[active.net.idxmax()]
    worst = active.loc[active.net.idxmin()]
    item = active.groupby("item_id").net.sum()
    day = active.groupby("day").net.sum()
    return {
        "nonzero_tickets": len(active),
        "positive_delta_gp": float(active.loc[active.net > 0, "net"].sum()),
        "negative_delta_gp": float(active.loc[active.net < 0, "net"].sum()),
        "best_ticket": {
            "ts": int(best.ts),
            "item_id": int(best.item_id),
            "net_delta": float(best.net),
        },
        "worst_ticket": {
            "ts": int(worst.ts),
            "item_id": int(worst.item_id),
            "net_delta": float(worst.net),
        },
        "best_item": int(item.idxmax()),
        "best_item_net_delta": float(item.max()),
        "net_excluding_best_item": total - float(item.max()),
        "best_day": str(day.idxmax()),
        "net_excluding_best_day": total - float(day.max()),
        "net_excluding_best_ticket": total - float(best.net),
    }


def grade(model, frame, start, stop):
    if start < model["training"]["info_cutoff"]:
        raise ValueError("Evaluation overlaps the model information window")
    issued = issue_window(frame, start, stop)
    offered = issued.loc[issued.is_potion].copy()
    # Issue every prediction before joining settlement evidence with the decision.
    offered["choose_patient"] = predict(model, offered) > model["threshold_gp"]
    # Fix the per-clock sensitivity before label availability can change the ranking.
    offered["top_potion"] = ~offered.duplicated("ts")
    rows = supported(offered)
    rate = model["slot_gp_per_hour"]
    rows["day"] = pd.to_datetime(rows.ts, unit="s", utc=True).dt.date.astype(str)
    by_day = {}
    for ts in range(start, stop, DAY):
        name = datetime.fromtimestamp(ts, UTC).date().isoformat()
        part = rows.loc[rows.day == name]
        offered_day = offered.loc[offered.ts.between(ts, ts + DAY, inclusive="left")]
        by_day[name] = {
            "offered": len(offered_day),
            "offered_patient_choices": int(offered_day.choose_patient.sum()),
            **breakdown(part, rate),
        }
    return {
        "issue_start": start,
        "issue_stop": stop,
        "input_issue_clocks": int(issued.ts.nunique()),
        "input_quote_rows": len(issued),
        "offered_potions": len(offered),
        "offered_potion_clocks": int(offered.ts.nunique()),
        "offered_patient_choices": int(offered.choose_patient.sum()),
        "censor_reasons": {
            str(k): int(v)
            for k, v in offered.loc[~offered.ok].censor_reason.value_counts(dropna=False).items()
        },
        "all": breakdown(rows, rate),
        "filled_only": breakdown(rows.loc[rows.bought > 0], rate),
        "daily": by_day,
        "top_native_potion_per_clock": {
            "offered": int(offered.top_potion.sum()),
            **breakdown(rows.loc[rows.top_potion], rate),
        },
        "concentration": {
            "selective": concentration(rows, rows.choose_patient, rate),
            "always_patient": concentration(rows, np.ones(len(rows), dtype=bool), rate),
        },
        "interpretation": (
            "Tickets are simulated independently and can overlap across items and clocks. "
            "Marked inventory and estimated slot cost enter net GP. These estimates omit shared "
            "cash, limits and slot availability."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    fit_args = modes.add_parser("fit")
    fit_args.add_argument("--cutoff", type=midnight, required=True)
    grade_args = modes.add_parser("grade")
    grade_args.add_argument("--model", type=Path, required=True)
    for sub in (fit_args, grade_args):
        sub.add_argument("--labels", type=Path, required=True)
        sub.add_argument("--start", type=midnight, required=True)
        sub.add_argument("--stop", type=midnight, required=True, help="UTC date, exclusive")
        sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = pd.read_parquet(args.labels, filters=[("ts", ">=", args.start), ("ts", "<", args.stop)])
    if args.mode == "fit":
        result = fit(rows, args.start, args.stop, args.cutoff)
    else:
        result = grade(json.loads(args.model.read_text()), rows, args.start, args.stop)
        result["model_sha256"] = digest(args.model)
    result["labels_sha256"] = digest(args.labels)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
