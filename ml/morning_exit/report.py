"""Reconcile each overnight board, then compare sale rules on paired evenings."""

import argparse
import csv
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from ml.morning_exit.clock import DAY, PRIMARY, START
from ml.morning_exit.replay import ALTERNATIVES, ARMS, PREDICTED, RULES
from ml.overnight import grade, outcomes
from ml.overnight.menu import CAPITALS
from ml.roundtrip.grade import contrast

KEY = ("capital", "participation", "sale_participation", "board", "policy")
EXTRA = ("changed", "off_default", "unsold_listings", "gp_symmetric")
TRACK = ("planned", "fixed_best", "learned")
METRICS = (
    "orders",
    "fills",
    "sales",
    "finished",
    "held_orders",
    "cost",
    "bought_cost",
    "bought",
    "sold",
    "held",
    "basis",
    "marked",
    "realized",
    "gp",
    "occupied_s",
    *EXTRA,
)


def identify(row):
    return tuple(row[k] for k in KEY)


def columns(key):
    return dict(zip(KEY, key, strict=True))


def validate(row, planned):
    if (
        any(
            row[k] != planned[k]
            for k in ("at", "capital", "board", "bought", "cost", "bought_cost", "fills", "orders")
        )
        or not 0
        <= row["marked"]
        <= row["basis"]
        <= row["bought_cost"]
        <= row["cost"]
        <= row["capital"]
        or not row["cash"] + row["marked"] - row["capital"]
        == row["gp"]
        == sum(row["by_item"].values())
        or row["realized"] + row["marked"] - row["basis"] != row["gp"]
        or row["changed"] > row["fills"]
        or row["sales"] > row["fills"]
        or not 0 <= row["sold"] <= row["bought"] == row["sold"] + row["held"]
        or set(row["by_item"]) != set(planned["by_item"])
    ):
        raise ValueError("The matched evening orders, fills or cash ledger changed")


def grouped(replay):
    expected = list(range(replay["start"] + START, replay["stop"], DAY))
    if not expected or [r["at"] for r in replay["coverage"]] != expected:
        raise ValueError("Expected complete evening coverage")
    groups = defaultdict(list)
    for row in replay["nights"]:
        groups[identify(row)].append(row)
    required = set()
    variants = tuple(v for v in ALTERNATIVES if v in replay["weights"])
    for capital in CAPITALS:
        for buyer in outcomes.TEST:
            for seller in outcomes.TEST:
                if buyer != seller and buyer != PRIMARY[1]:
                    continue
                rules = (*RULES, *PREDICTED, *variants)
                if seller == buyer:
                    rules += ("oracle",)
                required.update((capital, buyer, seller, b, p) for b in ARMS for p in rules)
    if set(groups) != required:
        raise ValueError("Missing or unexpected overnight condition")
    for key, rows in groups.items():
        if [r["at"] for r in rows] != expected:
            raise ValueError("Expected one account per calendar night and policy")
        for r, p in zip(rows, groups[(*key[:-1], "planned")], strict=True):
            validate(r, p)
    return groups


def totals(rows):
    out = grade.aggregate(rows, rows[0]["capital"])
    out.update({k: sum(r[k] for r in rows) for k in EXTRA})
    out["nights"] = len(rows)
    out["per_occupied"] = out["gp"] * 3600 / out["occupied_s"] if out["occupied_s"] else None
    out["markdown"] = out["basis"] - out["marked"]
    out["sold_cost_share"] = 1 - out["basis"] / out["bought_cost"] if out["bought_cost"] else None
    return out


def compare(first, other, *, intervals):
    diffs = [a - b for a, b in zip(first["daily_gp"], other["daily_gp"], strict=True)]
    gaps = [x - other["by_item"].get(i, 0) for i, x in first["by_item"].items()]
    if sum(gaps) != sum(diffs) or first["by_item"].keys() != other["by_item"].keys():
        raise ValueError("Unmatched items in a price comparison")
    result = dict(
        gp=sum(diffs),
        wins=sum(d > 0 for d in diffs),
        ties=diffs.count(0),
        without_best_night=sum(diffs) - max(0, max(diffs)),
        without_best_item=sum(diffs) - max(0, max(gaps, default=0)),
    )
    if intervals:
        if len(diffs) < 2:
            raise ValueError("Need several nights for intervals")
        estimates = contrast(first, other)
        if (
            result["without_best_item"] != estimates["without_best_item_gp"]
            or result["without_best_night"] != estimates["without_best_day_gp"]
        ):
            raise ValueError("Inconsistent concentration check")
        hours = first["available_hours"] / len(diffs)
        for k, name in (("paired_95", "night"), ("two_day_block_95", "block")):
            low, high = estimates[k]
            result[name + "_low"] = low * hours
            result[name + "_high"] = high * hours
    return result


def tables(data):
    groups = grouped(data)
    aggregate = {k: totals(rows) for k, rows in groups.items()}
    daily, results, contrasts = [], [], []
    for key, rows in sorted(groups.items()):
        capital, buyer, seller, _, policy = key
        t = aggregate[key]
        summary = columns(key)
        summary.update(
            {
                k: t[k]
                for k in (
                    *METRICS,
                    "nights",
                    "per_occupied",
                    "per_available",
                    "markdown",
                    "mean_cash",
                    "median_gp",
                    "worst_gp",
                    "negative",
                    "sold_cost_share",
                )
            }
        )
        primary = capital == PRIMARY[0] and buyer == seller == PRIMARY[1]
        for base in ("planned", "fixed_best"):
            paired = primary and len(rows) > 1
            effects = compare(t, aggregate[(*key[:-1], base)], intervals=paired)
            summary["vs_" + base] = effects["gp"]
            if paired:
                contrasts.append(dict(**columns(key), reference=base, **effects))
        results.append(summary)
        if primary or (buyer == seller and policy in TRACK):
            for r in rows:
                stamp = datetime.fromtimestamp(r["at"], UTC).date().isoformat()
                daily.append(
                    dict(
                        **columns(key), evening=stamp, cash=r["cash"], **{k: r[k] for k in METRICS}
                    )
                )
    return {"wallets": results, "nights": daily, "paired": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    outputs = tables(json.loads(args.replay.read_bytes()))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, records in outputs.items():
        if not records:
            continue
        with (args.out / (name + ".csv")).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
