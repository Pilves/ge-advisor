"""Verify all four individual lengths, including the per-item accounts."""

import argparse
import json
from pathlib import Path

from ml.merchant import replay
from ml.merchant_agreement import LENGTHS, POLICIES, REFERENCE
from ml.merchant_groups.report import PERIODS, SCALES, account
from ml.merchant_training.replay import CAPITAL, SLOTS
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade
from ml.roundtrip.market import DAY, digest, midnight

# Used only for post-trade attribution. The scorer sees no special item IDs.
FOCUS = "28924"


def checked(trials, original, scales):
    a, b = trials["start"], trials["stop"]
    days = set(range((a // DAY) * DAY, b, DAY))
    panels = {int(k): v for k, v in trials["panels"].items()}
    shared = {int(k): v for k, v in original["panels"].items() if int(k) in days}
    if (
        not a < b
        or a % grade.SESSION
        or b % grade.SESSION
        or any(trials[k] != original[k] for k in ("capital", "slots", "models", "market"))
        or (trials["capital"], trials["slots"]) != (CAPITAL, SLOTS)
        or set(panels) != days
        or panels != shared
        or trials["sample"] != original["samples"]["0"]
        or not scales
        or tuple(trials["scales"]) != tuple(scales)
        or [s["start"] for s in trials["sessions"]] != list(range(a, b, grade.SESSION))
    ):
        raise ValueError("Check model, inputs and scheduled starts")
    controls = {row["start"]: row for row in original["sessions"]}
    if len(controls) != len(original["sessions"]):
        raise ValueError("Duplicate reference sessions")
    count = 0
    for row in trials["sessions"]:
        old = controls.get(row["start"])
        if (
            not old
            or any(row[k] != old[k] for k in ("stop", "quotes", "actions", "on_time_bars"))
            or row["stop"] != row["start"] + grade.SESSION
            or set(row["results"]) != set(scales)
        ):
            raise ValueError("Comparison used different menus or clocks")
        for mode, paths in row["results"].items():
            if set(paths) != set(POLICIES):
                raise ValueError("Incomplete set of policies")
            for name in LENGTHS:
                if paths[name] != old["results"][mode][name]:
                    raise ValueError(f"{name} differs from its original result")
                count += 1
    return count


def aggregate(period, trials, original):
    if (trials["start"], trials["stop"]) != tuple(map(midnight, PERIODS[period])):
        raise ValueError("Unregistered historical period")
    controls = checked(trials, original, SCALES)
    results = {}
    for mode in SCALES:
        paths = [s["results"][mode] for s in trials["sessions"]]
        table = {k: account(paths, k) for k in POLICIES}
        for row in table.values():
            row["vs_reference"] = replay.paired(row, table[REFERENCE])
            row["focus_gp"] = row["by_item"].get(FOCUS, 0)
            row["other_gp"] = row["gp"] - row["focus_gp"]
        for row in table.values():
            del row["by_item"]
        results[mode] = table
    return dict(period=period, results=results, controls_matched=controls, focus_item=int(FOCUS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=tuple(PERIODS))
    for key in ("trials", "control", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = aggregate(
        args.period, json.loads(args.trials.read_bytes()), json.loads(args.control.read_bytes())
    )
    result.update(trials=digest(args.trials), control=digest(args.control))
    write_json(args.out, result)
    print(result["period"], result["controls_matched"])
