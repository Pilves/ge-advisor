"""Verify the unchanged comparison in every clock and contrast each refresh policy."""

import argparse
import json
from pathlib import Path

from ml.merchant import replay
from ml.merchant_groups.report import PERIODS, SCALES, account
from ml.merchant_refresh import POLICIES
from ml.merchant_refresh.replay import CAPITAL, SLOTS
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade
from ml.roundtrip.market import digest, midnight


def checked(trials, original, match, scales):
    """Compare every field, including the terminal marks and contributions by item."""
    if match not in ("original", "both"):
        raise ValueError("Expected an older or newer full fit for the published control")
    field = "reference" if match == "original" else "newer"
    if (
        trials["capital"] != CAPITAL
        or trials["slots"] != SLOTS
        or trials["models"][field] != original["models"]["reference"]
        or tuple(trials["scales"]) != tuple(scales)
        or not trials["sessions"]
        or any(trials[k] != original[k] for k in ("capital", "slots", "panels", "market"))
    ):
        raise ValueError("Different simulation settings, sources or reference weights")
    times = list(range(trials["start"], trials["stop"], grade.SESSION))
    if [v["start"] for v in trials["sessions"]] != times:
        raise ValueError("Incomplete timeline")
    controls = {v["start"]: v for v in original["sessions"]}
    matched = 0
    for row in trials["sessions"]:
        control = controls[row["start"]]
        if (
            set(row["results"]) != set(scales)
            or row["stop"] != row["start"] + grade.SESSION
            or any(control[k] != row[k] for k in ("stop", "quotes", "actions", "on_time_bars"))
        ):
            raise ValueError("Different decision clocks or menus")
        for mode, data in row["results"].items():
            if set(data) != set(POLICIES):
                raise ValueError("Incomplete update comparison")
            if data[match] != control["results"][mode]["set_31"]:
                raise ValueError("Saved reference replay differs")
            matched += 1
    return matched


def aggregate(period, trials, original):
    if (trials["start"], trials["stop"]) != tuple(map(midnight, PERIODS[period])):
        raise ValueError("Wrong historical period")
    match = "original" if period == "early" else "both"
    matched = checked(trials, original, match, SCALES)
    results = {}
    for mode in SCALES:
        paths = [s["results"][mode] for s in trials["sessions"]]
        table = {k: account(paths, k) for k in POLICIES}
        for name, row in table.items():
            row["vs_original"] = replay.paired(row, table["original"])
            if name == "both":
                for other in ("table", "trees"):
                    row["vs_" + other] = replay.paired(row, table[other])
        for row in table.values():
            del row["by_item"]
        results[mode] = table
    return dict(period=period, results=results, controls_matched=matched, control_policy=match)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=tuple(PERIODS))
    parser.add_argument("trials", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    summary = aggregate(
        args.period, json.loads(args.trials.read_bytes()), json.loads(args.control.read_bytes())
    )
    summary.update(trials=digest(args.trials), control=digest(args.control))
    write_json(args.out, summary)
    print(summary["control_policy"], summary["controls_matched"])
