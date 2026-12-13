"""Reconcile every original account before comparing quantity training policies."""

import argparse
import json
from pathlib import Path

from ml.merchant import replay
from ml.merchant_groups.report import PERIODS, SCALES, account
from ml.merchant_stacks import CAPITAL, POLICIES, SLOTS
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade
from ml.roundtrip.market import DAY, digest, midnight


def checked(trials, original, scales):
    start, stop = trials["start"], trials["stop"]
    dates = set(range(start // DAY * DAY, stop, DAY))
    panels = {int(k): v for k, v in trials["panels"].items()}
    source = {int(k): v for k, v in original["panels"].items() if int(k) in dates}
    if (
        trials["capital"] != CAPITAL
        or trials["slots"] != SLOTS
        or trials["models"]["reference"] != original["models"]["reference"]
        or tuple(trials["scales"]) != tuple(scales)
        or not scales
        or not trials["sessions"]
        or start % grade.SESSION
        or stop % grade.SESSION
        or set(panels) != dates
        or panels != source
        or any(trials[k] != original[k] for k in ("capital", "slots", "market"))
    ):
        raise ValueError("Different simulation settings, sources or reference weights")
    if [v["start"] for v in trials["sessions"]] != list(range(start, stop, grade.SESSION)):
        raise ValueError("Incomplete timeline")
    controls = {v["start"]: v for v in original["sessions"]}
    if len(controls) != len(original["sessions"]):
        raise ValueError("Ambiguous reference")
    matched = 0
    for row in trials["sessions"]:
        control = controls.get(row["start"])
        if (
            not control
            or set(row["results"]) != set(scales)
            or row["stop"] != row["start"] + grade.SESSION
            or any(control[k] != row[k] for k in ("stop", "quotes", "actions", "on_time_bars"))
        ):
            raise ValueError("Different decision clocks or menus")
        for mode, data in row["results"].items():
            if set(data) != set(POLICIES):
                raise ValueError("Incomplete quantity comparison")
            if data["original"] != control["results"][mode]["set_31"]:
                raise ValueError("Saved reference replay differs")
            matched += 1
    return matched


def aggregate(period, trials, original):
    if (trials["start"], trials["stop"]) != tuple(map(midnight, PERIODS[period])):
        raise ValueError("Wrong historical period")
    matched = checked(trials, original, SCALES)
    results = {}
    for mode in SCALES:
        paths = [s["results"][mode] for s in trials["sessions"]]
        table = {k: account(paths, k) for k in POLICIES}
        for name, row in table.items():
            row["vs_original"] = replay.paired(row, table["original"])
            if name == "all_sizes":
                row["vs_nearest"] = replay.paired(row, table["nearest"])
        for row in table.values():
            del row["by_item"]
        results[mode] = table
    return dict(period=period, results=results, controls_matched=matched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=tuple(PERIODS))
    for name in ("trials", "control", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    summary = aggregate(
        args.period, json.loads(args.trials.read_bytes()), json.loads(args.control.read_bytes())
    )
    summary.update(trials=digest(args.trials), control=digest(args.control))
    write_json(args.out, summary)
    print(summary["period"], summary["controls_matched"])
