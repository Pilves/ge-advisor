"""Reconcile the 16 settings against the corresponding archived full-feature wallets."""

import argparse
import json
from pathlib import Path

from ml.merchant import replay
from ml.merchant_groups import report as reference
from ml.merchant_training import POLICIES, REFERENCE
from ml.merchant_training.replay import CAPITAL, SLOTS, choose
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade
from ml.roundtrip.market import digest, midnight


def checked(trials, original, scales):
    """Verify every decision clock and the entire 110-round result in each scenario."""
    for k in ("capital", "slots", "market", "panels"):
        if trials[k] != original[k]:
            raise ValueError(f"Different control and comparison {k}")
    if (
        trials["capital"] != CAPITAL
        or trials["slots"] != SLOTS
        or trials["models"]["reference"] != original["models"]["reference"]
        or tuple(trials["scales"]) != tuple(scales)
        or not trials["sessions"]
    ):
        raise ValueError("Alternative capital, execution or reference weights")
    times = list(range(trials["start"], trials["stop"], grade.SESSION))
    if [r["start"] for r in trials["sessions"]] != times:
        raise ValueError("Missing or repeated starts")
    controls = {r["start"]: r for r in original["sessions"]}
    count = 0
    for item in trials["sessions"]:
        old = controls[item["start"]]
        if (
            set(item["results"]) != set(scales)
            or item["stop"] != item["start"] + grade.SESSION
            or any(item[k] != old[k] for k in ("stop", "quotes", "actions", "on_time_bars"))
        ):
            raise ValueError("Changed session boundaries or prepared orders")
        for scale in scales:
            row = item["results"][scale]
            if set(row) != set(POLICIES):
                raise ValueError("Incomplete fit comparison")
            if row[REFERENCE] != old["results"][scale]["set_31"]:
                raise ValueError("Original repricing wallet differs")
            count += 1
    return count


def aggregate(period, trials, original, choice=None):
    start, stop = map(midnight, reference.PERIODS[period])
    if (trials["start"], trials["stop"]) != (start, stop):
        raise ValueError("Wrong evaluation period")
    if (period == "final") != bool(choice):
        raise ValueError("Select once from development sessions before the later evaluation")
    matches = checked(trials, original, reference.SCALES)
    if period == "early":
        choice = choose(trials["sessions"])["selected"]
    if choice not in POLICIES:
        raise ValueError("Unknown combination")
    results = {}
    for scale in reference.SCALES:
        rows = [s["results"][scale] for s in trials["sessions"]]
        table = {name: reference.account(rows, name) for name in POLICIES}
        for value in table.values():
            value["vs_reference"] = replay.paired(value, table[REFERENCE])
        for value in table.values():
            del value["by_item"]
        results[scale] = table
    return dict(
        period=period,
        dates=reference.PERIODS[period],
        controls_matched=matches,
        selection=choice,
        models=trials["models"],
        samples=trials["samples"],
        results=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=tuple(reference.PERIODS))
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--earlier", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or bool(args.earlier) != (args.period == "final"):
        parser.error("Use a new report and supply the earlier selection for the final fit")
    selected = None
    if args.earlier:
        earlier = json.loads(args.earlier.read_bytes())
        if earlier["period"] != "early" or earlier["dates"] != list(reference.PERIODS["early"]):
            raise ValueError("Expected the earlier selection")
        selected = earlier["selection"]
    trials = json.loads(args.trials.read_bytes())
    original = json.loads(args.control.read_bytes())
    data = aggregate(args.period, trials, original, selected)
    data.update(trials=digest(args.trials), control=digest(args.control))
    if args.earlier:
        data["earlier"] = digest(args.earlier)
    write_json(args.out, data)
    print(args.period, data["selection"], data["controls_matched"])


if __name__ == "__main__":
    main()
