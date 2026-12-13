"""Paired uncertainty for the ratio of GP to occupied time on complete UTC dates."""

import argparse
import csv
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

STEP = 3 * 3600
DAY = 8 * STEP


def dated(rows):
    """Keep the original denominators, including losing and completely idle starts."""
    starts = sorted(rows)
    if (
        not starts
        or starts[0] % DAY
        or len(starts) % 8
        or starts != list(range(starts[0], starts[0] + STEP * len(starts), STEP))
    ):
        raise ValueError("Expected complete consecutive UTC dates")
    values = np.array([rows[t] for t in starts], dtype=np.float64)
    if (
        values.shape != (len(starts), 2)
        or not np.isfinite(values).all()
        or (values[:, 1] < 0).any()
        or (values[:, 1] > 8 * STEP).any()
        or ((values[:, 1] == 0) & (values[:, 0] != 0)).any()
    ):
        raise ValueError("Invalid profit and slot-seconds")
    days = values.reshape(-1, 8, 2).sum(axis=1)
    if not (days[:, 1] > 0).all():
        raise ValueError("A whole day without an occupied slot has an undefined rate")
    return days


def rate(values):
    return values[..., 0] * 3600 / values[..., 1]


def comparison(candidate, control, draws=10000):
    """Resample both policies on the same starts. Divide pooled GP by pooled time in each draw."""
    if candidate.keys() != control.keys():
        raise ValueError("Unmatched session starts")
    a, b = dated(candidate), dated(control)
    n = len(a)
    if n < 2:
        raise ValueError("Need at least two dates")
    sample = np.random.default_rng(28)
    point = rate(a.sum(axis=0)) - rate(b.sum(axis=0))
    result = dict(delta_gp_per_occupied=float(point), daily_wins=int((rate(a) > rate(b)).sum()))
    for label, size in (("day", 1), ("block", 2)):
        starts = sample.integers(n, size=(draws, math.ceil(n / size), 1))
        idx = ((starts + np.arange(size)) % n).reshape(draws, -1)[:, :n]
        gaps = rate(a[idx].sum(axis=1)) - rate(b[idx].sum(axis=1))
        low, high = np.quantile(gaps, [0.025, 0.975])
        result[label + "_low"] = float(low)
        result[label + "_high"] = float(high)
    return result


def summarize(trials, baseline):
    by_setting = defaultdict(lambda: defaultdict(dict))
    for row in csv.DictReader(trials):
        run = by_setting[row["period"], row["execution"]][row["policy"]]
        ts = datetime.fromisoformat(row["start"])
        if ts.utcoffset() is None or ts.microsecond or int(ts.timestamp()) in run:
            raise ValueError("Expected unique whole-second starts with a UTC offset")
        run[int(ts.timestamp())] = int(row["gp"]), int(row["occupied_s"])
    for (period, execution), policies in sorted(by_setting.items()):
        if baseline not in policies:
            raise ValueError("Missing comparison policy")
        for label, records in sorted(policies.items()):
            measures = comparison(records, policies[baseline])
            yield dict(
                period=period, execution=execution, policy=label, reference=baseline, **measures
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("baseline")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.trials.open(newline="") as stream:
        rows = list(summarize(stream, args.baseline))
    if not rows:
        raise ValueError("No matching trials")
    with args.output.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
