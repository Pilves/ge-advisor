"""Reconcile a complete period and measure the incremental GP of each input group."""

import argparse
import json
from pathlib import Path

import numpy as np

from ml.merchant import replay
from ml.merchant_groups import groups
from ml.merchant_groups.replay import CAPITAL, SLOTS
from ml.ranker_refit_build import write_json
from ml.roundtrip import grade
from ml.roundtrip.market import digest, midnight

PERIODS = {
    "early": ("2026-11-26", "2026-12-02"),
    "final": ("2026-12-02", "2026-12-12"),
}
SCALES = ("g0b", "0.5", "1.0")
ARMS = tuple(groups.key(m) for m in groups.MASKS) + ("pool",)


def account(rows, tag):
    records = [s[tag] for s in rows]
    for r in records:
        if (
            r["gp"] != r["cash"] + r["escrow"] + r["marked"] - CAPITAL
            or r["gp"] != r["realized"] + r["marked"] - r["basis"]
            or r["gp"] != sum(r["by_item"].values())
            or not 0 <= r["marked"] <= r["basis"]
            or not 0 <= r["occupied_s"] <= grade.SESSION * SLOTS
            or not 0 <= r["filled_bids"] <= r["bids"]
        ):
            raise ValueError("Inconsistent managed balance")
    result = grade._session_summary(records, SLOTS)
    result.update(
        worst_gp=min(r["gp"] for r in records),
        session_gp=[r["gp"] for r in records],
        session_realized=[r["realized"] for r in records],
        bids=sum(r["bids"] for r in records),
        filled=sum(r["filled_bids"] for r in records),
        worst_drawdown=max(r["drawdown"] for r in records),
    )
    return result


def breakdown(table):
    daily = np.asarray([table[groups.key(m)]["daily_gp"] for m in groups.MASKS])
    totals = daily.sum(axis=1)
    if not np.array_equal(totals, [table[groups.key(m)]["gp"] for m in groups.MASKS]):
        raise ValueError("Daily changes and total marked profit differ")
    contributions = groups.contributions(daily)
    report = {}
    for i, (name, columns) in enumerate(groups.GROUPS.items()):
        bit = 1 << i
        diffs = [int(totals[m | bit] - totals[m]) for m in groups.MASKS if not m & bit]
        value = contributions[name]
        report[name] = dict(
            count=len(columns),
            daily=value.tolist(),
            contribution_gp=float(value.sum()),
            days_positive=int((value > 0).sum()),
            alone_gp=int(totals[bit] - totals[0]),
            added_last_gp=int(totals[groups.ALL] - totals[groups.ALL ^ bit]),
            improves=sum(d > 0 for d in diffs),
            ties=diffs.count(0),
            worst_gp=min(diffs),
            best_gp=max(diffs),
        )
    return report


def checked_sessions(period, paths, originals):
    start, stop = map(midnight, PERIODS[period])
    records = []
    first = None
    for path in paths:
        run = json.loads(path.read_bytes())
        if (
            run["capital"] != CAPITAL
            or run["slots"] != SLOTS
            or sorted(run["scales"]) != sorted(SCALES)
            or set(run["models"]) != {"reference", *ARMS[:-1]}
            or [s["start"] for s in run["sessions"]]
            != list(range(run["start"], run["stop"], grade.SESSION))
        ):
            raise ValueError("Missing funds, controls or dates")
        if first is None:
            first = run
        if first["market"] != run["market"] or first["models"] != run["models"]:
            raise ValueError("Different archives or models in the same period")
        for rec in run["sessions"]:
            if (
                rec["start"] + grade.SESSION != rec["stop"]
                or set(rec["results"]) != set(SCALES)
                or any(set(row) != set(ARMS) for row in rec["results"].values())
            ):
                raise ValueError("Incomplete subset comparison")
            records.append(rec)
    records.sort(key=lambda s: s["start"])
    if [r["start"] for r in records] != list(range(start, stop, grade.SESSION)):
        raise ValueError("Missing or repeated starts")
    controls = {}
    for p in originals:
        old = json.loads(p.read_bytes())
        if (
            old["market"] != first["market"]
            or old["models"]["resale"] != first["models"]["reference"]
            or old["capital"] != CAPITAL
            or old["slots"] != SLOTS
            or not old["sessions"]
            or (old["start"], old["stop"]) != (start, stop)
        ):
            raise ValueError("The reference sessions must cover the same study")
        for scale, book in old["results"].items():
            if scale not in SCALES:
                continue
            if scale in controls:
                raise ValueError("Repeated comparison")
            controls[scale] = book["repriced"]
    if set(controls) != set(SCALES):
        raise ValueError("Missing original control")
    return first, records, controls


def analysis(period, paths, originals, earlier=None):
    if (period == "final") != bool(earlier):
        raise ValueError("The later comparison requires the earlier selection")
    first, records, controls = checked_sessions(period, paths, originals)
    report = dict(
        period=period,
        dates=PERIODS[period],
        market=first["market"],
        models=first["models"],
        sessions=len(records),
        groups=groups.GROUPS,
        results={},
        effects={},
        trials=[digest(p) for p in paths],
        controls=[digest(p) for p in originals],
    )
    if earlier:
        prior = json.loads(earlier.read_bytes())
        if prior["period"] != "early" or prior["dates"] != list(PERIODS["early"]):
            raise ValueError("Use the earlier calibrated selection")
        earlier_table = prior["results"]["g0b"]
        chosen = groups.choose([earlier_table[key]["daily_gp"] for key in ARMS[:-1]])
        if chosen != prior["chosen_mask"]:
            raise ValueError("Selection differs from the earlier comparison")
        report["selection"] = digest(earlier)
    for scale in SCALES:
        rows = [r["results"][scale] for r in records]
        results = {key: account(rows, key) for key in ARMS}
        original = controls[scale]
        full = results[groups.key(groups.ALL)]
        for field, v in original.items():
            if not field.startswith("vs_") and full[field] != v:
                raise ValueError("Repriced control differs for " + field)
        if scale == "g0b" and period == "early":
            chosen = groups.choose([results[key]["daily_gp"] for key in ARMS[:-1]])
        report["effects"][scale] = breakdown(results)
        for value in results.values():
            for mask in (0, groups.ALL):
                value["vs_" + groups.key(mask)] = replay.paired(value, results[groups.key(mask)])
        for value in results.values():
            del value["by_item"]
        report["results"][scale] = results
    report["chosen_mask"] = chosen
    report["chosen_groups"] = groups.included(chosen)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", choices=PERIODS, required=True)
    parser.add_argument("--trials", nargs="+", type=Path, required=True)
    parser.add_argument("--controls", nargs="+", type=Path, required=True)
    parser.add_argument("--earlier", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output")
    result = analysis(args.period, args.trials, args.controls, args.earlier)
    write_json(args.out, result)
    print(result["chosen_mask"], result["chosen_groups"], digest(args.out))


if __name__ == "__main__":
    main()
