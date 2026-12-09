"""Prospectively compare fixed paper watches on the same half-hour and market copy."""

import argparse
import json
import os
import tempfile
import time
from itertools import combinations
from pathlib import Path

import pandas as pd

from ge_advisor.engine.shadow import FIVE_KNOWN_S
from ml.selloff_coverage import (
    VERSION,
    coverage_watches,
    prepare_coverage_training,
)
from ml.selloff_coverage import (
    WATCHES as PRIMARY,
)
from ml.selloff_data import BUCKET_S, HORIZON_S, features_at
from ml.selloff_trial import DAY, checkpoint, digest, seal

ARCHIVE = "archive_item_watch"
WATCHES = (*PRIMARY, ARCHIVE)


def manifest(spec):
    policies = tuple(spec["primary_policies"])
    if (spec["version"], policies, spec["secondary_policy"]) != (VERSION, PRIMARY, ARCHIVE):
        raise ValueError("Frozen policy manifest differs from this source revision")
    return policies, spec["secondary_policy"]


def prepare(root, market, original, revision):
    """Inherit the original trial's data and cutoff, then freeze the observation annotations."""
    from ml.selloff_pretraining import prepare_item_rates

    spec = json.loads((original / "trial.json").read_bytes())
    source = original / "training.parquet"
    if digest(market) != spec["snapshot_sha256"] or digest(source) != spec["frame_sha256"]:
        raise ValueError("The market and frame must match the original trial")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (root / "trial.json").exists():
        raise FileExistsError("Trial already sealed")
    prepared = prepare_coverage_training(market, pd.read_parquet(source))
    frame_path = root / "training.parquet"
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        staged = Path(scratch) / "frame"
        prepared.to_parquet(staged, index=False)
        try:
            os.link(staged, frame_path)
        except FileExistsError:
            if digest(staged) != digest(frame_path):
                raise ValueError("Existing training data differs from the prepared frame") from None
    rates_path = root / "rates.json"
    rates = prepare_item_rates(market, prepared, spec["cutoff"])
    if rates_path.exists():
        if json.loads(rates_path.read_bytes()) != rates:
            raise ValueError("Existing historical item rates differ")
    else:
        seal(rates_path, rates)
    start = (int(time.time()) // HORIZON_S + 1) * HORIZON_S
    seal(
        root / "trial.json",
        {
            "version": VERSION,
            "revision": revision,
            "parent_revision": spec["revision"],
            "snapshot_sha256": spec["snapshot_sha256"],
            "parent_frame_sha256": spec["frame_sha256"],
            "frame_sha256": digest(frame_path),
            "cutoff": spec["cutoff"],
            "start": start,
            "end": start + 14 * DAY,
            "primary_policies": list(PRIMARY),
            "secondary_policy": ARCHIVE,
            "rates_sha256": digest(rates_path),
        },
    )


def choices(training, candidates, spec, rates):
    from ml.selloff_pretraining import archive_watch

    scored = coverage_watches(training, candidates, spec["cutoff"])
    if scored is None:
        raise ValueError("Frozen training has insufficient support")
    scored[ARCHIVE] = archive_watch(rates, scored)
    fields = [
        "item_id",
        "reference_gp",
        *WATCHES,
        "coverage_probability",
        "onset_probability",
        "onset_item_baseline",
        "joint_onset_probability",
        "joint_item_probability",
    ]
    chosen = scored.loc[scored[list(WATCHES)].any(axis=1), fields]
    return {
        "candidate_count": len(candidates),
        "eligible_count": len(scored),
        "rows": chosen.to_dict("records"),
    }


def capture(root):
    from ml.selloff_order_trial import settle_orders, snapshot_orders

    spec = json.loads((root / "trial.json").read_bytes())
    manifest(spec)
    now = time.time()
    ts = (int(now) // HORIZON_S + 1) * HORIZON_S
    if ts < spec["start"] or ts - now > 300:
        raise ValueError("Run during the five minutes before the half-hour")
    with tempfile.TemporaryDirectory(dir=root) as directory:
        market = Path(directory) / "market.db"
        checkpoint(market, ts, execution_inputs=True)
        current = root / "forecasts" / f"{ts}.json"
        if ts < spec["end"] and not current.exists():
            frame = root / "training.parquet"
            if digest(frame) != spec["frame_sha256"]:
                raise ValueError("Frozen training frame changed")
            rate_file = root / "rates.json"
            if digest(rate_file) != spec["rates_sha256"]:
                raise ValueError("Frozen historical probabilities changed")
            record = choices(
                pd.read_parquet(frame),
                features_at(market, ts),
                spec,
                json.loads(rate_file.read_bytes()),
            )
            record["rows"] = snapshot_orders(market, ts, record["rows"])
            record.update(as_of=ts, issued_at=int(time.time()), revision=spec["revision"])
            seal(current, record, deadline=ts)
        for path in sorted((root / "forecasts").glob("*.json")):
            decision = int(path.stem)
            out = root / "outcomes" / path.name
            # Keep the full quality warmup inside the twelve-hour market slice.
            if 2 * 3600 <= ts - decision <= 9 * 3600 and not out.exists():
                seal(out, grade(market, json.loads(path.read_bytes()), int(time.time())))
            orders = root / "execution" / path.name
            if 7 * 3600 <= ts - decision <= 9 * 3600 and not orders.exists():
                original = json.loads(path.read_bytes())
                graded_at = int(time.time())
                rows = settle_orders(
                    market, {"ts": decision, "orders": original["rows"]}, now=graded_at
                )
                seal(orders, {"as_of": decision, "graded_at": graded_at, "rows": rows})
    if ts >= spec["end"] + 7 * 3600:
        (root / "finished").touch()


def grade(market, record, as_of):
    from ml.selloff_bounds import bound_watches

    rows = record["rows"]
    if rows:
        frame = pd.DataFrame(rows, columns=["item_id", "reference_gp", *WATCHES]).assign(
            ts=record["as_of"]
        )
        graded = bound_watches(market, frame, as_of=as_of)
        rows = graded.astype(object).where(graded.notna(), None).to_dict("records")
    return {"as_of": record["as_of"], "graded_at": as_of, "rows": rows}


def results(root, *, market=None, now=None):
    """Audit scheduled clocks, recovering missing grades from a supplied archive."""
    from ml.selloff_bounds import paired_bounds

    now = int(time.time()) if now is None else now
    spec = json.loads((root / "trial.json").read_bytes())
    primary, secondary = manifest(spec)
    policies = (*primary, secondary)
    scheduled = range(spec["start"], min(spec["end"], now + 1), HORIZON_S)
    missed, empty, open_windows, awaiting = [], [], [], []
    grades = []
    recovered = []
    captured = 0
    lead = []
    for ts in scheduled:
        path = root / "forecasts" / f"{ts}.json"
        if not path.exists():
            missed.append(ts)
            continue
        record = json.loads(path.read_bytes())
        if (
            record["as_of"] != ts
            or not ts - 300 <= record["issued_at"] < ts
            or record["revision"] != spec["revision"]
        ):
            raise ValueError(f"Invalid prospective record for {ts}")
        captured += 1
        lead.append(ts - record["issued_at"])
        picks = record["rows"]
        if not picks:
            if record["eligible_count"]:
                raise ValueError(f"Missing watches on eligible clock {ts}")
            empty.append(ts)
            continue
        if len({r["item_id"] for r in picks}) != len(picks) or any(
            sum(r[p] is True for r in picks) != 1 for p in policies
        ):
            raise ValueError(f"Expected one watch per policy at {ts}")
        if now < ts + HORIZON_S + FIVE_KNOWN_S - BUCKET_S:
            open_windows.append(ts)
            continue
        out = root / "outcomes" / path.name
        if out.exists():
            observed = json.loads(out.read_bytes())
            if observed["graded_at"] > now:
                awaiting.append(ts)
                continue
        elif market is not None:
            observed = grade(market, record, now)
            recovered.append(ts)
        else:
            awaiting.append(ts)
            continue
        graded = pd.DataFrame(observed["rows"])
        expected = (
            pd.DataFrame(picks).set_index("item_id")[["reference_gp", *policies]].sort_index()
        )
        actual = graded.set_index("item_id")[["reference_gp", *policies]].sort_index()
        if observed["as_of"] != ts or not graded.ts.eq(ts).all() or not actual.equals(expected):
            raise ValueError(f"Grades do not match the sealed choices for {ts}")
        grades.append(graded)
    summary = {
        "start": spec["start"],
        "end": spec["end"],
        "as_of": now,
        "scheduled": len(scheduled),
        "sealed": captured,
        "graded_clocks": len(grades),
        "missed": missed,
        "no_scoreable_items": empty,
        "recovered_from_market": recovered,
        "open_windows": open_windows,
        "awaiting_grade": awaiting,
        "minimum_issue_lead_seconds": min(lead, default=None),
        "comparisons": {},
    }
    if grades:
        combined = pd.concat(grades, ignore_index=True)
        for a, b in [
            *combinations(primary, 2),
            (secondary, "onset_baseline_watch"),
            (secondary, "onset_watch"),
        ]:
            pair = paired_bounds(combined, a, b)
            pair.pop("per_clock")
            summary["comparisons"][f"{a} vs {b}"] = pair
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("prepare")
    init.add_argument("directory", type=Path)
    init.add_argument("market", type=Path)
    init.add_argument("original", type=Path)
    init.add_argument("--revision", required=True)
    run = sub.add_parser("capture")
    run.add_argument("directory", type=Path)
    report = sub.add_parser("results")
    report.add_argument("directory", type=Path)
    report.add_argument("--market", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.directory, args.market, args.original, args.revision)
    elif args.action == "results":
        print(json.dumps(results(args.directory, market=args.market), indent=2))
    else:
        capture(args.directory)


if __name__ == "__main__":
    main()
