"""Finish the registered four-wallet comparison when its historical price archive arrives."""

import argparse
import fcntl
import json
import os
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ml import funded_slate_inputs as inputs
from ml import funded_slate_results as results
from ml.native_vintages import file_hash, save_json
from ml.october_wallet import archive_progress, require, transient, utc

BASE = Path(__file__).resolve().parents[1]
DEFAULT_SCORER = inputs.AREA.parent / "october-wallet/scorer-53e67cf"


def worker(stage, args, logdir, cpu=None):
    argv = (["taskset", "-c", str(cpu)] if cpu is not None else []) + list(args)
    with (logdir / f"{stage}.log").open("a") as log:
        log.write(f"\n[{utc(time.time())}] started {stage}\n")
        log.flush()
        with subprocess.Popen(argv, cwd=BASE, stdout=log, stderr=subprocess.STDOUT) as child:
            marker = logdir / f"{stage}.state.json"
            state = {"stage": stage, "pid": child.pid, "started_utc": utc(time.time())}
            save_json(marker, state)
            code = child.wait()
            save_json(marker, {**state, "finished_utc": utc(time.time()), "exit": code})
            if code:
                raise subprocess.CalledProcessError(code, argv)


def wait_source(area, poll):
    required = inputs.BOUNDS.starts("score", "5m")[-1] + 300
    while not (area / "score").exists():
        try:
            progress = archive_progress(required)
        except sqlite3.OperationalError as exc:
            if not transient(exc):
                raise
            progress = {"transient_journal_read": str(exc)}
        if progress.get("next_start", 0) >= required:
            return
        save_json(
            area / "status.json",
            {
                "stage": "waiting_for_score_source",
                "required_cursor": required,
                "updated_utc": utc(time.time()),
                **progress,
            },
        )
        time.sleep(poll)


def report_to_owner(area, result):
    marker = f"<!-- funded-slate-{inputs.PROTOCOL_SHA[:16]} -->"
    rows = []
    for arm in results.ARMS:
        m = result["metrics"][arm]
        rows.append(
            f"| {arm} | {m['half']['primary_per_available_slot_hour']:,.0f} | "
            f"{m['full']['primary_per_available_slot_hour']:,.0f} |"
        )
    decision = "passed" if result["passes_all"] else "missed"
    switches = [result["diagnostics"]["slate"][f]["changed_item_sets"] for f in results.FILLS]
    body = (
        f"\n## Quantities actually posted · {utc(time.time())}\n\n"
        "On the October 11–14 historical replay, four independent accounts used 100M and "
        "eight slots each. Returns below are after tax per available slot-hour with leftover "
        "stock valued at the lower of cost and closing net price.\n\n"
        "| Picker | Conservative fills | Generous fills |\n|---|---:|---:|\n"
        + "\n".join(rows)
        + f"\n\nScoring the funded quantities changed {switches[0]} / "
        f"{switches[1]} selections on the respective account paths and {decision} the "
        "registered return, cash and paired-day requirements against all three controls. "
        "[Final wallets and daily gains](slate-funding/results.json)\n\n" + marker + "\n"
    )
    with (area.parent / "FOR_CLAUDE.md").open("a+") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        fp.seek(0)
        if marker not in fp.read():
            fp.write(body)
            fp.flush()
            os.fsync(fp.fileno())


def run(scorer, poll):
    area = inputs.AREA
    area.mkdir(exist_ok=True, parents=True)
    require(file_hash(inputs.PROTOCOL) == inputs.PROTOCOL_SHA, "Study protocol changed")
    with (area / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = area / "status.json"
        logs, scratch = (area / s for s in ("logs", "scratch"))
        logs.mkdir(exist_ok=True)
        scratch.mkdir(exist_ok=True)

        def stage(name):
            save_json(status, {"stage": name, "updated_utc": utc(time.time())})

        def source(name):
            worker(
                f"input-{name}", [sys.executable, "-uB", "-m", "ml.funded_slate_inputs", name], logs
            )

        try:
            if not (area / "fit/manifest.json").exists():
                stage("train_and_fit")
                source("train")
                source("fit")
            wait_source(area, poll)
            stage("authenticate_score_source")
            source("score")
            stage("funded_wallets")
            cpus = sorted(os.sched_getaffinity(0))[:2]

            def run_arm(arm, cpu):
                worker(
                    arm,
                    [
                        sys.executable,
                        "-I",
                        "-uB",
                        BASE / "ml/funded_slate_score.py",
                        "--scorer",
                        scorer,
                        "--source",
                        area / "score",
                        "--fit",
                        area / "fit",
                        "--arm",
                        arm,
                        "--output",
                        area / f"{arm}.json",
                        "--scratch",
                        scratch,
                    ],
                    logs,
                    cpu,
                )

            def lane(index):
                for arm in results.ARMS[index :: len(cpus)]:
                    run_arm(arm, cpus[index])

            with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
                list(pool.map(lane, range(len(cpus))))
            stage("reconcile")
            result = results.publish(area)
            report_to_owner(area, result)
            save_json(
                status,
                {
                    "stage": "complete",
                    "finished_utc": utc(time.time()),
                    "results_sha256": file_hash(area / "results.json"),
                },
            )
        except Exception as error:
            old = json.loads(status.read_bytes()) if status.exists() else {}
            save_json(
                status,
                {
                    "stage": "retry" if transient(error) else "failed",
                    "failed_stage": old.get("stage"),
                    "updated_utc": utc(time.time()),
                    "error": str(error),
                },
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorer", type=Path, default=DEFAULT_SCORER)
    parser.add_argument("--poll", type=int, default=90)
    args = parser.parse_args()
    if args.poll <= 0:
        parser.error("--poll must be positive")
    try:
        run(args.scorer.resolve(), args.poll)
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(75 if transient(error) else 65)
