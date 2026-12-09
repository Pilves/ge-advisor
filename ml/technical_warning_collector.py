"""Seal the fixed seven-arm November 20–26 warning models from completed ML market archives."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from contextlib import closing
from pathlib import Path

from ml.market_checkpoint_feed import completed

HOUR = 3600
FIRST = 1795132800  # November 20 00:00 UTC
END = FIRST + 7 * 24 * HOUR
REVISION = "ea9f6f60425b1854cba67f7f4448e8ffafdce927"
ML = Path.home() / ".local/share/ge-advisor/ml"
RUNTIME = ML / "native-picks/registered-20261120/runtime" / REVISION
PYTHON = RUNTIME / ".venv/bin/python"
ARCHIVE = ML / "native-vintages-20261120"
CHECKPOINTS = ML / "market-checkpoints"
STORE = ML / "technical-signals"
STATE = STORE / "warning-collection-20261120"
FORECASTS = STORE / "forecasts"
ARMS = {"base", "trend", "flow", "combined", "item", "identity", "identity_ta"}


def save(path, value):
    part = path.with_suffix(".part")
    with part.open("w") as f:
        json.dump(value, f, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    part.replace(path)


def filehash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def newest(archive, now, issue, checkpoints=CHECKPOINTS):
    dates = sorted((archive / "daily").glob("????-??-??"))
    choices = []
    for pointer in [*dates, archive / "outcome"]:
        try:
            directory = pointer.resolve(strict=True)
            if directory.parent != archive / "releases" and directory != archive / "outcome":
                raise ValueError("Market archive pointer outside its public release directory")
            data = json.loads((directory / "source.json").read_text())
            arrival = data.get("outcome_archived_at", data.get("archived_at"))
            if arrival < min(now, issue) and (directory / "full.db").is_file():
                choices.append(
                    (
                        data["release_started_at"],
                        arrival,
                        data["release"],
                        directory / "full.db",
                        data,
                    )
                )
        except FileNotFoundError:
            continue  # Rotation between directory enumeration and open. Retry on the next poll.
    for path, _, data in completed(checkpoints, min(now, issue)):
        choices.append((data["started_at"], data["archived_at"], data["release"], path, data))
    # A copy can be newer and still lack this issue's required feature hour.
    sources = sorted(choices, key=lambda c: c[:3], reverse=True)
    for _, _, _, path, data in sources:
        try:
            if probe(path, issue, now)[0] == "available":
                return path, data
        except FileNotFoundError:
            continue
    if sources:
        return sources[0][-2:]


def probe(path, issue, as_of):
    uri = path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as c:
        if c.execute("PRAGMA application_id").fetchone()[0] != 0x47454D31:
            raise ValueError("Expected split public market")
        row = c.execute(
            "SELECT fetched_at,n_items,http_status FROM fetch_log WHERE endpoint='1h' AND ts=?",
            (issue - 2 * HOUR,),
        ).fetchone()
    if not row or row[2] != 200 or row[1] <= 0 or row[0] < issue - HOUR:
        return "missing_required_hour", None
    if row[0] >= as_of:
        return "receipt_not_yet_available", row[0]
    return "available", row[0]


def check_seal(path, issue, source_sha=None):
    r = json.loads(path.read_bytes())
    actual = {k[:-6] for k in r["rows"][0] if k.endswith("_watch")}
    if (
        r["issue"] != issue
        or r["model"] != "hourly-technical-signals-v1"
        or actual != ARMS
        or not r["input_receipts_before"] <= r["generated_at"] <= r["issued_at"] < issue
        or source_sha is not None
        and r["market_sha256"] != source_sha
    ):
        raise ValueError("Existing forecast is inconsistent with the registered seal")
    return {
        "sealed_at": r["issued_at"],
        "forecast_sha256": filehash(path),
        "market_sha256": r["market_sha256"],
        "candidates": len(r["rows"]),
        "orders": len(r["orders"]),
    }


def run_sealer(market, issue, as_of, output):
    deadline = issue - time.time()
    if deadline <= 0:
        return "deadline_elapsed", ""
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(STATE / "pins"),
        "PYTHONPATH": os.pathsep.join((str(RUNTIME), str(RUNTIME / "src"))),
    }
    try:
        result = subprocess.run(
            [
                str(PYTHON),
                "-B",
                "-m",
                "ml.technical_forecast",
                str(market),
                str(issue),
                "--as-of",
                str(as_of),
                "--seal",
                str(output),
            ],
            cwd=RUNTIME,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=deadline,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "deadline_elapsed", ""
    return (
        "model_completed" if result.returncode == 0 else "model_rejected_input",
        result.stdout.strip().splitlines()[-1][:320] if result.stdout.strip() else "",
    )


def attempt(source, issue, output, job, run=run_sealer, clock=time.time):
    path, provenance = source
    sha = provenance["source_market_sha256"]
    checkpoint = provenance.get("source_kind") == "hourly_market_checkpoint"
    marker = path.with_suffix(".json") if checkpoint else path.parent / "source.json"
    with tempfile.TemporaryDirectory(dir=job / "pins", prefix="issue-") as d:
        pinned = Path(d) / "market.db"
        # A hard link changes ctime on the shared source and can invalidate a concurrent seal.
        try:
            subprocess.run(
                ["cp", "--reflink=auto", "--", str(path), str(pinned)],
                check=True,
                capture_output=True,
                timeout=max(1, issue - clock()),
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise OSError("Could not copy the public snapshot before its issue time") from error
        if pinned.samefile(path):
            raise ValueError("The sealer requires an independent snapshot inode")
        marker_bytes = marker.read_bytes()
        raw = json.loads(marker_bytes)
        marker_sha = hashlib.sha256(marker_bytes).hexdigest()
        identity_changed = (
            marker_sha != provenance["checkpoint_marker_sha256"]
            if checkpoint
            else raw["release"] != provenance["release"]
        )
        if raw["source_market_sha256"] != sha or identity_changed:
            raise ValueError("Market provenance changed while copying")
        start = int(clock())
        completion = raw.get("outcome_archived_at", raw["archived_at"])
        if completion >= min(start, issue):
            raise ValueError("Market copy was incomplete when the warning could be issued")
        state, receipt = probe(pinned, issue, start)
        log = {
            "started_at": start,
            "release": provenance["release"],
            "archived_at": completion,
            "source_sha256": sha,
            "source_kind": "hourly_market_checkpoint" if checkpoint else "ordinary_release",
            "source_marker_sha256": marker_sha,
            "feature_bar": issue - 2 * HOUR,
            "feature_receipt": receipt,
            "status": state,
        }
        if checkpoint:
            log["checkpoint_marker"] = raw
        if state != "available":
            return log
        if filehash(pinned) != sha:
            raise ValueError("Pinned public market hash differs from the archive manifest")
        status, detail = run(pinned, issue, start, output)
        log.update(status=status, message=detail, finished_at=int(clock()))
        if output.exists():
            log.update(status="sealed", **check_seal(output, issue, sha))
        return log


def tick(now):
    active = None
    for t in range(FIRST, min(END, now // HOUR * HOUR + HOUR + 1), HOUR):
        datafile = STATE / "hours" / f"{t}.json"
        output = FORECASTS / f"{t}.json"
        h = json.loads(datafile.read_text()) if datafile.exists() else {"issue": t, "attempts": []}
        if h.get("status") in {"sealed", "missed", "invalid_existing_seal"}:
            continue
        if output.exists():
            try:
                h.update(status="sealed", **check_seal(output, t))
            except (KeyError, ValueError, IndexError) as e:
                h.update(status="invalid_existing_seal", reason=str(e))
        elif t <= now:
            h.update(status="missed", reason=h.get("status", "collector_not_running_before_issue"))
        elif now < t - 50 * 60:
            active = (t, "awaiting_publication_allowance")
            if h.get("status") == active[1]:
                continue
            h["status"] = active[1]
        else:
            try:
                source = newest(ARCHIVE, now, t)
                if source is None:
                    h["status"] = "no_archived_source"
                else:
                    sha = source[1]["source_market_sha256"]
                    previous = next(
                        (a for a in reversed(h["attempts"]) if a["source_sha256"] == sha), None
                    )
                    if previous and previous["status"] != "receipt_not_yet_available":
                        active = (t, h["status"])
                        continue
                    a = attempt(source, t, output, STATE)
                    h["attempts"].append(a)
                    h["status"] = a["status"]
                    if a["status"] == "sealed":
                        h.update(check_seal(output, t, sha))
            except (OSError, ValueError, sqlite3.Error, KeyError) as e:
                h["status"] = "archive_or_runner_error"
                h["detail"] = str(e)[:320]
            active = (t, h["status"])
        save(datafile, h)
    return active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--once", action="store_true")
    choice.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    os.setpriority(os.PRIO_PROCESS, 0, max(12, os.getpriority(os.PRIO_PROCESS, 0)))
    cpu = max(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    for d in (STATE, STATE / "hours", STATE / "pins", FORECASTS):
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not PYTHON.is_file() or not (RUNTIME / "ml/technical_forecast.py").is_file():
        raise SystemExit("Pinned technical-warning runtime unavailable")
    with (STATE / "collector.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A technical warning collector is already running") from None
        for d in (STATE / "pins").glob("issue-*"):
            if d.is_dir() and not d.is_symlink():
                shutil.rmtree(d)
        script_sha = filehash(Path(__file__))
        while True:
            now = int(time.time())
            active = tick(now)
            finished = now >= END - HOUR
            save(
                STATE / "status.json",
                {
                    "phase": "finished" if finished else "watching",
                    "pid": os.getpid(),
                    "checked_at": now,
                    "active": active,
                    "cpu": cpu,
                    "nice": os.getpriority(os.PRIO_PROCESS, 0),
                    "runtime_revision": REVISION,
                    "script_sha256": script_sha,
                    "first_issue": FIRST,
                    "last_issue": END - HOUR,
                },
            )
            if args.once or finished:
                return
            time.sleep(60)


if __name__ == "__main__":
    main()
