"""Collect and settle the four-hour paper study from completed public market archives."""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ml import day_low_forward, day_low_watch, market_checkpoint_feed, native_vintages
from ml.selloff_trial import digest, seal

HOUR = 3600
NATIVE_VERIFIER = "3ac8f85de3f8379955d253146c65aa89198615638c0f91a393f7f280c3db490a"


def read(path):
    return json.loads(path.read_bytes())


def atomic(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, sort_keys=True) + "\n")
    tmp.replace(path)


def write_witness(root, issue):
    receipt = root / "receipts" / f"{issue}.json"
    if not receipt.exists():
        path = root / "forecasts" / f"{issue}.json"
        fingerprint = digest(path)
        seal(receipt, {"issue": issue, "seen_ns": time.time_ns(), "forecast_sha256": fingerprint})
    return read(receipt)


def sources(archive, checkpoints, before):
    for marker in sorted((archive / "daily").glob("*/source.json"), reverse=True):
        # The daily directory can be atomically retargeted during enumeration.
        try:
            marker = marker.resolve(strict=True)
            raw = marker.read_bytes()
        except FileNotFoundError:
            continue
        yield marker.parent / "full.db", raw, json.loads(raw), marker
    if checkpoints is not None:
        for path, raw, meta in market_checkpoint_feed.completed(checkpoints, before):
            yield path, raw, meta, path.with_suffix(".json")


def forecast_on_copy(root, issue, out, path, raw, meta, marker):
    # A private inode keeps competing archival readers' hard links and rotation
    # from changing ctime on the file guarded by the registered sealer.
    with tempfile.TemporaryDirectory(prefix="day-low-source-") as tmp:
        folder = Path(tmp)
        market = folder / "full.db"
        subprocess.run(["cp", "--reflink=auto", "--", path, market], check=True)
        if digest(market) != meta["source_market_sha256"]:
            raise ValueError("Published full market digest mismatch during capture")
        original = marker.read_bytes()
        original_sha = hashlib.sha256(original).hexdigest()
        if "checkpoint_marker_sha256" in meta:
            if meta["checkpoint_marker_sha256"] != original_sha:
                raise ValueError("Hourly checkpoint receipt changed during capture")
        elif original != raw:
            raise ValueError("Ordinary archive receipt changed during capture")
        (folder / "source.json").write_bytes(raw)
        # The immutable forecast refers to the exact marker read by the sealer. Keep
        # both markers after this copy and the rotating source have been removed.
        receipt = root / "source-receipts" / str(issue) / (original_sha + ".json")
        evidence = {
            "issue": issue,
            "source_path": str(path),
            "original_marker": original.decode(),
            "original_marker_sha256": original_sha,
            "sealer_marker": raw.decode(),
            "sealer_marker_sha256": hashlib.sha256(raw).hexdigest(),
            "market_sha256": meta["source_market_sha256"],
            "archived_at": meta["archived_at"],
        }
        if not receipt.is_file():
            seal(receipt, evidence)
        elif read(receipt) != evidence:
            raise ValueError("Existing source receipt differs from the staged input")
        day_low_watch.forecast(market, issue, out)


def attempt(root, archive, issue, now, checkpoints=None):
    out = root / "forecasts" / f"{issue}.json"
    if out.is_file():
        w = write_witness(root, issue)
        return "sealed" if w["seen_ns"] < issue * 10**9 else "observed_late"
    earliest = issue - 48 * 60
    if now < earliest:
        return "waiting_for_hourly_bar"
    hour = root / "hours" / f"{issue}.json"
    tried = read(hour) if hour.is_file() else {}
    for path, raw, meta, marker in sources(archive, checkpoints, min(issue, now)):
        fingerprint = meta["source_market_sha256"]
        if (
            meta["archived_at"] >= now
            or meta["archived_at"] <= issue - HOUR
            or fingerprint in tried
        ):
            continue
        try:
            forecast_on_copy(root, issue, out, path, raw, meta, marker)
        except FileNotFoundError:
            continue
        except subprocess.CalledProcessError as exc:
            if not path.exists():
                continue
            raise OSError(f"Could not stage the public market copy: {path}") from exc
        except (ValueError, TimeoutError) as exc:
            tried[fingerprint] = str(exc)
            atomic(hour, tried)
            continue
        witness = write_witness(root, issue)
        return "sealed" if witness["seen_ns"] < issue * 10**9 else "observed_late"
    return "no_fresh_supported_archive"


def native_orders(verifier, native_job):
    """Run the already-pinned independent engine receipt verifier in a separate interpreter."""
    if digest(verifier) != NATIVE_VERIFIER:
        raise ValueError("Registered native receipt verifier differs")
    response = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.day_low_forward_run",
            "--native-only",
            str(verifier),
            str(native_job),
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return {int(k): v for k, v in json.loads(response.stdout).items()}


def native_only(path, job):
    if digest(path) != NATIVE_VERIFIER:
        raise ValueError("Registered native receipt verifier differs")
    spec = importlib.util.spec_from_file_location("registered_native_receipts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    orders = {}
    for t in range(native_vintages.FIRST_ISSUE, native_vintages.ISSUE_END, HOUR):
        status, data = module.verify_record(job, t)
        if status == "witnessed":
            orders[t] = data[0]["engine"]
        elif status == "abstained":
            orders[t] = None
    print(json.dumps(orders, allow_nan=False))


def run(root, archive, native, verifier, checkpoints=None):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    (root / "hours").mkdir(exist_ok=True)
    with (root / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            now = int(time.time())
            issue = max(native_vintages.FIRST_ISSUE, (now // HOUR + 1) * HOUR)
            if issue < native_vintages.ISSUE_END:
                try:
                    status = attempt(root, archive, issue, now, checkpoints)
                except (OSError, ValueError, KeyError) as exc:
                    status = f"retry archive: {exc}"
            else:
                terminal = archive / "outcome" / "full.db"
                ready = terminal.is_file() and (terminal.parent / "source.json").is_file()
                if ready or now >= native_vintages.GRACE_END + 900:
                    report = root / "results.json"
                    if not report.exists():
                        if ready:
                            marker = read(terminal.parent / "source.json")
                            if marker["source_market_sha256"] != digest(terminal):
                                raise ValueError("Terminal market archive digest differs")
                        native_picks = native_orders(verifier, native)
                        grade = day_low_forward.grade(
                            root, terminal if ready else None, native_picks, as_of=now
                        )
                        seal(report, grade)
                    status = "graded" if ready else "terminal_archive_missing"
                else:
                    status = "waiting_for_outcomes"
            atomic(
                root / "state.json",
                {
                    "pid": os.getpid(),
                    "checked_at": now,
                    "issue": issue,
                    "status": status,
                    "first_issue": native_vintages.FIRST_ISSUE,
                    "last_issue": native_vintages.ISSUE_END - HOUR,
                },
            )
            if status in ("graded", "terminal_archive_missing"):
                return
            time.sleep(30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-only", nargs=2, type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--native", type=Path)
    p.add_argument("--verifier", type=Path)
    opts = p.parse_args()
    if opts.native_only:
        native_only(*opts.native_only)
    elif all((opts.root, opts.archive, opts.native, opts.verifier)):
        run(opts.root, opts.archive, opts.native, opts.verifier, opts.checkpoints)
    else:
        p.error("Supply the paper root, archive, native job and pinned verifier")
