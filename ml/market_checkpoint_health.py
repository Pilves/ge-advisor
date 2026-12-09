"""Validate a manual market checkpoint with independent one-second loopback health polls."""

import concurrent.futures
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime

from ml import market_checkpoint as checkpoint

PORTS = (8710, 8711)


def measure(port, scheduled):
    started = time.time()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/healthz", timeout=5) as response:
            code = response.status
    except (OSError, ValueError, urllib.error.URLError) as exc:
        code = str(exc)
    return {
        "port": port,
        "scheduled_at": scheduled,
        "started_at": started,
        "finished_at": time.time(),
        "status": code,
    }


def validate(root):
    markers = set(root.glob("market-*.json"))
    requests = []
    origin = time.time()
    steady = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as scheduler:

        def poll(second):
            requests.extend(scheduler.submit(measure, port, origin + second) for port in PORTS)

        poll(0)
        if any(task.result()["status"] != 200 for task in requests):
            raise RuntimeError("Initial health check failed before the manual capture")
        proc = subprocess.Popen(
            ["systemctl", "--user", "start", "ge-advisor-ml-market-checkpoint.service"]
        )
        second = 1
        while True:
            time.sleep(max(0, steady + second - time.monotonic()))
            poll(second)
            if proc.poll() is not None:
                break
            if time.monotonic() - steady >= 295:
                raise TimeoutError("Manual validation exceeded its budget")
            second += 1
        rows = [task.result() for task in requests]
    new = sorted(set(root.glob("market-*.json")) - markers)
    marker = json.loads(new[0].read_bytes()) if len(new) == 1 else None
    accepted = bool(
        marker
        and proc.returncode == 0
        and all(r["status"] == 200 and r["started_at"] - r["scheduled_at"] < 0.3 for r in rows)
    )
    return {
        "verified": accepted,
        "checked_at": datetime.now(UTC).isoformat(),
        "marker": marker,
        "observations": rows,
        "service_exit": proc.returncode,
    }


if __name__ == "__main__":
    try:
        report = validate(checkpoint.CHECKPOINTS)
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"Checkpoint verification failed: {exc}")
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["verified"] else 1)
