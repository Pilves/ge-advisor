"""Rehearse a cold Rust writer and reader against a disconnected market replay.

    python -m scripts.rust_ingest_smoke market.db --image rust-tag --previous python-tag \
        --clock-library /path/to/libfaketime.so.1

Run with a checkpointed market, two local release images and a trusted Debian
trixie libfaketime.so.1. Only the Rust test processes preload the supplied code.
The replay container has loopback only. No host ports or existing volumes are used.
"""

import argparse
import json
import re
import shutil
import statistics
import subprocess
import time
from collections import Counter
from contextlib import ExitStack
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from deploy import update
from scripts import _rust_ingest_replay as replay
from scripts.rust_baseline import _prepare
from scripts.rust_release_smoke import docker, local

HELPER = (update.PYTHON, "-B", "-u", "/replay.py")


def _logs(cid: str) -> str:
    return subprocess.check_output(["docker", "logs", cid], text=True, stderr=subprocess.STDOUT)


def _start(stack: ExitStack, network: str, *args: str) -> str:
    # Register cleanup before start, including for a stuck or crashing duplicate writer.
    cid = docker("create", "--pull=never", "--read-only", "--cpus=1", f"--network={network}", *args)
    if not re.fullmatch("[0-9a-f]{64}", cid):
        raise RuntimeError("Expected a disposable container ID")
    stack.callback(docker, "rm", "-f", "-v", cid)
    if docker("inspect", "-f", "{{.HostConfig.NetworkMode}}", cid) != network:
        raise RuntimeError("Unexpected network access")
    docker("start", cid)
    return cid


def _result(cid: str, timeout: int) -> tuple[int, str]:
    status = subprocess.check_output(["docker", "wait", cid], text=True, timeout=timeout)
    return int(status), _logs(cid)


def _traffic(log: str) -> dict:
    calls = [json.loads(line) for line in log.splitlines() if line.startswith("{")]
    endpoints = Counter(c["endpoint"] for c in calls)
    success = {c["endpoint"] for c in calls if c["status"] == 200}
    if set(endpoints) != success or success != {"latest", "mapping", "5m", "1h"}:
        raise RuntimeError(f"Unexpected or missing bulk requests: {endpoints}")
    if any(c["ua"] != replay.AGENT for c in calls):
        raise RuntimeError("Unexpected Wiki User-Agent")
    for call in calls:
        match call["endpoint"], call["status"]:
            case (_, 200) | ("latest", 503) | ("5m" | "1h", 404):
                pass
            case _:
                raise RuntimeError(f"Unexpected bulk response: {call}")
    statuses = [c["status"] for c in calls if c["endpoint"] == "latest"]
    if statuses[0] != 503 or any(s != 200 for s in statuses[1:]):
        raise RuntimeError(f"Missing outage or retry: {statuses}")
    gaps = [b["at"] - a["at"] for a, b in pairwise(calls)]
    # Gap between loopback arrivals permits 100 ms of scheduler jitter on the 2s start limit.
    if min(gaps) < 1.9:
        raise RuntimeError(f"Requests arrived too close together: {min(gaps):.4f}s")
    return {
        "requests": dict(endpoints),
        "latest_statuses": statuses,
        "min_arrival_gap_s": round(min(gaps), 4),
        "median_arrival_gap_s": round(statistics.median(gaps), 4),
    }


def _service_args(folder: Path, volume: str, clock: int) -> list[str]:
    env = {
        "LD_PRELOAD": "/clock.so",
        "TZ": "UTC",
        "FAKETIME_DONT_FAKE_MONOTONIC": "1",
        "FAKETIME": datetime.fromtimestamp(clock, UTC).strftime("@%Y-%m-%d %H:%M:%S"),
        "GE_HOST": "127.0.0.1",
        "GE_DB_PATH": "/data/ge-advisor.db",
        "GE_USER_AGENT": replay.AGENT,
        "GE_API_BASE": f"http://127.0.0.1:{replay.PORT}/v2/osrs",
        "GE_PUBLIC_ORIGIN": "https://game.example",
    }
    return [
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=32m",
        "-v",
        f"{volume}:/data",
        "-v",
        f"{folder}/clock.so:/clock.so:ro",
        *(arg for k, v in env.items() for arg in ("-e", f"{k}={v}")),
    ]


def rehearse(snapshot: Path, image: str, previous: str, clock_library: Path) -> dict:
    image, previous = local(image), local(previous)
    if not update.rust_runtime(image) or update.rust_runtime(previous):
        raise ValueError("Supply the local Rust release and its previous Python image")
    if not clock_library.is_file():
        raise ValueError("Expected a trusted local libfaketime.so.1")
    with TemporaryDirectory(prefix="ge-ingest-") as tmp, ExitStack() as stack:
        folder = Path(tmp)
        cfg, digest, latest = _prepare(snapshot, folder)
        clock = latest // 300 * 300 + 150
        library = shutil.copyfile(clock_library, folder / "clock.so")
        with library.open("rb") as f:
            if f.read(4) != b"\x7fELF":
                raise ValueError("Expected an ELF libfaketime.so.1")
        library.chmod(0o644)  # The disposable container runs as UID 10001.
        shutil.copyfile(replay.__file__, folder / "replay.py")
        shutil.copyfile(update.__file__, folder / "probe.py")
        volume = docker("volume", "create")
        if not re.fullmatch("[0-9a-f]{64}", volume):
            raise RuntimeError("Expected a new anonymous volume")
        stack.callback(docker, "volume", "rm", volume)

        helper = (
            "--user=0",
            "--entrypoint",
            update.PYTHON,
            "-v",
            f"{cfg.db_path}:/snapshot.db:ro",
            "-v",
            f"{folder}/replay.py:/replay.py:ro",
        )
        mock = _start(
            stack,
            "none",
            *helper,
            "-v",
            f"{folder}/probe.py:/probe.py:ro",
            previous,
            *HELPER[1:],
            "serve",
        )
        deadline = time.monotonic() + 30
        while "ready" not in _logs(mock).splitlines():
            if (
                time.monotonic() >= deadline
                or docker("inspect", "-f", "{{.State.Running}}", mock) != "true"
            ):
                raise RuntimeError(f"Replay server failed to start: {_logs(mock)[-500:]}")
            time.sleep(0.25)

        def service(role, port):
            return _start(
                stack,
                f"container:{mock}",
                *_service_args(folder, volume, clock),
                "-e",
                f"GE_PORT={port}",
                image,
                role,
            )

        start = time.monotonic()
        cutoff = int(time.time()) + 1
        private = service("run", 8710)
        docker("exec", mock, *HELPER, "outage")
        probe = subprocess.run(
            ["docker", "exec", private, "ge-advisor", "healthcheck"],
            text=True,
            capture_output=True,
            timeout=10,
        )
        if probe.returncode != 1 or "unhealthy response from /healthz" not in probe.stderr:
            raise RuntimeError("CLI healthcheck did not reject the outage")
        public = service("public", 8711)
        docker("exec", mock, *HELPER, "receipt", str(cutoff))
        recovered = time.monotonic() - start
        for cid in (private, public):
            docker("exec", cid, "ge-advisor", "healthcheck")
        code, output = _result(service("run", 19999), 25)
        if not code or "already has an ingester" not in output:
            raise RuntimeError(f"Second writer was not rejected by the lock: {output[-500:]}")
        for cid in (public, private):
            docker("stop", "-t", "15", cid)
            if docker("inspect", "-f", "{{.State.ExitCode}}", cid) != "0":
                raise RuntimeError(f"Unexpected service shutdown: {_logs(cid)[-500:]}")
        traffic = _traffic(_logs(mock))
        end = clock + int(time.monotonic() - start) + 1
        audit = _start(
            stack,
            "none",
            *helper,
            "-v",
            f"{volume}:/data:ro",
            previous,
            *HELPER[1:],
            "compare",
            str(clock),
            str(end),
        )
        code, output = _result(audit, 90)
        if code:
            raise RuntimeError(f"Replay comparison failed: {output[-1000:]}")
        return {
            "image": image,
            "previous": previous,
            "snapshot_sha256": digest,
            "clock": clock,
            "recovered_s": round(recovered, 3),
            "writer_lock_verified": True,
            "receipt_verified": True,
            "matched_rows": json.loads(output),
            **traffic,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--image", required=True)
    parser.add_argument("--previous", required=True)
    parser.add_argument("--clock-library", required=True, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(rehearse(args.snapshot, args.image, args.previous, args.clock_library), indent=2)
    )


if __name__ == "__main__":
    main()
