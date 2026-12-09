"""Publish an atomic public market checkpoint for the registered November native paper trial."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack, closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

STORE = Path.home() / ".local/share/ge-advisor/ml"
CHECKPOINTS = STORE / "market-checkpoints"
STATE = STORE / "native-picks/prospective-20261120/state.json"
DAY_LOW_STATE = STORE / "day-low-calendar-20261120/state.json"
TIMER = "ge-advisor-ml-market-checkpoint.timer"
LAST_ISSUE = 1795734000
GRADING_DEADLINE = 1795843800
PUBLIC_ID = 0x47454D31
MARKET_TABLES = {"items", "latest", "bucket_5m", "bucket_1h", "fetch_log", "poll_state"}
NAME = re.compile(r"market-\d{8}T\d{6}Z")
IMAGE = re.compile(r"sha256:[0-9a-f]{64}")
VOLUME = "osrs-flipper_ge-data"
PRIVATE = "osrs-flipper-ge-advisor-1"


# The installed oneshot has 300 seconds. All three cutoffs use the host process's
# entry clock, including the receipt wait, image lookup and read-only mount probe.
WORKER_SECONDS = 255
HOST_SECONDS = 270
CLEANUP_SECONDS = 295
STAGE = re.compile(r"\.capture-worker-([0-9a-f]{32})")
LABEL = "ge-advisor.ml.market-checkpoint"


def phase(start, name):
    print(f"market-checkpoint +{time.monotonic() - start:.3f}s {name}", file=sys.stderr, flush=True)


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("Market checkpoint exhausted its service budget")
    return seconds


@contextmanager
def stop_at(deadline):
    def stop(signum, frame):
        if signum == signal.SIGTERM:
            raise InterruptedError("Market checkpoint received SIGTERM")
        raise TimeoutError("Market checkpoint reached its deadline")

    old_term = signal.signal(signal.SIGTERM, stop)
    old_alarm = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining(deadline))
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_alarm)
        signal.signal(signal.SIGTERM, old_term)


def worker(uid, gid, start):
    # A single supervisor stays interruptible even inside a long SQLite C call or fsync.
    # Docker's --init reaps the copy child when a pending SIGKILL can take effect.
    with stop_at(start + WORKER_SECONDS):
        process = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-B",
                __file__,
                "copy",
                str(uid),
                str(gid),
                str(start),
            ]
        )
        try:
            return process.wait()
        finally:
            if process.poll() is None:
                phase(start, "worker stopping copy child")
                process.kill()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    phase(start, "copy child still in kernel I/O, leaving SIGKILL pending")


def copy_market(staging, uid, gid, start, dbfile=Path("/data/ge-advisor.db")):
    if not dbfile.is_file():
        raise FileNotFoundError(dbfile)
    wal = dbfile.with_name(dbfile.name + "-wal")
    dest = staging / "market.part"

    def wal_bytes():
        try:
            return wal.stat().st_size
        except FileNotFoundError:
            return 0

    phase(start, "opening public source")
    wal_before = wal_bytes()
    with closing(sqlite3.connect(dest)) as target:
        with ExitStack() as sources:
            try:
                src = sources.enter_context(
                    closing(sqlite3.connect(f"{dbfile.as_uri()}?mode=ro", uri=True))
                )
                src.execute("PRAGMA query_only=ON")
                if src.execute("PRAGMA application_id").fetchone()[0] != PUBLIC_ID:
                    raise ValueError("Expected the split shared-market database")
                tables = {
                    row[0]
                    for row in src.execute("SELECT name FROM sqlite_schema WHERE type='table'")
                }
            except sqlite3.OperationalError as exc:
                if wal.is_file() and getattr(exc, "sqlite_errorcode", -1) & 255 in (
                    sqlite3.SQLITE_READONLY,
                    sqlite3.SQLITE_CANTOPEN,
                ):
                    phase(start, "source WAL reader could not open")
                    return 74
                raise
            if tables != MARKET_TABLES:
                raise ValueError("Source schema differs from the six shared market tables")
            phase(start, "SQLite backup starting")
            src.backup(target, pages=-1)
        phase(start, "backup complete, checking copy")
        copied_tables = {
            row[0] for row in target.execute("SELECT name FROM sqlite_schema WHERE type='table'")
        }
        if (
            copied_tables != MARKET_TABLES
            or target.execute("PRAGMA application_id").fetchone()[0] != PUBLIC_ID
        ):
            raise ValueError("Copied database does not contain exactly the public market schema")
        if target.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("Market snapshot failed SQLite quick_check")
        phase(start, "quick_check complete, reading receipt fields")
        # Publish a standalone file. Subsequent readers open it with mode=ro and immutable=1.
        target.execute("PRAGMA journal_mode=DELETE")
        fields = target.execute(
            "SELECT (SELECT max(ts) FROM bucket_5m), (SELECT max(fetched_at) FROM latest),"
            " (SELECT max(ts) FROM fetch_log WHERE endpoint='5m' AND http_status=200"
            " AND n_items>0 AND fetched_at>=ts+300)"
        ).fetchone()
    os.chown(dest, uid, gid)
    dest.chmod(0o600)
    phase(start, "copy fsync starting")
    with dest.open("rb") as fp:
        os.fsync(fp.fileno())
    phase(start, "copy fsync complete")
    print(
        json.dumps(
            {
                "newest_bucket_5m_ts": fields[0],
                "latest_fetched_at": fields[1],
                "newest_closed_nonempty_5m": fields[2],
                "wal_bytes_before": wal_before,
                "wal_bytes_after": wal_bytes(),
            }
        )
    )
    return 0


def command(image, stage, access, start):
    token = STAGE.fullmatch(stage.name)[1]
    # Docker starts the transfer in a new cgroup. Set I/O class and niceness inside it too.
    return [
        "docker",
        "run",
        "--rm",
        "--init",
        "--name",
        f"ge-ml-checkpoint-{token}",
        "--label",
        f"{LABEL}={stage}",
        "--network=none",
        "--cpuset-cpus=11",
        "--user=0",
        "-v",
        f"{VOLUME}:/data:{access}",
        "--mount",
        f"type=bind,src={stage},dst=/checkpoint",
        "-v",
        f"{Path(__file__).resolve()}:/checkpoint-worker.py:ro",
        "--entrypoint",
        "/usr/bin/ionice",
        image,
        "-c3",
        "/usr/bin/nice",
        "-n",
        "10",
        "/app/.venv/bin/python",
        "-I",
        "-B",
        "/checkpoint-worker.py",
        "worker",
        str(os.getuid()),
        str(os.getgid()),
        str(start),
    ]


def prune(root):
    markers = sorted(
        p
        for p in root.glob("market-*.json")
        if NAME.fullmatch(p.stem) and p.with_suffix(".db").is_file()
    )
    for old in markers[:-3]:
        old.unlink()
        old.with_suffix(".db").unlink(missing_ok=True)
    for old in root.glob("market-*.db"):
        if NAME.fullmatch(old.stem) and not old.with_suffix(".json").exists():
            old.unlink()


def recover(stage, start, run):
    """Remove a failed worker by its verified container ID before unlinking its bind mount."""
    match = STAGE.fullmatch(stage.name)
    if not match or stage.is_symlink() or not stage.is_dir():
        raise ValueError(f"Unrecognized market staging directory: {stage}")
    token = match[1]
    name = f"ge-ml-checkpoint-{token}"
    deadline = start + CLEANUP_SECONDS

    def query(args):
        return run(
            args, capture_output=True, text=True, check=True, timeout=min(10, remaining(deadline))
        ).stdout.strip()

    lookup = [
        "docker",
        "container",
        "ls",
        "-a",
        "--no-trunc",
        "--filter",
        f"name=^/{name}$",
        "--format",
        '{{.ID}} {{.Label "' + LABEL + '"}}',
    ]
    # A second host stop must not interrupt the absence check or unlink an active mount.
    blocked = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGALRM})
    try:
        phase(start, f"reconciling {name}")
        found = query(lookup)
        if found:
            cid, _, label = found.partition(" ")
            if not re.fullmatch("[0-9a-f]{64}", cid) or label != str(stage):
                raise RuntimeError(f"Refusing to remove unverified worker {name}")
            try:
                query(["docker", "container", "rm", "-f", cid])
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                # --rm may finish concurrently, or the kernel may still hold a blocked worker.
                phase(start, "Docker removal unconfirmed, checking worker existence")
            if query(lookup):
                raise RuntimeError(f"Worker {name} still exists, preserving staging")
        shutil.rmtree(stage)
        phase(start, "failed worker and staging absent")
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, blocked)


def publish(root, image, *, start, run=subprocess.run, clock=time.time):
    if not IMAGE.fullmatch(image):
        raise ValueError("Expected an immutable Docker image ID")
    started = clock()
    stage = root / f".capture-worker-{uuid.uuid4().hex}"
    stage.mkdir(mode=0o700)
    attached = False
    try:
        for access in ("ro", "rw"):
            phase(start, f"starting {access} worker at {stage.name}")
            attached = True
            result = run(
                command(image, stage, access, start),
                stdout=subprocess.PIPE,
                text=True,
                timeout=remaining(start + HOST_SECONDS),
            )
            # docker run --rm waits for removal on a clean worker or the explicit WAL fallback.
            attached = result.returncode not in (0, 74)
            if result.returncode == 0:
                break
            if result.returncode != 74 or access == "rw":
                raise RuntimeError(
                    f"Market checkpoint failed with {result.returncode}; see worker journal"
                )
            (stage / "market.part").unlink(missing_ok=True)
        info = json.loads(result.stdout)
        part = stage / "market.part"
        phase(start, "hashing copy")
        with part.open("rb") as fp:
            digest = hashlib.file_digest(fp, "sha256").hexdigest()
        completion = int(clock())
        name = datetime.fromtimestamp(completion, UTC).strftime("market-%Y%m%dT%H%M%SZ")
        dbfile = root / (name + ".db")
        marker = root / (name + ".json")
        if marker.exists():
            raise FileExistsError(marker)
        info.update(
            source_kind="hourly_market_checkpoint",
            market_file=dbfile.name,
            started_at=int(started),
            archived_at=completion,
            source_market_sha256=digest,
            mount=access,
            duration_seconds=round(clock() - started, 3),
            image=image,
        )
        staged_marker = stage / "marker.part"
        with staged_marker.open("w") as fp:
            json.dump(info, fp, sort_keys=True, allow_nan=False)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        phase(start, "publishing verified copy")
        part.rename(dbfile)
        staged_marker.rename(marker)
        prune(root)
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        phase(start, "published and directory synced")
        return info
    finally:
        if attached:
            recover(stage, start, run)
        else:
            shutil.rmtree(stage)


def lifetime(now, state, day_low):
    if now > GRADING_DEADLINE or (
        state.get("phase") == "finished"
        and state.get("preissue") == "finished"
        and day_low.get("status") in {"graded", "terminal_archive_missing"}
    ):
        return "disable"
    return "collect" if now < LAST_ISSUE else "await_grade"


def receipt_delay(trigger, now):
    second = now % 3600
    if trigger == TIMER and 3000 <= second < 3020:
        return 3020 - second
    return 0


def recover_leftovers(root, start):
    for stage in sorted(root.glob(".capture-worker-*")):
        if STAGE.fullmatch(stage.name):
            recover(stage, start, subprocess.run)


def capture(root=CHECKPOINTS):
    start = time.monotonic()
    with stop_at(start + HOST_SECONDS):
        return capture_hour(root, start)


def capture_hour(root, start):
    now = int(time.time())
    state = json.loads(STATE.read_bytes()) if STATE.is_file() else {}
    day_low = json.loads(DAY_LOW_STATE.read_bytes()) if DAY_LOW_STATE.is_file() else {}
    action = lifetime(now, state, day_low)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / ".lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if action != "collect":
            recover_leftovers(root, start)
            if action == "disable":
                subprocess.run(["systemctl", "--user", "disable", "--now", TIMER], check=True)
            return
        hourly = root / ".last-attempt.json"
        if hourly.exists() and json.loads(hourly.read_bytes())["utc_hour"] == now // 3600:
            print("Already attempted the hourly checkpoint", flush=True)
            return
        for marker in root.glob("market-*.json"):
            if (
                NAME.fullmatch(marker.stem)
                and json.loads(marker.read_bytes())["started_at"] // 3600 == now // 3600
            ):
                print("Already completed the hourly checkpoint", flush=True)
                return
        # Reserve before invoking Docker so a failed call or restart cannot retry in this UTC hour.
        part = root / ".last-attempt.part"
        with part.open("w") as fp:
            json.dump({"utc_hour": now // 3600, "started_at": now}, fp)
            fp.flush()
            os.fsync(fp.fileno())
        part.replace(hourly)
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        recover_leftovers(root, start)
        # The last 24 :45 buckets in the checked market arrived at :50:15. Give the source
        # time to receive that bucket while preserving the exact timer and a single backup.
        wait = receipt_delay(os.getenv("TRIGGER_UNIT"), time.time())
        if wait:
            phase(start, "waiting for the minute-50 receipt")
            time.sleep(wait)
        phase(start, "inspecting pinned image")
        image = subprocess.check_output(
            ["docker", "inspect", "-f", "{{.Image}}", PRIVATE],
            text=True,
            timeout=remaining(start + HOST_SECONDS),
        ).strip()
        print(json.dumps(publish(root, image, start=start), allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="operation", required=True)
    cmds.add_parser("capture")
    for operation in ("worker", "copy"):
        container = cmds.add_parser(operation)
        container.add_argument("uid", type=int)
        container.add_argument("gid", type=int)
        container.add_argument("start", type=float)
    args = parser.parse_args()
    if args.operation == "worker":
        sys.exit(worker(args.uid, args.gid, args.start))
    if args.operation == "copy":
        sys.exit(copy_market(Path("/checkpoint"), args.uid, args.gid, args.start))
    capture()
