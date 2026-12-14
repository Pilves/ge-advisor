#!/usr/bin/env python3
"""A host-owned main-only updater for the two ge-advisor Compose services."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

STATE = Path(os.getenv("GE_RELEASE_STATE", "~/.local/share/ge-advisor/releases")).expanduser()
REMOTE = os.getenv("GE_RELEASE_REMOTE", "ssh://git@git.example/you/ge-advisor.git")
PROJECT = os.getenv("GE_RELEASE_PROJECT", "osrs-flipper")
IMAGE = f"{PROJECT}-ge-advisor"
GIT = ["git", "--git-dir", str(STATE / "source.git")]
SERVICES = ("ge-advisor", "ge-public")
HEALTH = os.getenv("GE_RELEASE_PORTS", "8710,8711").split(",")
PYTHON = "/app/.venv/bin/python"
HOLD = STATE / "paused"
PREVIOUS = STATE / "previous.json"
# Paths that reach neither the binary (built from Cargo files, crates/ and src/), the
# Compose definitions nor the host file this updater installs (scripts/fu_bridge.py). The systemd
# units under deploy/ are installed by hand (UPDATES.md), and public/ only builds the public
# repository. A revision changing only these keeps the running services.
INERT_DIRS = ("research/", "ml/", "tests/", "recon/", "public/")


def inert(path):
    return (
        path.startswith(INERT_DIRS)
        or (path.endswith(".md") and not path.startswith(("src/", "crates/")))
        or (path.startswith("deploy/") and path.endswith((".service", ".timer")))
    )


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def atomic_write(path, value, *, mode=None):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            if mode is not None:
                os.fchmod(f.fileno(), mode)
            f.write(value.encode() if isinstance(value, str) else value)
            f.flush()
            os.fsync(f.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def commit(value):
    if not re.fullmatch("[0-9a-f]{40}", value):
        raise ValueError("Expected the live image's full Git revision label")
    return value


def fetch_main():
    if not (STATE / "source.git").exists():
        run("git", "init", "--bare", "-q", str(STATE / "source.git"))
    run(*GIT, "fetch", "--quiet", "--no-tags", REMOTE, "+refs/heads/main:refs/heads/main")
    return commit(output(*GIT, "rev-parse", "refs/heads/main^{commit}"))


def storage_settings(entries):
    """Validate live or previously recorded paths before passing them to a container."""
    settings = {}
    for entry in entries:
        name, sep, value = entry.partition("=")
        if not sep or name not in ("GE_DB_PATH", "GE_ACCOUNTS_DIR") or name in settings:
            raise ValueError("Unexpected storage environment")
        path = PurePosixPath(value)
        if not path.is_relative_to("/data") or ".." in path.parts:
            raise ValueError("Configured database storage must be inside the named /data volume")
        settings[name] = value
    return settings


def data_volume(item, name):
    """The snapshot container must see exactly the same tree mounted at /data."""
    root = PurePosixPath("/data")
    host = item["HostConfig"]
    mounts = item["Mounts"]
    paths = [m["Destination"] for m in mounts] + list(host.get("Tmpfs") or {})
    if any(root in PurePosixPath(path).parents for path in paths):
        raise ValueError(f"Unexpected nested mount beneath /data on {name}")
    # Docker reports the root as Source in Mounts even when only a subdirectory
    # is visible in the container. The requested subpath lives in HostConfig.
    for spec in host.get("Mounts") or ():
        if PurePosixPath(spec["Target"]) == root and (spec.get("VolumeOptions") or {}).get(
            "Subpath"
        ):
            raise ValueError(f"Unexpected /data volume subpath on {name}")
    data = [m for m in mounts if PurePosixPath(m["Destination"]) == root]
    if len(data) != 1 or data[0]["Type"] != "volume" or not data[0].get("Name"):
        raise ValueError(f"Expected one named /data volume on {name}")
    return data[0]["Name"]


def live():
    """Both services must agree on the exact image and named data volume before an update."""
    result = []
    for name in SERVICES:
        ids = output(
            "docker",
            "ps",
            "-aq",
            "--filter",
            f"label=com.docker.compose.project={PROJECT}",
            "--filter",
            f"label=com.docker.compose.service={name}",
            "--filter",
            "label=com.docker.compose.oneoff=False",
        ).split()
        if len(ids) != 1:
            raise ValueError(f"Expected exactly one {PROJECT}/{name} container")
        item = json.loads(output("docker", "inspect", ids[0]))[0]
        volume = data_volume(item, name)
        rev = commit(item["Config"]["Labels"].get("org.opencontainers.image.revision", ""))
        storage = [
            entry
            for entry in item["Config"]["Env"]
            if entry.split("=", 1)[0] in ("GE_DB_PATH", "GE_ACCOUNTS_DIR")
        ]
        storage_settings(storage)
        result.append((rev, item["Image"], volume, sorted(storage)))
    if result[0] != result[1]:
        raise ValueError("Live services disagree on revision, image ID or data volume")
    return result[0]


def compose(rev, volume, storage, *args):
    # Use that release's service definitions; require the observed data volume to exist.
    with tempfile.TemporaryDirectory(dir=STATE) as tmp:
        base, override = Path(tmp) / "compose.yaml", Path(tmp) / "volume.json"
        base.write_text(output(*GIT, "show", rev + ":compose.yaml"))
        # Pin the observed paths as well as the volume. Compose interpolates
        # dollar signs even in JSON values, so preserve a literal path.
        settings = {k: v.replace("$", "$$") for k, v in storage_settings(storage).items()}
        override.write_text(
            json.dumps(
                {
                    "volumes": {"ge-data": {"external": True, "name": volume}},
                    "services": {name: {"environment": settings} for name in SERVICES},
                }
            )
        )
        run(
            "docker",
            "compose",
            "-p",
            PROJECT,
            "-f",
            str(base),
            "-f",
            str(override),
            *args,
            env=os.environ | {"GE_ADVISOR_IMAGE": f"{IMAGE}:{rev}", "GE_DATA_VOLUME": volume},
        )


def health_report(opener, port):
    try:
        response = opener.open(f"http://127.0.0.1:{int(port)}/healthz", timeout=5)
    except urllib.error.HTTPError as error:
        # A stale feed has a structured report. Reject gateway errors and
        # malformed responses even during an attempted repair.
        response = error
    with response:
        if response.status not in (200, 503):
            raise ValueError(f"HTTP {response.status}")
        report = json.loads(response.read(65536))
        checks = report.get("checks") if isinstance(report, dict) else None
        if (
            not isinstance(checks, dict)
            or not {"latest", "1h", "5m"} <= checks.keys()
            or any(type(v) is not bool for v in checks.values())
            or report.get("ok") is not all(checks.values())
            or report["ok"] != (response.status == 200)
        ):
            raise ValueError("Unexpected feed health report")
        return report


def check_health_ports():
    if (
        len(HEALTH) != 2
        or not all(re.fullmatch(r"[0-9]{1,5}", p) and 1 <= int(p) <= 65535 for p in HEALTH)
        or int(HEALTH[0]) == int(HEALTH[1])
    ):
        raise ValueError("Two distinct loopback health ports required")


def healthy(ports=None, *, public_startup=False, minimum_latest=None):
    check_health_ports()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + int(os.getenv("GE_RELEASE_HEALTH_SECONDS", "300"))
    while True:
        try:
            for port in HEALTH if ports is None else ports:
                before = time.time()
                report = health_report(opener, port)
                if not report["ok"]:
                    # A broken old ingester cannot make the new public reader
                    # fresh. Only accept this as readiness when the same feed
                    # is also stale on the old service, or it is unreachable.
                    if not public_startup:
                        raise ValueError("Market feeds are stale")
                    try:
                        writer = health_report(opener, HEALTH[0])
                    except OSError:
                        continue
                    if any(
                        not ok and writer["checks"].get(feed) is not False
                        for feed, ok in report["checks"].items()
                    ):
                        raise ValueError("New public service disagrees with the old writer")
                if minimum_latest is not None and port == HEALTH[0]:
                    endpoints = report.get("endpoints")
                    latest = endpoints.get("latest") if isinstance(endpoints, dict) else None
                    age = latest.get("data_age_s") if isinstance(latest, dict) else None
                    # Use request start as a lower bound. Rows inherited from
                    # the previous process cannot prove this writer works.
                    if (
                        type(age) not in (float, int)
                        or not 0 <= age <= before - minimum_latest
                        or latest.get("last_error") is not None
                    ):
                        raise ValueError(
                            "Waiting for the new writer's first successful latest poll"
                        )
            return
        except (OSError, ValueError, urllib.error.URLError) as e:
            if time.monotonic() >= deadline:
                raise RuntimeError("The two loopback health checks failed") from e
            time.sleep(2)


def checked_image(rev):
    with tempfile.TemporaryDirectory(dir=STATE) as tmp:
        archive = Path(tmp) / "source.tar"
        run(*GIT, "archive", "--format=tar", f"--output={archive}", rev)
        src = Path(tmp) / "source"
        src.mkdir()
        run("tar", "--same-permissions", "-xf", str(archive), "-C", str(src))
        run(
            "docker", "build", "--output=type=cacheonly", "-f", "deploy/ci.Dockerfile", ".", cwd=src
        )
        tag = f"{IMAGE}:{rev}"
        run(
            "docker",
            "build",
            "--label",
            f"org.opencontainers.image.revision={rev}",
            "-t",
            tag,
            ".",
            cwd=src,
        )
        return output("docker", "image", "inspect", "-f", "{{.Id}}", tag)


def rust_runtime(image):
    """Select the backup tool shipped in the exact running or rollback image."""
    return (
        output(
            "docker",
            "image",
            "inspect",
            "-f",
            '{{index .Config.Labels "io.ge-advisor.runtime"}}',
            image,
        )
        == "rust"
    )


def snapshot(volume, image, storage):
    root = STATE / "backups"
    root.mkdir(exist_ok=True)
    folder = Path(
        tempfile.mkdtemp(prefix=time.strftime("%Y%m%dT%H%M%SZ-", time.gmtime()), dir=root)
    )
    try:
        container = (
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--user=0",
            *(arg for entry in storage for arg in ("--env", entry)),
            "-v",
            f"{volume}:/data",
            "-v",
            f"{folder}:/backup",
        )
        if rust_runtime(image):
            # Creation also verifies the complete set. Hand ownership back
            # to this host user without a shell or su in the serving image.
            run(
                *container,
                image,
                "backup",
                "create",
                "/backup/set",
                "--owner",
                f"{os.getuid()}:{os.getgid()}",
            )
        else:
            run(
                *container,
                "--entrypoint",
                "sh",
                image,
                "-ec",
                # Hand the copy back even when a step fails, so a partial one can be removed below.
                "trap 'chown -R \"$1:$2\" /backup' EXIT; "
                f"{PYTHON} -m ge_advisor.storage_backup create /backup/set && "
                f"{PYTHON} -m ge_advisor.storage_backup verify /backup/set",
                "backup",
                str(os.getuid()),
                str(os.getgid()),
            )
    except BaseException:
        # Retention only prunes verified sets; an unverified copy would stay on the disk.
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return folder


# Earlier Python images create the market parent before checking that the
# account directory is empty. If one contains the other, let that same
# image verify and restore into a temporary account folder on the fresh
# volume. Keep the historical market and registry at their configured paths.
NESTED_PYTHON_RESTORE = """
import os
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from ge_advisor import storage_backup, storage_split
from ge_advisor.config import load_config

volume, source = map(Path, sys.argv[1:])
cfg = load_config()
accounts = cfg.accounts_dir
if any(volume.iterdir()):
    raise FileExistsError("Restore requires a new empty volume")
accounts.mkdir(mode=0o700, parents=True, exist_ok=True)
with TemporaryDirectory(dir=accounts, prefix=".restore-accounts-") as name:
    stage = Path(name)
    storage_backup.restore(replace(cfg, accounts_dir=stage), source)
    for entry in list(stage.iterdir()):
        target = accounts / entry.name
        if os.path.lexists(target):
            raise FileExistsError("Market and account restore paths conflict")
        entry.rename(target)
storage_split._directory_sync(accounts)
"""


def restore(previous):
    settings = storage_settings(previous["storage"])
    market = PurePosixPath(settings.get("GE_DB_PATH", "/data/ge-advisor.db"))
    accounts = settings.get("GE_ACCOUNTS_DIR")
    volume = output("docker", "volume", "create")
    # Restore into a new volume. Keep the post-release volume untouched even if validation fails.
    print(f"Restoring verified backup into new volume {volume}", flush=True)
    container = (
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--user=0",
        *(arg for entry in previous["storage"] for arg in ("--env", entry)),
        "-v",
        f"{volume}:/data",
        "-v",
        f"{previous['backup']}:/backup:ro",
    )
    if rust_runtime(previous["image"]):
        run(
            *container,
            previous["image"],
            "backup",
            "restore",
            "/backup/set",
            "--owner",
            "10001:10001",
        )
    elif accounts and PurePosixPath(accounts) in market.parent.parents:
        run(
            *container,
            "--entrypoint",
            "sh",
            previous["image"],
            "-ec",
            f'{PYTHON} -c "$1" /data /backup/set && chown -R advisor:advisor /data',
            "restore",
            NESTED_PYTHON_RESTORE,
        )
    else:
        run(
            *container,
            "--entrypoint",
            "sh",
            previous["image"],
            "-ec",
            f"{PYTHON} -m ge_advisor.storage_backup restore /backup/set && "
            "chown -R advisor:advisor /data",
        )
    return volume


def refresh_private_collector(rev):
    if not (STATE / "manage-private-collector").is_file():
        return
    target = Path.home() / ".local/share/ge-advisor/fu_bridge.py"
    source = subprocess.check_output([*GIT, "show", commit(rev) + ":scripts/fu_bridge.py"])
    pending = STATE / "collector-restart-pending"
    digest = hashlib.sha256(source).hexdigest()
    if not target.is_file() or target.read_bytes() != source:
        # A process interruption after publication must not leave a still-running old follower.
        atomic_write(pending, digest)
        mode = target.stat().st_mode & 0o777 if target.is_file() else 0o700
        atomic_write(target, source, mode=mode)
    elif not pending.is_file() or pending.read_text() != digest:
        pending.unlink(missing_ok=True)
        return
    unit = "ge-advisor-follow.service"
    enabled = subprocess.run(
        ["systemctl", "--user", "is-enabled", unit], capture_output=True, text=True
    )
    if enabled.stdout.strip() in {"enabled", "enabled-runtime"}:
        run("systemctl", "--user", "try-restart", unit)
    elif not enabled.stdout.strip() and enabled.returncode != 4:
        enabled.check_returncode()
    pending.unlink()


def unchanged_release(old, rev):
    """Whether `rev` changes only inert paths since the live `old`. Such a revision is recorded in
    checked.json, and logged once, instead of restarting the services for an identical image."""
    paths = output(*GIT, "diff", "--name-only", "--no-renames", "-z", old, rev).split("\0")
    paths = [p for p in paths if p]
    if not all(inert(p) for p in paths):
        return False
    checked = STATE / "checked.json"
    record = json.dumps({"rev": rev, "live": old, "files": len(paths)})
    if not checked.is_file() or checked.read_text() != record:
        atomic_write(checked, record)
        print(
            f"Main {rev} changes {len(paths)} files outside the image and host files. "
            f"Services stay on {old}.",
            flush=True,
        )
    return True


def switch(rev, image, volume, stop_rev, storage, *, rollback=False):
    check_health_ports()
    run("docker", "tag", image, f"{IMAGE}:{rev}")
    up = ("up", "-d", "--no-build", "--pull", "never")
    atomic_write(STATE / "volume", volume)
    native = rust_runtime(image)
    if native and not rollback:
        # The schema is shared across this cutover. Check the read-only
        # frontend against the existing writer before handing over ingest.
        compose(rev, volume, storage, *up, "--no-deps", "ge-public")
        healthy(HEALTH[1:], public_startup=True)
        compose(stop_rev, volume, storage, "stop", "ge-advisor")
        start = ("--no-deps", "ge-advisor")
    else:
        # An offline restore has no writer until private startup. Its feed
        # and deletion lock cannot become ready by waiting on public alone.
        compose(stop_rev, volume, storage, "stop", *SERVICES)
        start = SERVICES
    # SQLite stores whole seconds. A receipt in a later second cannot
    # belong to the previous ingester, even at a very fast handoff.
    cutoff = int(time.time()) + 1
    compose(rev, volume, storage, *up, *start)
    if native:
        healthy(minimum_latest=cutoff)
    else:
        healthy()
    if live() != (rev, image, volume, sorted(storage)):
        raise RuntimeError("Healthy services do not match the intended image, volume and paths")
    refresh_private_collector(rev)


def update():
    if HOLD.exists():
        print("Promotions paused.", HOLD.read_text().strip())
        return
    rev = fetch_main()
    old, image, volume, storage = live()
    if rev == old:
        refresh_private_collector(rev)
        return
    # Check both releases before changing a service. A superseding push gets the next poll.
    output(*GIT, "cat-file", "-e", old + ":compose.yaml")
    if unchanged_release(old, rev):
        refresh_private_collector(old)
        return
    try:
        new_image = checked_image(rev)
    except subprocess.CalledProcessError as e:
        # The services keep running; the next poll retries. Leave a record a person can find.
        step = "source checks" if "deploy/ci.Dockerfile" in e.cmd else "image build"
        at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        record = {"rev": rev, "live": old, "step": step, "exit": e.returncode, "at": at}
        atomic_write(STATE / "failed.json", json.dumps(record))
        print(f"The {step} failed for {rev}. Services stay on {old}.", flush=True)
        raise
    if fetch_main() != rev:
        print("Main advanced during checks. Keeping the active release.")
        return
    compose(rev, volume, storage, "config", "--quiet", *SERVICES)
    run("docker", "tag", image, f"{IMAGE}:{old}")
    folder = snapshot(volume, image, storage)
    record = dict(
        rev=old, image=image, volume=volume, storage=storage, backup=str(folder), target=rev
    )
    atomic_write(PREVIOUS, json.dumps(record))
    atomic_write(HOLD, f"Interrupted or unhealthy upgrade to {rev}. Inspect logs or run rollback.")
    switch(rev, new_image, volume, old, storage)
    HOLD.unlink()
    (STATE / "failed.json").unlink(missing_ok=True)
    print(f"Healthy release {rev}. Previous {old}. Backup {folder}", flush=True)
    verified = sorted((STATE / "backups").glob("*/set/backup.json"))
    for manifest in verified[:-3]:
        if manifest.parent.parent != folder:
            shutil.rmtree(manifest.parent.parent)


def rollback(restore_data):
    previous = json.loads(PREVIOUS.read_text())
    rev = commit(previous["rev"])
    atomic_write(HOLD, f"Rollback to {rev}. Run resume when the next deployment is desired.")
    active = STATE / "volume"
    volume = active.read_text() if active.exists() else previous["volume"]
    if restore_data:
        print(f"Retaining all post-release writes in original volume {volume}", flush=True)
        volume = restore(previous)
    switch(
        rev,
        previous["image"],
        volume,
        commit(previous["target"]),
        previous["storage"],
        rollback=True,
    )
    print(f"Rolled back to {rev}. Promotions paused.", flush=True)


def resume():
    # A pause can survive a crash between private startup and the receipt
    # check. Inherited prices can still produce a 200 during this interval.
    active = live()
    if rust_runtime(active[1]):
        healthy(minimum_latest=int(time.time()) + 1)
    else:
        healthy()
    if active != live():
        raise RuntimeError("Services changed during the resume health check")
    HOLD.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("update", "rollback", "resume"), nargs="?", default="update"
    )
    parser.add_argument(
        "--restore-data",
        action="store_true",
        help="Use the verified pre-release backup in a new volume",
    )
    args = parser.parse_args()
    if args.restore_data and args.action != "rollback":
        parser.error("--restore-data applies to rollback only")
    check_health_ports()
    os.umask(0o077)
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another release operation holds the lock.", file=sys.stderr)
            return 1
        if args.action == "rollback":
            rollback(args.restore_data)
        else:
            if args.action == "resume":
                resume()
            update()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
