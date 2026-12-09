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
# Paths that reach neither the image (the Dockerfile copies pyproject.toml, uv.lock and src/), the
# Compose definitions nor the host file this updater installs (scripts/fu_bridge.py). The systemd
# units under deploy/ are installed by hand (UPDATES.md), and public/ only builds the public
# repository. A revision changing only these keeps the running services.
INERT_DIRS = ("research/", "ml/", "tests/", "recon/", "public/")


def inert(path):
    return (
        path.startswith(INERT_DIRS)
        or (path.endswith(".md") and not path.startswith("src/"))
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
        mounts = [
            m["Name"]
            for m in item["Mounts"]
            if m["Destination"] == "/data" and m["Type"] == "volume"
        ]
        if len(mounts) != 1:
            raise ValueError(f"Expected one named /data volume on {name}")
        rev = commit(item["Config"]["Labels"].get("org.opencontainers.image.revision", ""))
        storage = [
            entry
            for entry in item["Config"]["Env"]
            if entry.split("=", 1)[0] in ("GE_DB_PATH", "GE_ACCOUNTS_DIR")
        ]
        for entry in storage:
            path = PurePosixPath(entry.split("=", 1)[1])
            if not path.is_relative_to("/data") or ".." in path.parts:
                raise ValueError(
                    "Configured database storage must be inside the named /data volume"
                )
        result.append((rev, item["Image"], mounts[0], sorted(storage)))
    if result[0] != result[1]:
        raise ValueError("Live services disagree on revision, image ID or data volume")
    return result[0]


def compose(rev, volume, *args):
    # Use that release's service definitions; require the observed data volume to exist.
    with tempfile.TemporaryDirectory(dir=STATE) as tmp:
        base, override = Path(tmp) / "compose.yaml", Path(tmp) / "volume.json"
        base.write_text(output(*GIT, "show", rev + ":compose.yaml"))
        override.write_text(
            json.dumps({"volumes": {"ge-data": {"external": True, "name": volume}}})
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


def healthy():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + int(os.getenv("GE_RELEASE_HEALTH_SECONDS", "300"))
    if len(HEALTH) != 2:
        raise ValueError("Two loopback health ports required")
    while True:
        try:
            for port in HEALTH:
                with opener.open(f"http://127.0.0.1:{int(port)}/healthz", timeout=5) as res:
                    if res.status != 200:
                        raise ValueError(f"HTTP {res.status}")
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


def snapshot(volume, image, storage):
    root = STATE / "backups"
    root.mkdir(exist_ok=True)
    folder = Path(
        tempfile.mkdtemp(prefix=time.strftime("%Y%m%dT%H%M%SZ-", time.gmtime()), dir=root)
    )
    try:
        run(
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


def restore(previous):
    volume = output("docker", "volume", "create")
    # Restore into a new volume. Keep the post-release volume untouched even if validation fails.
    print(f"Restoring verified backup into new volume {volume}", flush=True)
    run(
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


def switch(rev, image, volume, stop_rev):
    run("docker", "tag", image, f"{IMAGE}:{rev}")
    compose(stop_rev, volume, "stop", *SERVICES)
    atomic_write(STATE / "volume", volume)
    compose(rev, volume, "up", "-d", "--no-build", "--pull", "never", *SERVICES)
    healthy()
    if live()[:3] != (rev, image, volume):
        raise RuntimeError("Healthy services do not match the intended image and data volume")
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
    compose(rev, volume, "config", "--quiet", *SERVICES)
    run("docker", "tag", image, f"{IMAGE}:{old}")
    folder = snapshot(volume, image, storage)
    record = dict(
        rev=old, image=image, volume=volume, storage=storage, backup=str(folder), target=rev
    )
    atomic_write(PREVIOUS, json.dumps(record))
    atomic_write(HOLD, f"Interrupted or unhealthy upgrade to {rev}. Inspect logs or run rollback.")
    switch(rev, new_image, volume, old)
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
    switch(rev, previous["image"], volume, commit(previous["target"]))
    print(f"Rolled back to {rev}. Promotions paused.", flush=True)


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
                healthy()
                live()
                HOLD.unlink(missing_ok=True)
            update()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
