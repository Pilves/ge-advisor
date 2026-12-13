"""Rehearse release backups, health checks and rollback with no live volumes or network.

    uv run python -m scripts.rust_release_smoke market.db --image rust-tag [--previous python-tag]

Only local images are accepted. The only possible source is a checkpointed market
snapshot. Create a synthetic account registry, archive it with Python and restore
it with the release image. Start both services in disconnected containers. Check
the actual updater's backup and restore, and test the previous Python image if
requested. All volumes, state and backups are disposable.
"""

import argparse
import hashlib
import json
import sqlite3
import subprocess
import time
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from deploy import update
from ge_advisor import accounts, db, quality, settings, storage_backup
from ge_advisor.web.public import account_config, provision
from scripts.rust_baseline import _prepare


def docker(*args: str) -> str:
    return subprocess.check_output(["docker", *args], text=True).strip()


def local(name: str) -> str:
    return docker("image", "inspect", "-f", "{{.Id}}", name)


def seed(snapshot: Path, folder: Path) -> tuple[str, int, str]:
    cfg, digest, now = _prepare(snapshot, folder)
    db.initialize_storage(cfg)
    registry = accounts.Registry(
        accounts.registry_path(cfg), provision=lambda key: provision(cfg, key), clock=lambda: now
    )
    registry.initialize()
    token, _ = registry.connect(hashlib.sha256(b"synthetic release rehearsal").hexdigest())
    visitor = account_config(cfg, registry.device(token))
    with closing(db.account_connection(visitor)) as conn:
        settings.set_slot_alerts(conn, True)
    with closing(db.market_connection(cfg, readonly=True)) as conn:
        expected = quality.render_text(quality.quality_report(conn, now, cfg), cfg.display_tz)
    storage_backup.backup(cfg, folder / "set")
    return digest, now, expected.strip()


def verify(folder: Path) -> None:
    bundle = folder / "set"
    storage_backup.verify(bundle)
    (visitor,) = (bundle / "accounts/visitors").glob("*/default.db")
    for path, enabled in ((visitor, True), (bundle / "accounts/default.db", False)):
        with closing(sqlite3.connect(path.as_uri() + "?immutable=1", uri=True)) as conn:
            if settings.slot_alerts(conn) != enabled:
                raise RuntimeError("Account preferences changed during backup")


def healthy(container: str) -> None:
    end = time.monotonic() + 120
    while True:
        check = subprocess.run(
            ["docker", "exec", container, "ge-advisor", "healthcheck"], capture_output=True
        )
        if check.returncode == 0:
            return
        if (
            time.monotonic() > end
            or docker("inspect", "-f", "{{.State.Running}}", container) != "true"
        ):
            raise RuntimeError(f"Container check failed: {check.stderr.decode()[:250]}")
        time.sleep(0.5)


@contextmanager
def serve(image: str, volume: str, now: int, role: str):
    port = "8711" if role == "public" else "8710"
    container = docker(
        "run",
        "--pull=never",
        "--network=none",
        "-d",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "-v",
        f"{volume}:/data",
        "-e",
        f"GE_PORT={port}",
        "-e",
        "GE_API_BASE=http://127.0.0.1:1",
        "-e",
        "GE_PUBLIC_ORIGIN=https://game.example",
        image,
        role,
        "--now",
        str(now),
    )
    try:
        healthy(container)
        yield container
    finally:
        docker("stop", "-t", "15", container)
        code = docker("inspect", "-f", "{{.State.ExitCode}}", container)
        docker("rm", container)
        if code != "0":
            raise RuntimeError(f"Unexpected {role} shutdown status {code}")


def rehearse(snapshot: Path, image: str, previous: str | None) -> dict:
    image = local(image)
    if not update.rust_runtime(image):
        raise ValueError("Expected a ge-advisor Rust image")
    old = local(previous) if previous else None
    if old and update.rust_runtime(old):
        raise ValueError("--previous is for the prior Python image")
    with TemporaryDirectory(prefix="ge-release-") as root, ExitStack() as stack:
        folder = Path(root)
        digest, now, expected = seed(snapshot, folder)
        original = update.output

        def track(*args):
            result = original(*args)
            if args == ("docker", "volume", "create"):
                stack.callback(docker, "volume", "rm", result)
            return result

        stack.enter_context(patch.object(update, "output", track))
        stack.enter_context(patch.object(update, "STATE", folder))

        def restore(tag: str, backup: Path) -> str:
            return update.restore({"image": tag, "storage": [], "backup": str(backup)})

        # Python -> Rust restore. No Compose project, named volume, service
        # environment or published host port can be passed by the caller.
        volume = restore(image, folder)
        with (
            serve(image, volume, now, "public") as public,
            serve(image, volume, now, "run") as private,
        ):
            actual = docker("exec", private, "ge-advisor", "quality", "--now", str(now))
            if actual != expected:
                raise RuntimeError("Different quality report inside release image")
            backup = update.snapshot(volume, image, [])
            verify(backup)
            healthy(public)
            healthy(private)
            memory = docker(
                "stats", "--no-stream", "--format", "{{.MemUsage}}", private, public
            ).splitlines()
        # Verify the restored copy boots independently. A real rollback keeps
        # the previous image and volume by default and can also use this set.
        rollback = restore(image, backup)
        with serve(image, rollback, now, "run") as restarted:
            healthy(restarted)
        if old:
            # Exercise the former image's actual restore and snapshot tools.
            legacy = restore(old, backup)
            docker(
                "run",
                "--rm",
                "--network=none",
                "--pull=never",
                "-v",
                f"{legacy}:/data",
                "--entrypoint",
                update.PYTHON,
                old,
                "-c",
                "from ge_advisor import db,config; db.initialize_storage(config.load_config())",
            )
            verify(update.snapshot(legacy, old, []))
        return {
            "image": image,
            "snapshot_sha256": digest,
            "clock": now,
            "quality_sha256": hashlib.sha256((expected + "\n").encode()).hexdigest(),
            "private_public_memory": memory,
            "legacy_verified": old is not None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--image", required=True)
    parser.add_argument("--previous")
    args = parser.parse_args()
    print(json.dumps(rehearse(args.snapshot, args.image, args.previous), indent=2))


if __name__ == "__main__":
    main()
