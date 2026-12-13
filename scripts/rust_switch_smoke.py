"""Rehearse the host updater with two labelled local images and disposable state.

Run from the private checkout with both revisions in Git. Exercise the real
Compose switch, backup and rollback. Replace host ports with in-container
health checks and remove networking, ingest, restart and all host mounts.
"""

import argparse
import json
import re
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from deploy import update
from scripts.rust_release_smoke import docker, local, seed, verify


def revision(image: str) -> str:
    label = '{{index .Config.Labels "org.opencontainers.image.revision"}}'
    return update.commit(docker("image", "inspect", "-f", label, image))


def offline(project: str, rev: str, now: int, rust: bool) -> str:
    # Select fields from the labelled release. A new Compose file gets only a
    # generated image tag, the release's probe, the temporary volume and two
    # disconnected services. Neither application can use the live network.
    source = subprocess.check_output(["git", "show", f"{rev}:compose.yaml"])
    parsed = json.loads(
        subprocess.check_output(
            [
                "docker",
                "compose",
                "-p",
                project,
                "--env-file",
                "/dev/null",
                "-f",
                "-",
                "config",
                "--format=json",
            ],
            input=source,
        )
    )
    services = {}
    for name in update.SERVICES:
        base = parsed["services"][name]
        public = name == "ge-public"
        if rust:
            command = base["command"]
            if command != (["public"] if public else ["run"]):
                raise ValueError(f"Unexpected Rust command for {name}")
            command = [*command, "--now", str(now)]
        else:
            app = (
                "create_public_app(cfg, clock=clock)"
                if public
                else ("create_app(cfg, clock=clock, run_ingest=False)")
            )
            command = [
                update.PYTHON,
                "-c",
                "import uvicorn; from ge_advisor.config import load_config; "
                "from ge_advisor.web.app import create_app; "
                "from ge_advisor.web.public import create_public_app; "
                f"cfg=load_config(); clock=lambda: {now}; "
                f"uvicorn.run({app},host='127.0.0.1',port=cfg.port,access_log=False)",
            ]
        service = {
            "image": f"{project}-ge-advisor:{rev}",
            "command": command,
            "network_mode": "none",
            "volumes": ["ge-data:/data"],
            "restart": "no",
            "environment": {
                "GE_API_BASE": "http://127.0.0.1:1",
                "GE_PORT": base["environment"].get("GE_PORT", "8710"),
                "GE_PUBLIC_ORIGIN": "https://game.example",
                "GE_USER_AGENT": "ge-advisor offline release check - test@example.com",
            },
            "healthcheck": base["healthcheck"],
        }
        if public:
            service["depends_on"] = base["depends_on"]
        services[name] = service
    return json.dumps({"services": services, "volumes": {"ge-data": {}}})


def containers(project: str, service: str) -> list[str]:
    return docker(
        "ps",
        "-aq",
        "--filter",
        f"label=com.docker.compose.project={project}",
        "--filter",
        f"label=com.docker.compose.service={service}",
    ).split()


def probe(project: str, service: str) -> str:
    (cid,) = containers(project, service)
    meta = json.loads(docker("inspect", cid))[0]
    if meta["HostConfig"]["NetworkMode"] != "none":
        raise RuntimeError("Unexpected network access")
    cmd, *args = meta["Config"]["Healthcheck"]["Test"]
    if cmd != "CMD":
        raise RuntimeError("Expected exec health probe")
    deadline = time.monotonic() + 120
    while True:
        result = subprocess.run(["docker", "exec", cid, *args], capture_output=True)
        if result.returncode == 0:
            return meta["Image"]
        if (
            time.monotonic() > deadline
            or docker("inspect", "-f", "{{.State.Running}}", cid) != "true"
        ):
            raise RuntimeError(f"Unhealthy {service}: {result.stderr[:250]}")
        time.sleep(0.5)


def rehearse(
    snapshot: Path,
    image: str,
    previous: str,
    *,
    custom_storage: bool = False,
    nested_storage: bool = False,
) -> dict:
    image, previous = local(image), local(previous)
    if not update.rust_runtime(image) or update.rust_runtime(previous):
        raise ValueError("Supply the local Rust release and its previous Python image")
    old, rev = revision(previous), revision(image)
    if old == rev:
        raise ValueError("Expected two distinct release commits")
    project = "ge-rehearsal-" + uuid4().hex
    with TemporaryDirectory(prefix="ge-switch-") as tmp, ExitStack() as stack:
        path = Path(tmp)
        digest, now, _ = seed(snapshot, path)
        state = path / "release"
        state.mkdir()
        original = update.output
        base = {
            f"{old}:compose.yaml": offline(project, old, now, False),
            f"{rev}:compose.yaml": offline(project, rev, now, True),
        }
        volumes = []
        checks = []

        def output(*args):
            if args[:2] == ("git", "show"):
                return base[args[2]]
            value = original(*args)
            if args == ("docker", "volume", "create"):
                if not re.fullmatch("[0-9a-f]{64}", value):
                    raise RuntimeError("Expected a new anonymous volume")
                volumes.append(value)
            return value

        def healthy(ports=None, *, public_startup=False, minimum_latest=None):
            private, public = (probe(project, name) for name in update.SERVICES)
            if ports is not None:
                if (
                    not public_startup
                    or ports != update.HEALTH[1:]
                    or (private, public) != (previous, image)
                ):
                    raise RuntimeError("Expected the old writer and new public service")
                checks.append("public first")
            elif private == public == image:
                # The test clock is frozen. The actual freshness gate is
                # exercised separately in the updater tests.
                if minimum_latest is None:
                    raise RuntimeError("Missing new ingester check")
                checks.append("both Rust")
            elif private == public == previous:
                checks.append("both Python")
            else:
                raise RuntimeError("Unexpected pair of service images")

        stack.enter_context(
            patch.multiple(
                update,
                PROJECT=project,
                IMAGE=f"{project}-ge-advisor",
                STATE=state,
                HOLD=state / "paused",
                PREVIOUS=state / "previous.json",
                GIT=["git"],
                output=output,
                healthy=healthy,
                fetch_main=lambda: rev,
                checked_image=lambda _: image,
            )
        )

        def cleanup():
            for service in update.SERVICES:
                for cid in containers(project, service):
                    docker("stop", "-t", "15", cid)
                    docker("rm", cid)
            for volume in volumes:
                docker("volume", "rm", volume)
            for tag in [old, rev]:
                subprocess.run(
                    ["docker", "image", "rm", f"{project}-ge-advisor:{tag}"], capture_output=True
                )

        stack.callback(cleanup)
        storage = ["GE_DB_PATH=/data/ge-advisor.db"]
        if nested_storage:
            storage = ["GE_ACCOUNTS_DIR=/data", "GE_DB_PATH=/data/quotes/market.db"]
        elif custom_storage:
            storage = ["GE_ACCOUNTS_DIR=/data/other/players", "GE_DB_PATH=/data/quotes/market.db"]
        volume = update.restore({"image": previous, "storage": storage, "backup": tmp})
        update.switch(old, previous, volume, old, storage)
        update.update()
        if update.HOLD.exists() or update.live()[:3] != (rev, image, volume):
            raise RuntimeError("Promotion did not reach the requested shared volume")
        verify(Path(json.loads(update.PREVIOUS.read_text())["backup"]))
        verify(update.snapshot(volume, image, storage))
        update.rollback(False)
        if update.live()[:3] != (old, previous, volume) or not update.HOLD.exists():
            raise RuntimeError("Previous services did not retain the shared data volume")
        update.rollback(True)
        restored = update.live()[2]
        if restored == volume or restored != volumes[-1]:
            raise RuntimeError("Expected backup restore to use another volume")
        verify(update.snapshot(restored, previous, storage))
        expected = ["both Python", "public first", "both Rust", "both Python", "both Python"]
        if checks != expected:
            raise RuntimeError(f"Unexpected cutover sequence {checks}")
        return {"source": digest, "previous": old, "release": rev, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--image", required=True)
    parser.add_argument("--previous", required=True)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--custom-storage", action="store_true")
    layout.add_argument(
        "--nested-storage",
        action="store_true",
        help="Exercise rollback with the market inside the private account root",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            rehearse(
                args.snapshot,
                args.image,
                args.previous,
                custom_storage=args.custom_storage,
                nested_storage=args.nested_storage,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
