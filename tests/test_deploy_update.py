"""The host's release gate and rollback decisions, exercised without an actual Docker daemon."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from deploy import update


@pytest.fixture
def release(tmp_path, monkeypatch):
    for name, path in (
        ("STATE", tmp_path),
        ("HOLD", tmp_path / "paused"),
        ("PREVIOUS", tmp_path / "previous.json"),
    ):
        monkeypatch.setattr(update, name, path)
    monkeypatch.setattr(update, "fetch_main", lambda: "b" * 40)
    monkeypatch.setattr(update, "live", lambda: ("a" * 40, "old-image", "live-data", []))
    # Each release changes application code unless a test says otherwise.
    monkeypatch.setattr(
        update, "output", lambda *args: "src/ge_advisor/web/app.py\0" if "diff" in args else ""
    )
    monkeypatch.setattr(update, "run", lambda *args: None)
    monkeypatch.setattr(update, "compose", lambda *args: None)
    monkeypatch.setattr(update, "healthy", lambda: None)
    monkeypatch.setattr(update, "checked_image", lambda rev: "new-image")
    monkeypatch.setattr(update, "snapshot", lambda *args: tmp_path / "verified-copy")
    return tmp_path


@pytest.mark.parametrize("stage", ["checked_image", "snapshot"])
def test_failed_check_or_backup_keeps_running_release(release, monkeypatch, stage):
    def fail(*args):
        raise RuntimeError(stage)

    monkeypatch.setattr(update, stage, fail)
    monkeypatch.setattr(update, "switch", lambda *args: pytest.fail("Unexpected service mutation"))
    with pytest.raises(RuntimeError, match=stage):
        update.update()
    assert not update.PREVIOUS.exists()
    assert not update.HOLD.exists()


def test_failed_promotion_records_recovery_before_touching_services(release, monkeypatch):
    def fail(*args):
        assert json.loads(update.PREVIOUS.read_text())["image"] == "old-image"
        assert update.HOLD.exists()
        raise RuntimeError("health")

    monkeypatch.setattr(update, "switch", fail)
    with pytest.raises(RuntimeError, match="health"):
        update.update()
    monkeypatch.setattr(update, "fetch_main", lambda: pytest.fail("Should still be paused"))
    update.update()

    switches = []
    monkeypatch.setattr(update, "switch", lambda *args, **kwargs: switches.append(args))
    monkeypatch.setattr(update, "restore", lambda record: "fresh-volume")
    update.rollback(False)
    assert switches[-1][2] == "live-data"
    update.rollback(True)
    assert switches[-1][2] == "fresh-volume"
    assert update.HOLD.exists()


def test_normal_update_can_repair_an_unhealthy_old_release(release, monkeypatch):
    monkeypatch.setattr(update, "healthy", lambda: pytest.fail("Old health blocks a repair"))
    switches = []
    monkeypatch.setattr(update, "switch", lambda *args, **kwargs: switches.append(args))
    update.update()
    assert switches == [("b" * 40, "new-image", "live-data", "a" * 40, [])]
    assert not update.HOLD.exists()


def test_opt_in_installs_exact_git_bytes_and_restarts_once_across_update_and_rollback(
    tmp_path, monkeypatch
):
    state = tmp_path / "release"
    state.mkdir()
    monkeypatch.setattr(update, "STATE", state)
    monkeypatch.setenv("HOME", str(tmp_path))
    fixture = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(fixture)], check=True)
    monkeypatch.setattr(update, "GIT", ["git", "-C", str(fixture)])
    source = fixture / "scripts/fu_bridge.py"
    source.parent.mkdir()
    revisions = []
    for version in (b"# old\n", b"# new\n\n"):
        source.write_bytes(version)
        subprocess.run(["git", "add", "."], cwd=fixture, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.test",
                "commit",
                "-qm",
                "test version",
            ],
            cwd=fixture,
            check=True,
        )
        revisions.append(
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=fixture, text=True).strip()
        )
    old, new = revisions
    target = tmp_path / ".local/share/ge-advisor/fu_bridge.py"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"# old\n")
    target.chmod(0o700)
    previously_open = target.open("rb")
    log = tmp_path / "calls"
    fake = tmp_path / "systemctl"
    fake.write_text(
        '#!/bin/sh\nprintf "%s\n" "$*" >> "$LOG"\n'
        'if [ "$2" = is-enabled ]; then echo "$ENABLED"; exit 0; fi\n'
        'if [ "$2" = try-restart ]; then exit "$RESTART_CODE"; fi\nexit 1\n'
    )
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("LOG", str(log))
    monkeypatch.setenv("ENABLED", "enabled")
    monkeypatch.setenv("RESTART_CODE", "0")
    update.refresh_private_collector(new)
    assert not log.exists() and target.read_bytes() == b"# old\n"
    (state / "manage-private-collector").touch()
    update.refresh_private_collector(old)
    assert not log.exists()
    monkeypatch.setenv("RESTART_CODE", "1")
    with pytest.raises(subprocess.CalledProcessError):
        update.refresh_private_collector(new)
    assert target.read_bytes() == b"# new\n\n"
    assert target.stat().st_mode & 0o777 == 0o700
    with previously_open:
        assert previously_open.read() == b"# old\n"
    assert (state / "collector-restart-pending").exists()
    monkeypatch.setenv("RESTART_CODE", "0")
    update.refresh_private_collector(new)
    calls = log.read_text().splitlines()
    assert calls.count("--user try-restart ge-advisor-follow.service") == 2
    assert not (state / "collector-restart-pending").exists()
    update.refresh_private_collector(new)
    assert log.read_text().splitlines() == calls
    update.refresh_private_collector(old)
    assert target.read_bytes() == b"# old\n"
    assert target.stat().st_mode & 0o777 == 0o700
    assert log.read_text().splitlines().count("--user try-restart ge-advisor-follow.service") == 3
    monkeypatch.setenv("ENABLED", "disabled")
    update.refresh_private_collector(new)
    assert log.read_text().splitlines().count("--user try-restart ge-advisor-follow.service") == 3


def test_release_validates_target_before_refreshing_collector(release, monkeypatch):
    refreshed = []
    monkeypatch.setattr(update, "refresh_private_collector", refreshed.append)
    with pytest.raises(RuntimeError, match="intended"):
        update.switch("b" * 40, "new-image", "live-data", "a" * 40, [])
    assert not refreshed
    monkeypatch.setattr(update, "live", lambda: ("b" * 40, "new-image", "live-data", []))
    update.switch("b" * 40, "new-image", "live-data", "a" * 40, [])
    update.update()
    assert refreshed == ["b" * 40, "b" * 40]


INERT = (
    "README.md\0research/r42/NOTES.md\0ml/train.py\0tests/test_x.py\0deploy/x.timer\0"
    "public/export.py\0"
)


def test_revision_outside_image_and_host_files_keeps_services(release, monkeypatch, capsys):
    monkeypatch.setattr(update, "output", lambda *args: INERT if "diff" in args else "")
    for stage in ("checked_image", "snapshot", "switch"):
        monkeypatch.setattr(update, stage, lambda *args: pytest.fail("Unexpected release work"))
    refreshed = []
    monkeypatch.setattr(update, "refresh_private_collector", refreshed.append)
    update.update()
    update.update()
    assert refreshed == ["a" * 40, "a" * 40]
    checked = json.loads((release / "checked.json").read_text())
    assert checked == {"rev": "b" * 40, "live": "a" * 40, "files": 6}
    assert capsys.readouterr().out.count("Services stay on") == 1
    assert not update.PREVIOUS.exists() and not update.HOLD.exists()


@pytest.mark.parametrize(
    "path",
    [
        "src/ge_advisor/web/static/notes.md",
        "pyproject.toml",
        "uv.lock",
        "Dockerfile",
        "Cargo.lock",
        "Cargo.toml",
        "crates/ge-web/src/lib.rs",
        "rust-toolchain.toml",
        "compose.yaml",
        "scripts/fu_bridge.py",
        "deploy/update.py",
        "deploy/ci.Dockerfile",
    ],
)
def test_any_other_path_releases(release, monkeypatch, path):
    monkeypatch.setattr(update, "output", lambda *args: INERT + path if "diff" in args else "")
    switches = []
    monkeypatch.setattr(update, "switch", lambda *args, **kwargs: switches.append(args))
    update.update()
    assert switches == [("b" * 40, "new-image", "live-data", "a" * 40, [])]
    assert not (release / "checked.json").exists()


def test_moving_application_code_out_of_the_image_still_releases(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.setattr(update, "GIT", ["git", "-C", str(repo)])
    monkeypatch.setattr(update, "STATE", tmp_path)

    def commit(change):
        change()
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", "c"],
            cwd=repo,
            check=True,
        )
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    (repo / "src").mkdir()
    (repo / "research").mkdir()
    first = commit(lambda: (repo / "src/a.py").write_text("x = 1\n"))
    moved = commit(lambda: (repo / "src/a.py").rename(repo / "research/a.py"))
    docs = commit(lambda: (repo / "README.md").write_text("notes\n"))
    assert not update.unchanged_release(first, moved)
    assert update.unchanged_release(moved, docs)
    # Code that never went live, then documentation: compared with what runs, it still releases.
    code = commit(lambda: (repo / "src/b.py").write_text("y = 2\n"))
    later = commit(lambda: (repo / "README.md").write_text("more notes\n"))
    assert not update.unchanged_release(docs, later)
    assert update.unchanged_release(code, later)


def test_image_copies_no_inert_path():
    """The skip rule holds only while the runtime image copies none of the inert paths."""
    dockerfile = (Path(update.__file__).parent.parent / "Dockerfile").read_text()
    sources = [
        source.rstrip("/")
        for line in dockerfile.splitlines()
        if line.startswith(("COPY ", "ADD ")) and "--from=" not in line
        for source in line.split()[1:-1]
        if not source.startswith("--")
    ]
    assert sources and "." not in sources
    assert not [s for s in sources if update.inert(s) or update.inert(s + "/")]


def test_failed_gate_leaves_a_record_until_a_healthy_release(release, monkeypatch, capsys):
    def red(rev):
        raise subprocess.CalledProcessError(1, ("docker", "build", "-f", "deploy/ci.Dockerfile"))

    monkeypatch.setattr(update, "checked_image", red)
    monkeypatch.setattr(update, "switch", lambda *args: pytest.fail("Unexpected service mutation"))
    with pytest.raises(subprocess.CalledProcessError):
        update.update()
    failed = json.loads((release / "failed.json").read_text())
    assert failed["rev"] == "b" * 40 and failed["live"] == "a" * 40
    assert failed["step"] == "source checks" and failed["exit"] == 1
    assert "source checks failed" in capsys.readouterr().out
    monkeypatch.setattr(update, "checked_image", lambda rev: "new-image")
    monkeypatch.setattr(update, "switch", lambda *args: None)
    update.update()
    assert not (release / "failed.json").exists()


@pytest.mark.parametrize("status", [0, 1])
def test_snapshot_removes_partial_copy_and_keeps_verified_set(tmp_path, monkeypatch, status):
    monkeypatch.setattr(update, "STATE", tmp_path)
    monkeypatch.setattr(update, "rust_runtime", lambda image: False)
    owned = tmp_path / "ownership"

    def run(*args):
        mount = next(v for v in args if v.endswith(":/backup"))
        folder = Path(mount.removesuffix(":/backup"))
        (folder / "set").mkdir()
        # Run the actual exit trap against a fake chown, including when verification fails.
        script = args[args.index("-ec") + 1]
        script = script.replace("/backup", str(folder))
        script = script.replace(f"{update.PYTHON} -m ge_advisor.storage_backup", "check")
        subprocess.run(
            [
                "sh",
                "-ec",
                f"chown() {{ touch {owned}; }}\n"
                f'check() {{ [ "$1" = create ] || return {status}; }}\n' + script,
                "backup",
                "1",
                "1",
            ],
            check=True,
        )

    monkeypatch.setattr(update, "run", run)
    if status:
        with pytest.raises(subprocess.CalledProcessError):
            update.snapshot("volume", "image", [])
        assert list((tmp_path / "backups").iterdir()) == []
    else:
        assert (update.snapshot("volume", "image", []) / "set").is_dir()
    assert owned.exists()


def test_new_image_switches_public_before_stopping_the_ingester(release, monkeypatch):
    operations = []
    rev, old = "b" * 40, "a" * 40
    monkeypatch.setattr(update, "rust_runtime", lambda image: True)
    monkeypatch.setattr(update, "compose", lambda *args: operations.append(args))
    monkeypatch.setattr(update.time, "time", lambda: 1700000000.5)
    monkeypatch.setattr(
        update, "healthy", lambda ports=None, **kw: operations.append(("healthy", ports, kw))
    )
    monkeypatch.setattr(update, "live", lambda: (rev, "new", "data", []))
    update.switch(rev, "new", "data", old, [])
    up = ("up", "-d", "--no-build", "--pull", "never", "--no-deps")
    assert operations == [
        (rev, "data", [], *up, "ge-public"),
        ("healthy", update.HEALTH[1:], {"public_startup": True}),
        (old, "data", [], "stop", "ge-advisor"),
        (rev, "data", [], *up, "ge-advisor"),
        ("healthy", None, {"minimum_latest": 1700000001}),
    ]


def test_unhealthy_public_cannot_start_a_second_ingester(release, monkeypatch):
    steps = []
    monkeypatch.setattr(update, "rust_runtime", lambda image: True)
    monkeypatch.setattr(update, "compose", lambda *args: steps.append(args))

    def fail(ports, *, public_startup):
        assert public_startup and ports == update.HEALTH[1:]
        raise RuntimeError("public unhealthy")

    monkeypatch.setattr(update, "healthy", fail)
    with pytest.raises(RuntimeError, match="public unhealthy"):
        update.update()
    assert [s[-1] for s in steps] == ["ge-public", "ge-public"]
    assert update.HOLD.is_file() and update.PREVIOUS.is_file()


def test_distroless_snapshot_and_restore_use_image_entrypoint(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(update, "STATE", tmp_path)
    monkeypatch.setattr(update, "output", lambda *args: "rust" if "inspect" in args else "new")
    monkeypatch.setattr(update, "run", lambda *args: commands.append(args))
    storage = ["GE_DB_PATH=/data/ge-advisor.db"]
    path = update.snapshot("current", "tag", storage)
    assert update.restore({"image": "tag", "backup": str(path), "storage": storage}) == "new"
    create, restore = commands
    for cmd in commands:
        assert "--entrypoint" not in cmd and "--network=none" in cmd and "--user=0" in cmd
        assert storage[0] in cmd
    assert "current:/data" in create and f"{path}:/backup" in create
    assert create[-6:] == (
        "tag",
        "backup",
        "create",
        "/backup/set",
        "--owner",
        f"{os.getuid()}:{os.getgid()}",
    )
    assert "new:/data" in restore and f"{path}:/backup:ro" in restore
    assert restore[-6:] == ("tag", "backup", "restore", "/backup/set", "--owner", "10001:10001")


def test_nested_python_rollback_uses_the_archived_image_and_a_private_stage(tmp_path, monkeypatch):
    import sys
    from contextlib import closing

    from ge_advisor import accounts, db, storage_backup
    from ge_advisor.config import Config

    live = Config(db_path=tmp_path / "live/market.db")
    db.initialize_storage(live)
    accounts.Registry(accounts.registry_path(live)).initialize()
    with closing(db.account_connection(live)) as conn, conn:
        conn.execute("INSERT INTO settings VALUES ('synthetic','42')")
    backup = tmp_path / "snapshot"
    storage_backup.backup(live, backup / "set")
    commands = []
    monkeypatch.setattr(update, "output", lambda *args: "new")
    monkeypatch.setattr(update, "run", lambda *args: commands.append(args))
    monkeypatch.setattr(update, "rust_runtime", lambda image: False)
    paths = ["GE_ACCOUNTS_DIR=/data", "GE_DB_PATH=/data/prices/market.db"]
    previous = {"image": "old-python", "storage": paths, "backup": backup}
    assert update.restore(previous) == "new"
    (command,) = commands
    assert "--network=none" in command and "new:/data" in command
    assert f"{backup}:/backup:ro" in command
    assert command[-5:-3] == ("old-python", "-ec")
    assert '"$1" /data /backup/set && chown -R advisor:advisor /data' in command[-3]
    assert command[-2] == "restore"
    volume = tmp_path / "empty"
    volume.mkdir()
    cfg = Config(db_path=volume / "prices/market.db", accounts_dir=volume)
    args = [sys.executable, "-c", command[-1], str(volume), str(backup / "set")]
    env = {"GE_ACCOUNTS_DIR": str(volume), "GE_DB_PATH": str(cfg.db_path)}
    subprocess.run(args, env=env, check=True)
    assert accounts.registry_path(cfg).is_file()
    assert {p.name for p in volume.iterdir()} == {"default.db", "prices"}
    db.initialize_storage(cfg)
    with closing(db.account_connection(cfg)) as conn:
        row = conn.execute("SELECT value_json FROM settings WHERE key='synthetic'").fetchone()
        assert row[0] == "42"
    # The updater may never merge a second restore into a populated volume.
    retry = subprocess.run(args, env=env, capture_output=True)
    assert retry.returncode and b"new empty volume" in retry.stderr


def test_separate_python_restore_keeps_the_existing_cli(monkeypatch):
    commands = []
    monkeypatch.setattr(update, "output", lambda *args: "new")
    monkeypatch.setattr(update, "run", lambda *args: commands.append(args))
    monkeypatch.setattr(update, "rust_runtime", lambda image: False)
    for paths in ([], ["GE_ACCOUNTS_DIR=/data/other", "GE_DB_PATH=/data/prices/market.db"]):
        update.restore({"image": "previous", "storage": paths, "backup": "snapshot"})
        assert "-m ge_advisor.storage_backup restore /backup/set" in commands[-1][-1]


@pytest.mark.parametrize(
    "storage",
    [
        ["GE_ACCOUNTS_DIR=/data/../elsewhere"],
        ["GE_DB_PATH=relative/market.db"],
        ["GE_PORT=8000"],
        ["GE_DB_PATH=/data/a", "GE_DB_PATH=/data/b"],
    ],
)
def test_invalid_recorded_storage_is_rejected_before_creating_a_volume(monkeypatch, storage):
    monkeypatch.setattr(update, "output", lambda *args: pytest.fail("unexpected Docker call"))
    with pytest.raises(ValueError):
        update.restore({"image": "previous", "storage": storage, "backup": "snapshot"})


def test_storage_override_preserves_custom_paths_and_dollar_signs(tmp_path, monkeypatch):
    monkeypatch.setattr(update, "STATE", tmp_path)
    monkeypatch.setattr(update, "output", lambda *args: "")
    configs = []

    def capture(*args, **kwargs):
        config = Path(args[7])
        configs.append(json.loads(config.read_text()))

    monkeypatch.setattr(update, "run", capture)
    storage = ["GE_ACCOUNTS_DIR=/data/other/players", "GE_DB_PATH=/data/$set/a=b.db"]
    update.compose("a" * 40, "data", storage, "config", "--quiet")
    (override,) = configs
    assert override["volumes"] == {"ge-data": {"external": True, "name": "data"}}
    for service in update.SERVICES:
        assert override["services"][service]["environment"] == {
            "GE_ACCOUNTS_DIR": "/data/other/players",
            "GE_DB_PATH": "/data/$$set/a=b.db",
        }
    with pytest.raises(ValueError, match="Unexpected storage"):
        update.compose("a" * 40, "data", ["GE_PORT=9999"], "config")
    assert len(configs) == 1


def test_new_release_rejects_correct_volume_with_wrong_database_paths(release, monkeypatch):
    storage = ["GE_DB_PATH=/data/custom.db"]
    monkeypatch.setattr(update, "live", lambda: ("b" * 40, "new", "data", []))
    with pytest.raises(RuntimeError, match="paths"):
        update.switch("b" * 40, "new", "data", "a" * 40, storage)


@pytest.mark.parametrize("restore", [False, True])
def test_rust_rollback_starts_its_writer_before_waiting_for_fresh_prices(
    release, monkeypatch, restore
):
    rev, old = "a" * 40, "b" * 40
    storage = ["GE_DB_PATH=/data/quotes.db"]
    volume = "restored" if restore else "current"
    update.PREVIOUS.write_text(
        json.dumps(dict(rev=rev, target=old, image="rust", storage=storage, volume="current"))
    )
    steps = []
    monkeypatch.setattr(update, "restore", lambda info: "restored")
    monkeypatch.setattr(update, "rust_runtime", lambda image: True)
    monkeypatch.setattr(update, "live", lambda: (rev, "rust", volume, storage))
    monkeypatch.setattr(update, "compose", lambda *args: steps.append(args))
    monkeypatch.setattr(update, "healthy", lambda *, minimum_latest: steps.append(minimum_latest))
    monkeypatch.setattr(update.time, "time", lambda: 1234.99)
    update.rollback(restore)
    assert steps == [
        (old, volume, storage, "stop", *update.SERVICES),
        (rev, volume, storage, "up", "-d", "--no-build", "--pull", "never", *update.SERVICES),
        1235,
    ]
    assert update.HOLD.exists()


def _report(age=0.1, *, error=None, stale=None):
    checks = {name: name != stale for name in ("latest", "1h", "5m")}
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "endpoints": {"latest": {"data_age_s": age, "last_error": error}},
    }


@pytest.mark.parametrize("age,error", [(30, None), (0.25, "failed"), (-1, None), (None, None)])
def test_receipt_must_be_newer_than_old_writer_and_successful(monkeypatch, age, error):
    monkeypatch.setattr(update.time, "time", lambda: 1750.75)
    monkeypatch.setenv("GE_RELEASE_HEALTH_SECONDS", "0")
    monkeypatch.setattr(update, "health_report", lambda *args: _report(age, error=error))
    with pytest.raises(RuntimeError, match="health checks failed"):
        update.healthy(minimum_latest=1750)
    monkeypatch.setattr(update, "health_report", lambda *args: _report(0.7))
    update.healthy(minimum_latest=1750)


def test_only_shared_staleness_or_an_unreachable_writer_permits_repair(monkeypatch):
    monkeypatch.setenv("GE_RELEASE_HEALTH_SECONDS", "0")

    def readiness(writer, public=None):
        def read(opener, port):
            if port == update.HEALTH[1]:
                return public or _report(stale="latest")
            if writer is None:
                raise ConnectionRefusedError()
            return writer

        monkeypatch.setattr(update, "health_report", read)
        update.healthy(update.HEALTH[1:], public_startup=True)

    for report in (_report(), _report(stale="5m")):
        with pytest.raises(RuntimeError):
            readiness(report)
    readiness(None)
    readiness(_report(stale="latest"))
    two_failures = _report(stale="latest")
    two_failures["checks"]["5m"] = False
    # A shared outage must not conceal a second feed failing only in Rust.
    with pytest.raises(RuntimeError):
        readiness(_report(stale="latest"), two_failures)
    readiness(two_failures, two_failures)
    readiness(two_failures)
    # Even during a repair the completed switch must pass both health checks.
    with pytest.raises(RuntimeError):
        update.healthy()


def test_public_readiness_accepts_only_the_app_feed_response():
    from io import BytesIO
    from urllib.error import HTTPError

    class Opener:
        def __init__(self, content, status=503):
            self.content = content
            self.status = status

        def open(self, url, timeout):
            raise HTTPError(url, self.status, "unavailable", {}, BytesIO(self.content))

    report = _report(stale="5m")
    body = json.dumps(report).encode()
    assert update.health_report(Opener(body), "8711") == report
    for data in (b"<p>Unavailable</p>", b"{}", b"null", json.dumps(_report()).encode()):
        with pytest.raises(ValueError):
            update.health_report(Opener(data), "8711")
    with pytest.raises(ValueError):
        update.health_report(Opener(body, status=502), "8711")


def _container():
    return {
        "Mounts": [
            {"Destination": "/data", "Type": "volume", "Name": "stores"},
            {"Destination": "/models", "Type": "bind"},
        ],
        "HostConfig": {
            "Mounts": [
                {"Target": "/data", "VolumeOptions": None},
                {"Target": "/models", "VolumeOptions": {"Subpath": "current"}},
            ],
            "Tmpfs": {"/tmp": "size=1g"},
        },
    }


def test_snapshot_preflight_requires_the_whole_data_volume():
    item = _container()
    assert update.data_volume(item, "public") == "stores"
    item["HostConfig"]["Mounts"][0]["VolumeOptions"] = {"Subpath": "accounts"}
    with pytest.raises(ValueError, match="subpath"):
        update.data_volume(item, "public")

    item = _container()
    item["HostConfig"]["Tmpfs"]["/data/accounts"] = ""
    with pytest.raises(ValueError, match="nested"):
        update.data_volume(item, "public")

    item = _container()
    item["Mounts"].append({"Destination": "/data/other/visitors", "Type": "bind"})
    with pytest.raises(ValueError, match="nested"):
        update.data_volume(item, "public")


@pytest.mark.parametrize(
    "ports",
    [["8710"], ["8710", "8710"], ["08710", "8710"], ["0", "9000"], ["abc", "8711"], ["1", "65536"]],
)
def test_invalid_health_ports_refuse_switch_before_any_changes(release, monkeypatch, ports):
    monkeypatch.setattr(update, "HEALTH", ports)
    monkeypatch.setattr(update, "run", lambda *args: pytest.fail("Unexpected service mutation"))
    with pytest.raises(ValueError, match="distinct loopback"):
        update.switch("b" * 40, "new", "data", "a" * 40, [])
    assert not (release / "volume").exists()


def test_resuming_rust_needs_a_successful_poll_after_inspection(tmp_path, monkeypatch):
    hold = tmp_path / "paused"
    hold.write_text("interrupted")
    monkeypatch.setattr(update, "HOLD", hold)
    monkeypatch.setattr(update, "live", lambda: ("b" * 40, "rust", "data", []))
    monkeypatch.setattr(update, "rust_runtime", lambda image: image == "rust")
    monkeypatch.setenv("GE_RELEASE_HEALTH_SECONDS", "0")
    monkeypatch.setattr(update.time, "time", lambda: 1700.8)
    monkeypatch.setattr(update, "health_report", lambda *args: _report(age=0.1))
    with pytest.raises(RuntimeError, match="health checks failed"):
        update.resume()
    assert hold.exists()
    # Resume calculates a cutoff in the next whole second. A new successful
    # receipt after it may clear the hold, even if the current release is main.
    clock = iter([1700.8, 1702.25, 1702.25])
    monkeypatch.setattr(update.time, "time", lambda: next(clock))
    update.resume()
    assert not hold.exists()


def test_resuming_legacy_service_rechecks_the_image_before_unpausing(release, monkeypatch):
    update.HOLD.write_text("interrupted")
    monkeypatch.setattr(update, "rust_runtime", lambda image: False)
    active = ("b" * 40, "legacy", "stores", [])
    changed = ("a" * 40, "other", "stores", [])
    checks = iter((active, changed, active, active))
    monkeypatch.setattr(update, "live", lambda: next(checks))
    with pytest.raises(RuntimeError, match="changed during"):
        update.resume()
    assert update.HOLD.exists()
    update.resume()
    assert not update.HOLD.exists()
