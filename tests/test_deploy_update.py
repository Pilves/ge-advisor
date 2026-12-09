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
    monkeypatch.setattr(update, "switch", lambda *args: switches.append(args))
    monkeypatch.setattr(update, "restore", lambda record: "fresh-volume")
    update.rollback(False)
    assert switches[-1][2] == "live-data"
    update.rollback(True)
    assert switches[-1][2] == "fresh-volume"
    assert update.HOLD.exists()


def test_normal_update_can_repair_an_unhealthy_old_release(release, monkeypatch):
    monkeypatch.setattr(update, "healthy", lambda: pytest.fail("Old health blocks a repair"))
    switches = []
    monkeypatch.setattr(update, "switch", lambda *args: switches.append(args))
    update.update()
    assert switches == [("b" * 40, "new-image", "live-data", "a" * 40)]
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
        update.switch("b" * 40, "new-image", "live-data", "a" * 40)
    assert not refreshed
    monkeypatch.setattr(update, "live", lambda: ("b" * 40, "new-image", "live-data", []))
    update.switch("b" * 40, "new-image", "live-data", "a" * 40)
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
        "compose.yaml",
        "scripts/fu_bridge.py",
        "deploy/update.py",
        "deploy/ci.Dockerfile",
    ],
)
def test_any_other_path_releases(release, monkeypatch, path):
    monkeypatch.setattr(update, "output", lambda *args: INERT + path if "diff" in args else "")
    switches = []
    monkeypatch.setattr(update, "switch", lambda *args: switches.append(args))
    update.update()
    assert switches == [("b" * 40, "new-image", "live-data", "a" * 40)]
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
