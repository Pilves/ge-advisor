import json
import os
import signal
import sqlite3
import subprocess
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from ge_advisor import db
from ml import market_checkpoint as snapshot
from ml import market_checkpoint_feed as feed


def test_readonly_source_and_fallback_for_wal_reader_only(tmp_path):
    calls = []
    timestamp = 1_795_144_000

    def fake(args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            return CompletedProcess(args, 74, "", "")
        dest = (
            args[args.index("--mount") + 1]
            .removeprefix("type=bind,src=")
            .removesuffix(",dst=/checkpoint")
        )
        (Path(dest) / "market.part").write_bytes(b"fixture")
        info = {"newest_closed_nonempty_5m": timestamp - 600, "latest_fetched_at": timestamp - 4}
        return CompletedProcess(args, 0, json.dumps(info), "")

    marker = snapshot.publish(
        tmp_path, "sha256:" + "a" * 64, start=time.monotonic(), run=fake, clock=lambda: timestamp
    )
    assert all("--network=none" in args and "/usr/bin/ionice" in args for args in calls)
    assert all("--init" in args and "--rm" in args for args in calls)
    assert calls[0][-1] == calls[1][-1]
    assert [a for args in calls for a in args if a.startswith(snapshot.VOLUME)] == [
        snapshot.VOLUME + ":/data:ro",
        snapshot.VOLUME + ":/data:rw",
    ]
    assert marker["mount"] == "rw"
    assert feed.prefer(tmp_path, timestamp, timestamp + 300, 915, None, "none") == (None, "none")
    primary, status = feed.prefer(tmp_path, timestamp + 2, timestamp + 300, 915, None, "none")
    assert status == "eligible"
    stage = tmp_path / "pin"
    stage.mkdir()
    docs = {}
    dest = feed.pin(primary, stage, docs, lambda path, target: target.hardlink_to(path))
    assert dest.read_bytes() == b"fixture" and docs[str(dest)]["available_after"] == timestamp
    assert (dest.parent / "source.json").is_file()
    assert json.loads((dest.parent / "source.json").read_bytes())["release_started_at"] == timestamp
    old = (None, None, {"release_started_at": timestamp - 1})
    assert feed.prefer(tmp_path, timestamp + 2, timestamp + 901, 915, old, "eligible") == (
        old,
        "eligible",
    )


def test_non_wal_failure_never_retries_or_publishes(tmp_path):
    calls = []

    def fail(args, **kwargs):
        calls.append(args)
        return CompletedProcess(args, 1 if args[1] == "run" else 0, "", "")

    with pytest.raises(RuntimeError, match="failed with 1"):
        snapshot.publish(tmp_path, "sha256:" + "a" * 64, start=time.monotonic(), run=fail)
    assert [args[1] for args in calls] == ["run", "container"]
    assert list(tmp_path.iterdir()) == []


def test_retention_and_bounded_service(tmp_path):
    assert snapshot.MARKET_TABLES == db.MARKET_TABLES
    for t in range(6):
        name = datetime.fromtimestamp(1_795_144_000 + 3600 * t, UTC).strftime(
            "market-%Y%m%dT%H%M%SZ"
        )
        (tmp_path / (name + ".json")).touch()
        (tmp_path / (name + ".db")).touch()
    (tmp_path / "unrelated.db").touch()
    snapshot.prune(tmp_path)
    assert len(list(tmp_path.glob("market-*.json"))) == len(list(tmp_path.glob("market-*.db"))) == 3
    assert (tmp_path / "unrelated.db").is_file()
    done = {"phase": "finished", "preissue": "finished"}
    assert snapshot.lifetime(snapshot.LAST_ISSUE - 1, {}, {}) == "collect"
    assert snapshot.lifetime(snapshot.LAST_ISSUE, done, {}) == "await_grade"
    assert snapshot.lifetime(snapshot.LAST_ISSUE + 1, done, {"status": "graded"}) == "disable"
    assert snapshot.lifetime(snapshot.GRADING_DEADLINE + 1, {}, {}) == "disable"


def test_elapsed_attempt_guard_blocks_docker_access_in_the_same_hour(tmp_path, monkeypatch):
    ts = 1_795_144_000
    monkeypatch.setattr(snapshot.time, "time", lambda: ts)
    monkeypatch.setattr(snapshot, "STATE", tmp_path / "missing-native")
    monkeypatch.setattr(snapshot, "DAY_LOW_STATE", tmp_path / "missing-dependent")
    monkeypatch.setattr(snapshot.subprocess, "check_output", lambda *a, **k: pytest.fail("Docker"))
    (tmp_path / ".last-attempt.json").write_text(json.dumps({"utc_hour": ts // 3600}))
    snapshot.capture(tmp_path)


def test_only_calendar_trigger_waits_for_the_newest_close():
    assert snapshot.receipt_delay(snapshot.TIMER, 3 * 3600 + 3001.5) == 18.5
    assert snapshot.receipt_delay(snapshot.TIMER, 3 * 3600 + 3021) == 0
    assert snapshot.receipt_delay(None, 3 * 3600 + 3001) == 0
    assert snapshot.receipt_delay(snapshot.TIMER, 3 * 3600 + 60) == 0


def test_shared_deadline_includes_receipt_wait_image_lookup_and_launch(tmp_path, monkeypatch):
    timestamp = (1_795_144_000 // 3600) * 3600 + 3000
    steady = [123.0]
    monkeypatch.setattr(snapshot.time, "monotonic", lambda: steady[0])
    monkeypatch.setattr(snapshot.time, "time", lambda: timestamp)
    monkeypatch.setattr(
        snapshot.time, "sleep", lambda seconds: steady.__setitem__(0, steady[0] + seconds)
    )
    monkeypatch.setattr(snapshot, "STATE", tmp_path / "missing-state")
    monkeypatch.setattr(snapshot, "DAY_LOW_STATE", tmp_path / "missing-dependent")
    monkeypatch.setenv("TRIGGER_UNIT", snapshot.TIMER)

    def inspect(args, *, text, timeout):
        assert timeout == snapshot.HOST_SECONDS - 20
        steady[0] += 17
        return "sha256:" + "a" * 64

    def launch(args, **kw):
        assert not kw.get("capture_output") and "stderr" not in kw  # diagnostics stream to journal
        assert kw["timeout"] == snapshot.HOST_SECONDS - 37
        assert float(args[-1]) == 123
        dest = Path(args[args.index("--mount") + 1].split("src=")[1].split(",dst=")[0])
        (dest / "market.part").write_bytes(b"synthetic")
        return CompletedProcess(args, 0, "{}", "")

    publish = snapshot.publish
    monkeypatch.setattr(
        snapshot,
        "publish",
        lambda root, image, *, start: publish(root, image, start=start, run=launch),
    )
    monkeypatch.setattr(snapshot.subprocess, "check_output", inspect)
    snapshot.capture(tmp_path)
    assert snapshot.WORKER_SECONDS < snapshot.HOST_SECONDS < snapshot.CLEANUP_SECONDS < 300


@pytest.mark.parametrize("cause", ["host-term", "cli-timeout"])
def test_interrupt_removes_only_owned_worker_before_its_stage(tmp_path, cause):
    cid = "6" * 64
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    active = []
    calls = []

    def daemon(args, **kwargs):
        if args[1] == "run":
            stage = next(tmp_path.glob(".capture-worker-*"))
            assert args[args.index("--label") + 1] == f"{snapshot.LABEL}={stage}"
            active.append(stage)
            if cause == "host-term":
                signal.raise_signal(signal.SIGTERM)
            raise subprocess.TimeoutExpired(args, 1)
        calls.append(args[2])
        stage = next(tmp_path.glob(".capture-worker-*"))
        if args[2] == "rm":
            assert args == ["docker", "container", "rm", "-f", cid]
            active.clear()
        else:
            token = snapshot.STAGE.fullmatch(stage.name)[1]
            assert f"name=^/ge-ml-checkpoint-{token}$" in args
        return CompletedProcess(args, 0, f"{cid} {stage}" if active else "", "")

    with (
        pytest.raises((InterruptedError, subprocess.TimeoutExpired)),
        snapshot.stop_at(time.monotonic() + 10),
    ):
        snapshot.publish(tmp_path, "sha256:" + "a" * 64, start=time.monotonic(), run=daemon)
    assert calls == ["ls", "rm", "ls"] and list(tmp_path.iterdir()) == [unrelated]


@pytest.mark.parametrize("case", ["daemon-unavailable", "wrong-label", "still-mounted"])
def test_unconfirmed_worker_preserves_stage_and_prevents_new_capture(tmp_path, monkeypatch, case):
    stage = tmp_path / (".capture-worker-" + "a" * 32)
    stage.mkdir()
    (stage / "market.part").touch()
    calls = []

    def daemon(args, **kwargs):
        calls.append(args[2])
        if case == "daemon-unavailable":
            raise subprocess.TimeoutExpired(args, 1)
        label = str(stage) if case == "still-mounted" else "someone-else"
        return CompletedProcess(args, 0, "6" * 64 + " " + label, "")

    monkeypatch.setattr(snapshot.subprocess, "run", daemon)
    monkeypatch.setattr(
        snapshot.subprocess,
        "check_output",
        lambda *args, **kwargs: pytest.fail("Started new capture"),
    )
    monkeypatch.setattr(snapshot.time, "time", lambda: 1_795_144_000)
    monkeypatch.setattr(snapshot, "STATE", tmp_path / "missing-state")
    monkeypatch.setattr(snapshot, "DAY_LOW_STATE", tmp_path / "missing-dependent")
    with pytest.raises((RuntimeError, subprocess.TimeoutExpired)):
        snapshot.capture(tmp_path)
    snapshot.capture(tmp_path)  # this hour remains reserved
    assert calls == (["ls", "rm", "ls"] if case == "still-mounted" else ["ls"])
    assert (stage / "market.part").exists() and not list(tmp_path.glob("market-*.json"))


@pytest.mark.parametrize("stop", [signal.SIGTERM, signal.SIGALRM])
def test_container_supervisor_reaps_local_blocked_child(tmp_path, monkeypatch, stop):
    # This synthetic child cannot open any source or talk to Docker.
    fixture = tmp_path / "blocked.py"
    fixture.write_text(
        f"import os, signal, time\nos.kill(os.getppid(), {int(stop)})\ntime.sleep(30)\n"
    )
    children = []
    popen = subprocess.Popen

    def local_child(args):
        child = popen(args)
        children.append(child)
        return child

    monkeypatch.setattr(snapshot, "__file__", str(fixture))
    monkeypatch.setattr(snapshot.subprocess, "Popen", local_child)
    with pytest.raises((InterruptedError, TimeoutError)):
        snapshot.worker(os.getuid(), os.getgid(), time.monotonic())
    assert len(children) == 1 and children[0].returncode == -signal.SIGKILL


def test_only_source_wal_open_error_allows_fallback(tmp_path, monkeypatch, capsys):
    source = tmp_path / "fixture.db"
    stage = tmp_path / "out"
    stage.mkdir()
    calls = []
    original = sqlite3.connect
    with closing(original(source)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(f"PRAGMA application_id={snapshot.PUBLIC_ID}")
        db.migrate(conn)
        failure = None

        class Reader(sqlite3.Connection):
            def backup(self, target, *, pages):
                calls.append(pages)
                if failure == "backup":
                    raise readonly_error
                return super().backup(target, pages=pages)

        def connect(path, **kwargs):
            if isinstance(path, str):
                assert path == source.as_uri() + "?mode=ro" and kwargs == {"uri": True}
                if failure == "open":
                    raise readonly_error
                return original(path, **kwargs, factory=Reader)
            return original(path, **kwargs)

        readonly_error = sqlite3.OperationalError("injected readonly failure")
        readonly_error.sqlite_errorcode = sqlite3.SQLITE_READONLY
        monkeypatch.setattr(snapshot.sqlite3, "connect", connect)
        args = (stage, os.getuid(), os.getgid(), time.monotonic(), source)
        assert snapshot.copy_market(*args) == 0
        out = capsys.readouterr()
        assert json.loads(out.out)["newest_bucket_5m_ts"] is None
        assert "quick_check complete" in out.err and "copy fsync complete" in out.err
        assert calls == [-1]
        failure = "backup"
        with pytest.raises(sqlite3.OperationalError):
            snapshot.copy_market(*args)
        failure = "open"
        assert snapshot.copy_market(*args) == 74
    # The source has no WAL once the synthetic writer has closed.
    with pytest.raises(sqlite3.OperationalError):
        snapshot.copy_market(*args)


def test_elapsed_worker_deadline_refuses_to_spawn_another_copy(monkeypatch):
    monkeypatch.setattr(
        snapshot.subprocess, "Popen", lambda *a: pytest.fail("Started expired worker")
    )
    with pytest.raises(TimeoutError):
        snapshot.worker(os.getuid(), os.getgid(), time.monotonic() - snapshot.WORKER_SECONDS)
    with (
        pytest.raises(TimeoutError, match="reached its deadline"),
        snapshot.stop_at(time.monotonic() + 0.02),
    ):
        time.sleep(1)


def test_leftover_symlink_never_names_a_worker_or_removes_its_target(tmp_path):
    keep = tmp_path / "unrelated"
    keep.mkdir()
    stage = tmp_path / (".capture-worker-" + "1" * 32)
    stage.symlink_to(keep, target_is_directory=True)
    with pytest.raises(ValueError, match="Unrecognized"):
        snapshot.recover(stage, time.monotonic(), lambda *a, **k: pytest.fail("Docker"))
    assert stage.is_symlink() and keep.is_dir()
