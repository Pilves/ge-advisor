"""The collector's Python side: the event cursor it embeds, where each part of a run is sent, how
the timer stands by while the follow stream is up, and the follow stream's sessions (parsing,
cursor checks, reconnects) against fake processes. The archive test runs the real PowerShell
functions on synthetic files when a local interpreter is available. Nothing runs SSH."""

import base64
import hashlib
import importlib.util
import io
import json
import shutil
import subprocess
import urllib.error
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "fu_bridge", Path(__file__).parents[1] / "scripts" / "fu_bridge.py"
)
fu_bridge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fu_bridge)
BASE = "http://127.0.0.1:8710/integration"
ANCHOR = "ab" * 32


class Response(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def http(monkeypatch):
    """Records requests; `answers` maps URL to a JSON body or an exception to raise."""
    sent, answers = [], {}

    def urlopen(req, timeout):
        sent.append((req.get_method(), req.full_url, req.data and json.loads(req.data)))
        answer = answers.get(req.full_url, {"ok": True})
        if isinstance(answer, Exception):
            raise answer
        return Response(json.dumps(answer).encode())

    monkeypatch.setattr(fu_bridge.urllib.request, "urlopen", urlopen)
    return sent, answers


def run_collector(monkeypatch, output: dict, *, minute: int = 0) -> list[str]:
    scripts = []

    def ssh(args, **kwargs):
        scripts.append(base64.b64decode(args[-1]).decode("utf-16le"))
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(output).encode())

    monkeypatch.setattr(fu_bridge.subprocess, "run", ssh)
    monkeypatch.setattr(fu_bridge.time, "time", lambda: minute * 60 + 7)
    fu_bridge.main()
    return scripts


def posts(sent: list) -> list[str]:
    return [url.removeprefix(BASE) for method, url, _ in sent if method == "POST"]


@pytest.mark.parametrize(
    "answer,expected",
    [
        ({"offset": 1234, "anchor": ANCHOR}, (1234, ANCHOR)),
        ({"offset": 0, "anchor": ""}, (0, "")),
        ({"offset": 5, "anchor": "'; Remove-Item x; '"}, None),
        ({"offset": "5", "anchor": ""}, None),
        ({"offset": -1, "anchor": ""}, None),
        ({"offset": 100, "anchor": ""}, None),
        ({"offset": 0, "anchor": ANCHOR}, None),
        ({"offset": 100, "anchor": None}, None),
        (OSError("server down"), None),
    ],
)
def test_the_event_cursor_is_embedded_only_when_valid(http, answer, expected):
    _, answers = http
    answers[BASE + "/ge-bridge-events/cursor"] = answer
    assert fu_bridge.read_cursor(BASE + "/ge-bridge-events/cursor")[0] == expected


def test_the_script_reads_events_only_with_a_cursor():
    assert "$evOffset = $null\n" in fu_bridge.script(None)
    script = fu_bridge.script((1234, ANCHOR))
    assert "$evOffset = 1234\n" in script and f"$evAnchor = '{ANCHOR}'" in script
    assert "__EVENTS_" not in script
    # Sent without indentation or comments, well inside Windows' command-line limit.
    lines = script.splitlines()
    assert all(line and line == line.strip() and not line.startswith("#") for line in lines)
    assert len(base64.b64encode(script.encode("utf-16le"))) < 30_000


def test_events_go_to_their_own_endpoint_and_never_block_the_other_parts(monkeypatch, http, capsys):
    sent, answers = http
    answers[BASE + "/ge-bridge-events/cursor"] = {"offset": 0, "anchor": ""}
    answers[BASE + "/ge-bridge-events"] = OSError("rejected")
    output = {"saved_at": 1, "slots": [], "ge": {"g": 1}, "bank": {"b": 1}}
    output["events"] = {"from": 0, "to": 0, "events": []}
    (script,) = run_collector(monkeypatch, output)
    assert "$evOffset = 0\n" in script
    assert capsys.readouterr().err == "Could not send the GE Bridge event log.\n"
    assert [(method, url.removeprefix(BASE)) for method, url, _ in sent] == [
        ("GET", "/ge-bridge-events/cursor"),
        ("POST", "/flipping-utilities"),
        ("POST", "/ge-bridge-events"),
        ("POST", "/ge-bridge"),
        ("POST", "/bank-memory"),
        ("POST", "/collector"),
    ]
    assert sent[1][2] == {"saved_at": 1, "slots": []}  # the existing payload, unchanged
    # The batch says which cursor it was planned from, so it cannot move a newer one.
    assert sent[2][2]["base"] == {"offset": 0, "anchor": ""}
    # The run still reports itself: the app shows the timer's last read.
    assert sent[-1][2] == {"mode": "timer", "ok": True, "read": True, "error": None, "every": 60}


def test_without_an_event_log_the_run_is_as_before(monkeypatch, http):
    sent, _ = http
    run_collector(monkeypatch, {"saved_at": 1, "slots": [], "ge": {"g": 1}})
    assert posts(sent) == ["/flipping-utilities", "/ge-bridge", "/collector"]


# --- the timer beside the follow stream ---------------------------------------------------------


def test_while_the_stream_is_up_the_timer_stands_by_without_touching_bench(monkeypatch, http):
    sent, answers = http
    answers[BASE + "/ge-bridge-events/cursor"] = {"offset": 9, "anchor": ANCHOR, "stream": True}
    assert run_collector(monkeypatch, {"saved_at": 1, "slots": []}, minute=7) == []
    assert posts(sent) == ["/collector"]
    assert sent[-1][2] == {"mode": "timer", "ok": True, "read": False, "error": None, "every": 60}


def test_while_the_stream_is_up_the_timer_reads_only_fu_and_bank_every_fifth_minute(
    monkeypatch, http
):
    sent, answers = http
    answers[BASE + "/ge-bridge-events/cursor"] = {"offset": 9, "anchor": ANCHOR, "stream": True}
    (script,) = run_collector(
        monkeypatch, {"saved_at": 1, "slots": [], "bank": {"b": 1}}, minute=10
    )
    # Neither GE Bridge's state nor its event log: the stream posts those, and the cursor is its.
    assert "if ($false) {" in script and "$evOffset = $null\n" in script
    assert posts(sent) == ["/flipping-utilities", "/bank-memory", "/collector"]


def test_a_failed_read_is_reported_before_the_timer_fails(monkeypatch, http):
    sent, _ = http

    def unreachable(args, **kwargs):
        raise subprocess.CalledProcessError(255, args)

    monkeypatch.setattr(fu_bridge.subprocess, "run", unreachable)
    with pytest.raises(subprocess.CalledProcessError):
        fu_bridge.main()
    assert sent[-1][2]["error"] == "bench unreachable" and sent[-1][2]["ok"] is False


# --- the follow stream --------------------------------------------------------------------------


def line(kind: str, body) -> bytes:
    return json.dumps({"kind": kind, "body": body}).encode() + b"\n"


def batch(frm: int, to: int, events=()) -> dict:
    return {
        "from": frm,
        "to": to,
        "anchor": ANCHOR,
        "eof": True,
        "read_at": 1,
        "skipped": 0,
        "events": list(events),
    }


class App:
    """The app as the session sees it: a cursor that moves only with a batch planned from it
    (ge_events.save with `base`)."""

    def __init__(self, offset: int = 0):
        self.offset, self.anchor, self.sent = offset, ANCHOR if offset else "", []

    def send(self, path: str, body: dict) -> dict:
        self.sent.append((path, dict(body)))
        if isinstance(self.fail, Exception):
            raise self.fail
        if path == "/ge-bridge-events":
            if body["base"] == {"offset": self.offset, "anchor": self.anchor} and not (
                body["from"] == body["to"] == 0
            ):
                self.offset, self.anchor = body["to"], body["anchor"]
            return {"ok": True, "offset": self.offset, "anchor": self.anchor}
        return {"ok": True}

    fail = None


def session(app: App, cursor=None) -> tuple:
    beats = []
    cursor = cursor or (app.offset, app.anchor)
    return fu_bridge.Session(app.send, lambda: beats.append(1), cursor), beats


def test_a_session_posts_each_message_where_it_belongs():
    app = App(offset=100)
    s, beats = session(app)
    assert s.handle(line("events", batch(100, 180, [{"t": 1, "type": "login"}]))) is None
    assert s.handle(line("ge", {"saved_at": 5})) is None
    assert s.handle(line("events", batch(180, 180))) is None  # a heartbeat batch, empty
    assert s.handle(line("beat", 1)) is None
    assert [path for path, _ in app.sent] == [
        "/ge-bridge-events",
        "/ge-bridge",
        "/ge-bridge-events",
    ]
    assert app.offset == 180 and beats == [1]
    # Each batch is planned from where the last one left the cursor.
    bases = [body["base"]["offset"] for path, body in app.sent if path == "/ge-bridge-events"]
    assert bases == [100, 180]


def test_a_session_ends_when_the_cursor_moved_elsewhere():
    # Another reader (the timer, a browser on the PC) stored a longer read meanwhile: this batch
    # was planned from an older cursor, so the app keeps its own and the session re-reads it.
    app = App(offset=300)
    s, _ = session(app, cursor=(100, ANCHOR))
    assert s.handle(line("events", batch(100, 180))) == "cursor moved"
    assert app.offset == 300


def test_an_empty_successor_keeps_the_archive_cursor_in_follow_and_timer(monkeypatch, http):
    empty = batch(0, 0) | {"anchor": ""}
    app = App(offset=180)
    s, _ = session(app, cursor=(180, ANCHOR))
    assert s.handle(line("events", empty)) is None
    assert s.cursor == (180, ANCHOR)
    assert app.sent[-1][1]["eof"] is True

    sent, answers = http
    answers[BASE + "/ge-bridge-events/cursor"] = {"offset": 180, "anchor": ANCHOR}
    run_collector(monkeypatch, {"saved_at": 1, "slots": [], "events": empty})
    uploaded = next(data for _, url, data in sent if url == BASE + "/ge-bridge-events")
    assert uploaded == app.sent[-1][1]
    assert (uploaded["from"], uploaded["to"], uploaded["anchor"]) == (0, 0, "")
    assert uploaded["base"] == {"offset": 180, "anchor": ANCHOR}


def test_a_session_restarts_on_a_different_log_at_the_same_offset():
    app = App(offset=180)
    app.anchor = "cd" * 32
    s, _ = session(app, cursor=(100, ANCHOR))
    # Both files have 180 bytes. Only the returned anchor can identify the winning file.
    assert s.handle(line("events", batch(100, 180))) == fu_bridge.MOVED
    assert s.cursor == (100, ANCHOR)
    assert (app.offset, app.anchor) == (180, "cd" * 32)


def test_a_session_ends_when_the_app_cannot_take_events_and_shrugs_off_refused_snapshots():
    app = App()
    s, _ = session(app)
    app.fail = urllib.error.HTTPError("u", 422, "older", {}, None)
    assert s.handle(line("ge", {"saved_at": 5})) is None
    app.fail = urllib.error.HTTPError("u", 503, "temporarily unavailable", {}, None)
    assert s.handle(line("ge", {"saved_at": 5})) == "app unreachable"
    app.fail = OSError("connection refused")
    assert s.handle(line("ge", {"saved_at": 6})) == "app unreachable"
    assert s.handle(line("events", batch(0, 10))) == "app did not take the event log"


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        (b"not json\n", "unreadable output"),
        (line("resync", "replaced"), "event log replaced"),
        (line("resync", "account"), "account folder changed"),
        (line("resync", "C:\\Users\\someone\\path"), "resync"),
        (line("error", "missing"), "no GE Bridge folder"),
        (line("error", "session"), "no SSH session found on bench"),
        (line("error", "anything else"), "error on bench"),
        (line("resync", ["not", "text"]), "resync"),
        (line("error", {"not": "text"}), "error"),
    ],
)
def test_a_session_ends_on_the_pcs_word_with_fixed_reasons_only(message, reason):
    # Reasons are logged and shown: never text from the PC, which could name a path.
    s, _ = session(App())
    assert s.handle(message) == reason


class FakeProc:
    """An SSH process: its output lines, then its exit code; or silence until terminated."""

    def __init__(self, lines=(), code=0, hang=False):
        self.stdout = HangingStream(lines) if hang else io.BytesIO(b"".join(lines))
        self.code, self.returncode, self.terminated = code, None, False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = self.code
        return self.code

    def terminate(self):
        self.terminated = True
        self.stdout.close()
        self.returncode = -15

    kill = terminate


class HangingStream:
    def __init__(self, lines):
        import threading

        self.lines, self.closed = list(lines), threading.Event()

    def __iter__(self):
        yield from self.lines
        self.closed.wait(5)

    def close(self):
        self.closed.set()


def test_run_session_reads_to_the_end_and_names_an_unreachable_bench():
    s, _ = session(App())
    assert fu_bridge.run_session(FakeProc([line("beat", 1)], code=255), s, 5) == "bench unreachable"
    assert fu_bridge.run_session(FakeProc([], code=1), s, 5) == "session ended"


def test_run_session_kills_a_silent_session():
    s, _ = session(App())
    proc = FakeProc([line("beat", 1)], hang=True)
    assert fu_bridge.run_session(proc, s, 0.2) == "silent for 0 s"
    assert proc.terminated


def test_run_session_stops_the_process_when_the_session_ends_early():
    proc = FakeProc([line("resync", "replaced"), line("beat", 1)], hang=True)
    s, beats = session(App())
    assert fu_bridge.run_session(proc, s, 5) == "event log replaced"
    assert proc.terminated and beats == []


def follow_with(monkeypatch, http, procs: list, cursors: list, moved=None):
    """Run follow() over `procs` (one per session) with `cursors` as the app's answers; return
    the sleeps, the spawned scripts and the log."""
    sent, answers = http
    sleeps, scripts, logged = [], [], []
    cursor_answers = iter(cursors)

    def urlopen(req, timeout):
        if req.full_url.endswith("/cursor"):
            answer = next(cursor_answers)
            if isinstance(answer, Exception):
                raise answer
            return Response(json.dumps(answer).encode())
        sent.append((req.get_method(), req.full_url, req.data and json.loads(req.data)))
        body = json.loads(req.data)
        if req.full_url.endswith("/ge-bridge-events"):
            # `moved`: batch end -> where another reader had already taken the cursor.
            offset = (moved or {}).get(body["to"], body["to"])
            return Response(
                json.dumps({"ok": True, "offset": offset, "anchor": body["anchor"]}).encode()
            )
        return Response(b'{"ok": true}')

    monkeypatch.setattr(fu_bridge.urllib.request, "urlopen", urlopen)
    spawned = iter(procs)

    def spawn(args, **kwargs):
        scripts.append(base64.b64decode(args[-1]).decode("utf-16le"))
        assert "ServerAliveInterval=10" in args
        return next(spawned)

    clock = iter(range(0, 10_000, 100))  # each session lasts 100 s unless a test says otherwise
    fu_bridge.follow(
        "bench",
        BASE,
        spawn=spawn,
        sleep=sleeps.append,
        clock=lambda: next(clock),
        wall=lambda: 1_795_000_000,
        log=logged.append,
        sessions=len(cursors),
    )
    return sleeps, scripts, logged, sent


def test_follow_reconnects_from_the_apps_cursor_and_reports_up_and_down(monkeypatch, http):
    procs = [
        FakeProc([line("events", batch(40, 90)), line("beat", 1)], code=255),
        FakeProc([line("beat", 1)], code=255),
    ]
    cursors = [{"offset": 40, "anchor": ANCHOR}, {"offset": 90, "anchor": ANCHOR}]
    sleeps, scripts, logged, sent = follow_with(monkeypatch, http, procs, cursors)
    # Each session starts where the app's cursor is, never where the last one stopped.
    assert "$evOffset = 40\n" in scripts[0] and "$evOffset = 90\n" in scripts[1]
    reports = [body for _, url, body in sent if url.endswith("/collector")]
    assert [(r["ok"], r["error"]) for r in reports] == [
        (True, None),
        (False, "bench unreachable"),
        (True, None),
        (False, "bench unreachable"),
    ]
    assert reports[0]["since"] == 1_795_000_000 and reports[0]["every"] == fu_bridge.BEAT_S
    # Sessions that lasted keep the backoff short; the log says each change once.
    assert sleeps == [2, 2]
    assert logged == [
        "GE Bridge stream connected.",
        "GE Bridge stream down: bench unreachable.",
        "GE Bridge stream connected.",
        "GE Bridge stream down: bench unreachable.",
    ]


def test_another_reader_moving_the_cursor_is_a_resync_not_an_outage(monkeypatch, http):
    procs = [
        FakeProc([line("beat", 1), line("events", batch(40, 90))], hang=True),
        FakeProc([line("beat", 1), line("resync", "replaced")], hang=True),
        FakeProc([line("beat", 1)], code=255),
    ]
    cursors = [
        {"offset": 40, "anchor": ANCHOR},
        {"offset": 120, "anchor": ANCHOR},
        {"offset": 0, "anchor": ""},
    ]
    sleeps, scripts, logged, sent = follow_with(monkeypatch, http, procs, cursors, {90: 120})
    assert "$evOffset = 120\n" in scripts[1]  # re-read from where the other reader left it
    reports = [(body["ok"], body["error"]) for _, url, body in sent if url.endswith("/collector")]
    # Up throughout; only the real outage at the end is reported down.
    assert reports == [(True, None), (True, None), (True, None), (False, "bench unreachable")]
    assert sleeps == [2, 2, 2]
    assert logged == [
        "GE Bridge stream connected.",
        "GE Bridge stream resynced: cursor moved.",
        "GE Bridge stream connected.",
        "GE Bridge stream resynced: event log replaced.",
        "GE Bridge stream connected.",
        "GE Bridge stream down: bench unreachable.",
    ]


def test_resyncs_in_quick_succession_report_the_stream_down(monkeypatch, http):
    procs = [
        FakeProc([line("beat", 1), line("resync", "replaced")], hang=True),
        FakeProc([line("beat", 1), line("resync", "replaced")], hang=True),
    ]
    cursors = [{"offset": 40, "anchor": ANCHOR}] * 2
    monkeypatch.setattr(fu_bridge, "HEALTHY_S", 10**9)  # every session ends early
    sleeps, _, logged, sent = follow_with(monkeypatch, http, procs, cursors)
    reports = [(body["ok"], body["error"]) for _, url, body in sent if url.endswith("/collector")]
    assert reports == [(True, None), (True, None), (False, "event log replaced")]
    assert sleeps == [2, 5]
    assert logged[-1] == "GE Bridge stream down: event log replaced."


def test_follow_backs_off_while_bench_or_the_app_stays_away(monkeypatch, http):
    procs = [FakeProc([], code=255) for _ in range(6)]
    cursors = (
        [{"offset": 0, "anchor": ""}] * 3 + [OSError("down")] + [{"offset": 0, "anchor": ""}] * 3
    )
    monkeypatch.setattr(fu_bridge, "HEALTHY_S", 10**9)
    sleeps, scripts, logged, _ = follow_with(monkeypatch, http, procs, cursors)
    assert sleeps == [2, 5, 10, 30, 60, 60, 60]
    assert len(scripts) == 6  # no SSH while the app has no cursor to give
    assert logged == [
        "GE Bridge stream down: bench unreachable.",
        "GE Bridge stream down: app unreachable.",
        "GE Bridge stream down: bench unreachable.",
    ]


def test_the_follow_script_carries_the_cursor_and_heartbeat_and_fits_a_command_line():
    text = fu_bridge.follow_script((1234, ANCHOR))
    assert "$evOffset = 1234\n" in text and f"$evAnchor = '{ANCHOR}'" in text
    assert f"$beatMs = {fu_bridge.BEAT_S * 1000}\n" in text and "__" not in text
    # It never reads the account file, and never prints anything but its messages.
    assert "account.json" not in text and "Write-Host" not in text
    assert len(base64.b64encode(text.encode("utf-16le"))) < 30_000


@pytest.mark.skipif(
    not (shutil.which("pwsh") or shutil.which("powershell")),
    reason="temporary-file archive regression requires a local PowerShell interpreter",
)
def test_powershell_reads_the_matched_archive_then_later_archives_and_rechecks_the_open_file(
    tmp_path,
):
    # Three real synthetic archives with an empty archive in the middle, then the live file.
    archive = tmp_path / "events-20261119T000000.jsonl"
    line = b'{"t":1795080000000,"type":"login"}\n'
    archive.write_bytes(line * 2)
    (tmp_path / "events-20261119T010000.jsonl").write_bytes(b"")
    (tmp_path / "events-20261119T020000.jsonl").write_bytes(line.replace(b"login", b"start"))
    (tmp_path / "events.jsonl").write_bytes(line.replace(b"login", b"logout"))
    # Replace the selected live file after planning. The replacement is at least as long, and
    # the read must decline to advance the old byte offset into it.
    exercise = r"""
$live = Get-Item -LiteralPath 'events.jsonl'
$first = Get-Item -LiteralPath 'events-20261119T000000.jsonl'
$offset = __OFFSET__
$fs = Open-Shared $first.FullName
try { $a = Get-Anchor $fs $offset } finally { $fs.Dispose() }
$src, $start, $after = Find-Start $live $offset $a
$tail = Read-Batch $src $start $false $a $after
$next, $zero, $after = Find-Start $live $tail.to $tail.anchor
$mid = Read-Batch $next $zero $false '' $after
$last, $zero, $after = Find-Start $live $mid.to $mid.anchor
# Rotate after selecting the current live file as the next file, but before opening it at zero.
$newArchive = Join-Path $live.DirectoryName 'events-20261119T030000.jsonl'
[IO.File]::Move($live.FullName, $newArchive)
[IO.File]::WriteAllText($live.FullName, '{"t":1795080000001,"type":"login"}' + "`n")
$wrongSuccessor = Read-Batch $last $zero $true '' $after
$next, $zero, $after = Find-Start $live $mid.to $mid.anchor
$rotated = Read-Batch $next $zero $false '' $after
$last, $zero, $after = Find-Start $live $rotated.to $rotated.anchor
$end = Read-Batch $last $zero $true '' $after
$src, $start, $after = Find-Start $live $end.to $end.anchor
[IO.File]::WriteAllText($live.FullName, ('x' * ($end.to + 7)))
$replaced = Read-Batch $src $start $true $end.anchor $after
[ordered]@{ remaining = @($tail.events).Count; following = $mid.events[0].type;
    intermediate = $rotated.events[0].type; superseded = ($null -eq $wrongSuccessor);
    live = $end.events[0].type; eof = $end.eof; declined = ($null -eq $replaced) } | ConvertTo-Json
"""
    program = (
        "$ErrorActionPreference = 'Stop'\n$env:USERPROFILE = (Get-Location).Path\n"
        + fu_bridge.GE_FUNCTIONS
        + fu_bridge.LOG_FUNCTIONS
        + exercise.replace("__OFFSET__", str(len(line)))
    )
    interpreter = shutil.which("pwsh") or shutil.which("powershell")
    encoded = base64.b64encode(program.encode("utf-16le")).decode("ascii")
    result = subprocess.run(
        [interpreter, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert json.loads(result.stdout) == {
        "remaining": 1,
        "following": "start",
        "intermediate": "logout",
        "superseded": True,
        "live": "login",
        "eof": True,
        "declined": True,
    }


@pytest.mark.skipif(
    not (shutil.which("pwsh") or shutil.which("powershell")),
    reason="temporary-file follow regression requires a local PowerShell interpreter",
)
def test_follow_posts_current_state_while_replaying_an_archive(tmp_path):
    account = tmp_path / ".runelite" / "plugin-data" / "ge-bridge" / "1234"
    account.mkdir(parents=True)
    state = {"schema": 1, "timestamp": 100_000, "grandExchange": {"offers": {}}}
    (account / "state.json").write_text(json.dumps(state))
    first = b'{"t":1,"type":"login"}\n'
    archive = account / "events-20261119T000000.jsonl"
    # Records larger than half a batch force separate, ordered posts.
    record = {"type": "start", "padding": "x" * (524288 // 2)}
    archive.write_bytes(
        first + b"".join(json.dumps(record | {"t": t}).encode() + b"\n" for t in (2, 3))
    )
    (account / "events.jsonl").write_bytes(b'{"t":4,"type":"logout"}\n')

    cursor = len(first), hashlib.sha256(first).hexdigest()
    program = fu_bridge.follow_script(cursor)
    # Stub the Windows sshd process tree. On the first archive post, model a RuneLite save;
    # stop at live EOF. All file selection, snapshot detection and batching use the real loop.
    environment = r"""
$env:USERPROFILE = (Get-Location).Path
function Get-CimInstance { @{ParentProcessId = 42} }
function Get-Process { @{ProcessName = 'sshd'} }
"""
    # Insert the deterministic file write *after* Emit wrote its line to stdout.
    flushed = "[Console]::Out.Flush() } catch { exit 4 }"
    assert program.count(flushed) == 1
    exercise = r"""
if ($kind -eq 'events') {
    if ($body.eof) { exit 0 }
    if (-not $script:changed) {
        $script:changed = $true
        [IO.File]::WriteAllText($statePath, '__SAVED__')
    }
}
"""
    exercise = exercise.replace("__SAVED__", json.dumps(state | {"timestamp": 110_000}, indent=1))
    program = environment + program.replace(flushed, flushed + exercise)
    path = tmp_path / "follow.ps1"
    path.write_text(program)
    interpreter = shutil.which("pwsh") or shutil.which("powershell")
    result = subprocess.run(
        [interpreter, "-NoProfile", "-NonInteractive", "-File", str(path)],
        cwd=tmp_path,
        capture_output=True,
        check=True,
        timeout=30,
    )
    messages = []
    for line in result.stdout.splitlines():
        message = json.loads(line)
        kind, body = message["kind"], message["body"]
        if kind == "ge":
            messages.append((kind, body["saved_at"]))
        elif kind == "events":
            messages.append((kind, [e["t"] for e in body["events"]]))
    assert messages == [("ge", 100), ("events", [2]), ("ge", 110), ("events", [3]), ("events", [4])]


def test_native_public_collector_pins_https_account_and_rejects_redirects(tmp_path, monkeypatch):
    from ge_advisor.accounts import Registry

    folder = "9223372036854775807"
    digest = fu_bridge.hashlib.sha256(("ge-advisor/account/v1\0" + folder).encode()).hexdigest()
    registry = Registry(tmp_path / "reg.db", provision=lambda store: None)
    registry.initialize()
    device, _ = registry.connect(digest)
    token = registry.issue(device, "collector")
    config = tmp_path / "config.json"
    profile = {"origin": "https://game.test", "token": token, "folder": folder}
    config.write_text(json.dumps(profile))
    config.chmod(0o600)
    public = fu_bridge.PublicCollector(config)
    seen = []

    def opened(req, timeout):
        assert req.get_header("User-agent") == "GE-Advisor-Collector/1.0"
        assert registry.collector(req.get_header("Authorization")[7:]) == registry.device(device)
        assert registry.matches(registry.device(device), req.get_header("X-ge-folder"))
        assert folder not in req.full_url and folder.encode() not in (req.data or b"")
        seen.append(req.full_url)
        return Response(json.dumps({"offset": 0, "anchor": ""}).encode())

    monkeypatch.setattr(public.opener, "open", opened)
    assert fu_bridge.read_cursor(public.base + "/ge-bridge-events/cursor", public)[0] == (0, "")
    fu_bridge.post(public.base + "/ge-bridge", {"inventory_cash": 40}, public)
    fu_bridge.report(public.base, "stream", ok=True, read=True, public=public)
    assert len(seen) == 3
    assert "$selectedGeAccount = '" + folder + "'" in fu_bridge.follow_script(
        (0, ""), public.folder
    )
    for endpoint in (
        "https://elsewhere.test/integration/ge-bridge",
        "http://game.test/integration/ge-bridge",
        public.base + "/bank-memory",
        public.base + "/../settings",
    ):
        with pytest.raises(ValueError):
            fu_bridge.post(endpoint, {}, public)
    assert len(seen) == 3
    deny = next(h for h in public.opener.handlers if isinstance(h, fu_bridge._RejectRedirect))
    for status in (301, 302, 303, 307, 308):
        assert deny.redirect_request(None, None, status, "", {}, "https://elsewhere.test/") is None
    monkeypatch.setenv("FU_PUBLIC_CONFIG", str(config))
    with pytest.raises(ValueError, match="--follow"):
        fu_bridge.main()
    config.chmod(0o640)
    with pytest.raises(ValueError):
        fu_bridge.PublicCollector(config)
    config.chmod(0o600)
    for invalid in (
        {"origin": "http://game.test"},
        {"origin": "https://foo:bar@game.test"},
        {"folder": "01"},
        {"folder": "-1"},
        {"folder": "9223372036854775808"},
        {"token": "bad"},
    ):
        config.write_text(json.dumps(profile | invalid))
        with pytest.raises(ValueError):
            fu_bridge.PublicCollector(config)
