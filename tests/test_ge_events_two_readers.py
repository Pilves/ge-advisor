"""Two readers of GE Bridge's event log at once, the SSH collector (scripts/fu_bridge.py) and a
browser tab (static/connect.js), against the real ge_events.save.

The plugin appends to events.jsonl and, at a size limit, renames it to an archive and starts a new
one (its EventLog). Each reader fetches the server's cursor, finds where to read (the live file or
the archive the cursor's anchor fits, else the live file from 0), reads whole lines and posts them.
The collector fetches and reads within one run; a browser tab can stall between the two (a
throttled or frozen tab), so it sends the cursor it planned from as `base`. The two differ at an
archive's end: the collector resets the cursor to 0 (the live file), the tab moves to the next
archive, so it cannot skip one when it is more than one archive behind.
"""

import hashlib
import json
import random
from contextlib import closing

import pytest

from ge_advisor import db, ge_events

NOW = 1_794_906_600
T0 = (NOW - 86_400) * 1000
CAP = 300  # bytes per read, so each reader takes several batches (the real cap is 512 KiB)
LIMIT = 900  # the plugin archives events.jsonl at this size (its default is 5 MB)
LIVE = "events.jsonl"


class Plugin:
    """GE Bridge's EventLog: one line per event; a full live file is renamed to an archive whose
    name sorts by time; archives are kept (the plugin keeps six)."""

    def __init__(self, start=T0):
        self.files = {LIVE: b""}
        self.written = []
        self.start = start

    def full(self) -> bool:
        return len(self.files[LIVE]) >= LIMIT

    def append(self):
        if self.full():
            archive = f"events-{len(self.files):04d}.jsonl"  # events-0001.jsonl first
            self.files[archive] = self.files.pop(LIVE)
            self.files[LIVE] = b""
        t = self.start + 1000 * len(self.written)
        self.written.append(t)
        line = {"ts": "x", "t": t, "type": "login", "world": 301, "version": "0.8.4"}
        self.files[LIVE] += json.dumps(line).encode() + b"\n"


def anchor(data: bytes, at: int) -> str:
    return hashlib.sha256(data[max(0, at - 256) : at]).hexdigest() if at > 0 else ""


def find_start(files: dict, cursor: dict) -> tuple[str, int]:
    """The live file or an archive (newest first) the cursor fits, else the live file from 0."""
    if cursor["offset"] > 0:
        for name in [LIVE, *sorted((n for n in files if n != LIVE), reverse=True)]:
            data = files[name]
            if len(data) >= cursor["offset"] and anchor(data, cursor["offset"]) == cursor["anchor"]:
                return name, cursor["offset"]
    return LIVE, 0


def batch(files: dict, name: str, start: int) -> dict:
    data = files[name]
    to = start + data[start : start + CAP].rfind(b"\n") + 1
    lines = data[start:to].split(b"\n")[:-1]
    return {
        "from": start,
        "to": to,
        "anchor": anchor(data, to),
        "eof": name == LIVE and to >= len(data),
        "read_at": NOW * 1000,
        "skipped": 0,
        "events": [{"t": json.loads(line)["t"], "type": "login"} for line in lines],
    }


def collector_read(files: dict, cursor: dict) -> dict:
    """fu_bridge's Find-Start and Read-Batch: an archive read to its end resets to 0."""
    name, start = find_start(files, cursor)
    out = batch(files, name, start)
    if name != LIVE and start + CAP >= len(files[name]):
        out |= {"to": 0, "anchor": ""}
    return out


def tab_read(files: dict, cursor: dict) -> dict:
    """connect.js: at an archive's end, the next archive by name, else the live file, from 0."""
    name, start = find_start(files, cursor)
    if name != LIVE and start == len(files[name]):
        later = sorted(n for n in files if n != LIVE and n > name)
        name, start = (later[0] if later else LIVE), 0
    return batch(files, name, start)


@pytest.fixture
def conn(tmp_path):
    with closing(db.connect(tmp_path / "two.db")) as connection:
        db.migrate(connection)
        yield connection


def stored(conn) -> list[int]:
    return [row[0] for row in conn.execute("SELECT t_ms FROM ge_bridge_events ORDER BY t_ms")]


def catch_up(conn, plugin, read=tab_read):
    """One reader alone until it has read everything."""
    for _ in range(200):
        cursor = ge_events.cursor(conn)
        out = read(plugin.files, cursor)
        ge_events.save(conn, out | ({"base": cursor} if read is tab_read else {}), NOW)
        if out["eof"]:
            return
    raise AssertionError("the reader never reached the end of the log")


def stalled_tab(conn, plugin, *, base: bool):
    """The tab fetches the cursor at the start of the live file and stalls; the collector reads
    the first lines; the log fills and is archived; the tab reads the new live file from 0."""
    for _ in range(3):
        plugin.append()
    planned = ge_events.cursor(conn)
    assert planned == {"offset": 0, "anchor": ""}
    ge_events.save(conn, collector_read(plugin.files, ge_events.cursor(conn)), NOW)
    while len(plugin.files) < 2:
        plugin.append()
    late = tab_read(plugin.files, planned)
    assert late["from"] == 0 and late["events"]
    ge_events.save(conn, late | ({"base": planned} if base else {}), NOW)
    catch_up(conn, plugin)


def test_without_base_a_stalled_read_from_the_start_skips_an_archived_tail(conn):
    plugin = Plugin()
    stalled_tab(conn, plugin, base=False)
    missing = set(plugin.written) - set(stored(conn))
    # The archive's lines after the collector's batch: the cursor jumped to the new live file.
    archived = [json.loads(line)["t"] for line in plugin.files["events-0001.jsonl"].splitlines()]
    assert sorted(missing) == archived[3:]


def test_with_base_the_stalled_read_stores_its_lines_but_cannot_move_the_cursor(conn):
    plugin = Plugin()
    stalled_tab(conn, plugin, base=True)
    assert stored(conn) == plugin.written


@pytest.mark.parametrize("read", [collector_read, tab_read], ids=["collector", "tab"])
def test_a_reader_two_archives_behind(conn, read):
    plugin = Plugin()
    plugin.append()
    catch_up(conn, plugin, read)
    while len(plugin.files) < 3:  # two archives since: days of trading with no reader running
        plugin.append()
    catch_up(conn, plugin, read)
    missing = set(plugin.written) - set(stored(conn))
    if read is collector_read:
        # Done with the first archive, it resets to the live file: the second is never read.
        assert len(missing) == len(plugin.files["events-0002.jsonl"].splitlines())
    else:
        assert not missing


def caught_up(conn, plugin) -> bool:
    """A reader has read some of the live file: no archive holds unread lines."""
    cursor = ge_events.cursor(conn)
    return cursor["offset"] > 0 and find_start(plugin.files, cursor) == (LIVE, cursor["offset"])


@pytest.mark.parametrize("seed", range(40))
def test_any_interleaving_of_the_two_readers_stores_every_line_once(conn, seed):
    """The tab: fetch, (anything), read, (anything), post with base. The collector: fetch and
    read in one run, (anything), post without base, as scripts/fu_bridge.py does today. The log
    is archived only once a reader has read into it, so neither reader is ever a whole archive
    behind, which the collector cannot recover from (see above)."""
    rng = random.Random(seed)
    plugin = Plugin()
    tab = {"cursor": None, "batch": None}
    timer = None
    archived = 0
    for _ in range(150):
        step = rng.choice(["write", "write", "tab", "timer"])
        if step == "write":
            if not plugin.full() or caught_up(conn, plugin):
                archived += plugin.full()
                plugin.append()
        elif step == "tab":
            if tab["cursor"] is None:
                tab["cursor"] = ge_events.cursor(conn)
            elif tab["batch"] is None:
                tab["batch"] = tab_read(plugin.files, tab["cursor"])
            else:
                ge_events.save(conn, tab["batch"] | {"base": tab["cursor"]}, NOW)
                tab = {"cursor": None, "batch": None}
        elif timer is None:
            timer = collector_read(plugin.files, ge_events.cursor(conn))
        else:
            ge_events.save(conn, timer, NOW)
            timer = None
    catch_up(conn, plugin)
    assert stored(conn) == plugin.written  # each line once, none lost
    assert archived >= 2


def test_base_is_checked(conn):
    plugin = Plugin()
    plugin.append()
    out = tab_read(plugin.files, ge_events.cursor(conn))
    for bad in (
        {"offset": 0},
        {"offset": 0, "anchor": "ab" * 32},  # offset 0 has no anchor
        {"offset": 5, "anchor": ""},
        {"offset": -1, "anchor": ""},
        {"offset": 5, "anchor": "ab" * 32},  # a read starts at its base or at 0
        "0",
        {"offset": 0, "anchor": "", "stream": False},
        {"offset": False, "anchor": ""},
    ):
        with pytest.raises(ValueError):
            ge_events.save(conn, out | {"from": 3, "base": bad}, NOW)
    assert stored(conn) == []
    result = ge_events.save(conn, out | {"base": {"offset": 0, "anchor": ""}}, NOW)
    assert result["offset"] == out["to"] and stored(conn) == plugin.written


# --- two PCs, each with its own log and its own browser (named readers) ----------------------

PC, LAPTOP = "a" * 32, "b" * 32


def allowance_floor(conn):
    row = conn.execute(
        "SELECT value_json FROM settings WHERE key = ?", ("ge_allowance.cursor",)
    ).fetchone()
    return json.loads(row[0])["floor"]


def session(conn, plugin, reader, lines, read_s) -> list[int]:
    """The game is played on this PC (lines appended), then its tab reads until it is caught up.
    The start offset of each batch it posted."""
    for _ in range(lines):
        plugin.append()
    starts = []
    for _ in range(200):
        cursor = ge_events.cursor(conn, reader)
        out = tab_read(plugin.files, cursor) | {"read_at": read_s * 1000}
        starts.append(out["from"])
        ge_events.save(conn, out | {"base": cursor}, NOW, reader=reader)
        if out["eof"]:
            return starts
    raise AssertionError("the reader never reached the end of the log")


def test_moving_between_pcs_continues_each_log_where_it_stopped(conn):
    pc, laptop = Plugin(), Plugin(start=T0 + 10_000_000)
    session(conn, pc, PC, 4, NOW - 3000)
    pc_end = ge_events.cursor(conn, PC)
    # The laptop's first read: nothing the server holds fits its log, so it reads from 0.
    assert session(conn, laptop, LAPTOP, 3, NOW - 2000)[0] == 0
    first_read = allowance_floor(conn)
    assert first_read == NOW - 2000  # a log the server never saw: history is complete only now
    # Back on the PC: its own position is untouched by the laptop and still fits.
    assert ge_events.cursor(conn, PC) == pc_end
    assert session(conn, pc, PC, 2, NOW - 1000)[0] == pc_end["offset"]
    assert allowance_floor(conn) == first_read  # not a break in the history
    laptop_end = ge_events.cursor(conn, LAPTOP)
    assert session(conn, laptop, LAPTOP, 2, NOW - 500)[0] == laptop_end["offset"]
    assert stored(conn) == sorted(pc.written + laptop.written)
    # The SSH collector's position (the cursor row) was never touched by either tab.
    assert ge_events.cursor(conn) == {"offset": 0, "anchor": ""}
    assert conn.execute("SELECT covered_to FROM ge_bridge_event_cursor").fetchone()[0] == NOW - 500


def test_both_tabs_open_do_not_take_turns_rereading(conn):
    """The idle PC's tab posts its minute heartbeat while the laptop is played."""
    pc, laptop = Plugin(), Plugin(start=T0 + 10_000_000)
    session(conn, pc, PC, 3, NOW - 3000)
    session(conn, laptop, LAPTOP, 3, NOW - 2000)
    for minute in range(3):
        assert session(conn, pc, PC, 0, NOW - 1000 + minute)[0] > 0
        assert session(conn, laptop, LAPTOP, 1, NOW - 1000 + minute)[0] > 0
    assert stored(conn) == sorted(pc.written + laptop.written)


def test_a_new_browser_takes_over_a_position_that_fits_its_files(conn):
    plugin = Plugin()
    plugin.append()
    catch_up(conn, plugin)  # a browser from before reader names: the cursor row
    shared = ge_events.cursor(conn)
    assert ge_events.cursor(conn, PC) == shared
    assert session(conn, plugin, PC, 2, NOW - 100)[0] == shared["offset"]
    assert stored(conn) == plugin.written


def test_a_stale_read_cannot_move_a_readers_position(conn):
    plugin = Plugin()
    session(conn, plugin, PC, 2, NOW - 100)
    planned = ge_events.cursor(conn, PC)
    late = tab_read(plugin.files, planned)  # nothing new: an empty read at the end
    session(conn, plugin, PC, 2, NOW - 50)
    moved = ge_events.cursor(conn, PC)
    result = ge_events.save(conn, late | {"base": planned}, NOW, reader=PC)
    assert ge_events.cursor(conn, PC) == moved != planned
    assert (result["offset"], result["anchor"]) == (moved["offset"], moved["anchor"])


def test_reader_names_are_checked_and_only_the_newest_are_kept(conn):
    plugin = Plugin()
    plugin.append()
    out = tab_read(plugin.files, ge_events.cursor(conn))
    for bad in ("", "A" * 32, "a" * 31, "a" * 33, 5):
        with pytest.raises(ValueError):
            ge_events.cursor(conn, bad)
        with pytest.raises(ValueError):
            ge_events.save(conn, out | {"base": {"offset": 0, "anchor": ""}}, NOW, reader=bad)
    names = [f"{n:032x}" for n in range(ge_events.MAX_READERS + 2)]
    for n, name in enumerate(names):
        session(conn, plugin, name, 1, NOW - 100 + n)
    kept = json.loads(
        conn.execute(
            "SELECT value_json FROM settings WHERE key = ?", (ge_events.READERS_KEY,)
        ).fetchone()[0]
    )
    assert sorted(kept) == names[2:]
