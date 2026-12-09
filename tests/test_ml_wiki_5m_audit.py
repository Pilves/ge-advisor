import json
import sqlite3
import sys
from contextlib import closing

import pytest

from ml import wiki_5m_audit as a


@pytest.fixture
def store(tmp_path, monkeypatch):
    # Keep real time windows and source contract. Limit the fixture to four consecutive starts.
    monkeypatch.setattr(a, "END", a.FIRST + 4 * a.PERIOD)
    monkeypatch.setattr(a, "TOTAL", 4)
    with closing(sqlite3.connect(tmp_path / "requests.db")) as con, con:
        con.executescript("""
            CREATE TABLE attempts(id integer primary key,ts,started_ms,received_ms,
                                  http_status,outcome,n_items);
            CREATE TABLE progress(id,next_ts,not_before_ms,start_ts,end_ts);
        """)
        clock = a.FIRST_ACQUISITION_MS
        rows = []
        for seq, (code, outcome, n) in enumerate(
            [
                (200, "nonempty", 1),
                (200, "empty", 0),
                (404, "unavailable", 0),
                (200, "invalid_WikiAPIError", None),
            ]
        ):
            ts = a.FIRST + seq * a.PERIOD
            if not seq:
                con.execute(
                    "INSERT INTO attempts VALUES(NULL,?,?,?,?,?,?)",
                    (ts, clock, clock + 10, 429, "retry", None),
                )
                clock += 600010
            clock += 4000
            args = (ts, clock, clock + 55, code, outcome, n)
            con.execute("INSERT INTO attempts VALUES(NULL,?,?,?,?,?,?)", args)
            rows.append(args)
        con.execute("INSERT INTO progress VALUES(1,?,?,?,?)", (a.END, clock + 3255, a.FIRST, a.END))
    with closing(sqlite3.connect(tmp_path / "market.db")) as con, con:
        con.executescript("""
            CREATE TABLE poll_state(endpoint,etag);
            CREATE TABLE fetch_log(endpoint,ts,fetched_at,http_status,n_items,revised);
            CREATE TABLE bucket_5m(ts,item_id,avg_high,high_vol,avg_low,low_vol);
        """)
        con.execute("PRAGMA application_id=" + str(0x47454D31))
        con.execute(
            "INSERT INTO poll_state VALUES(?,?)",
            (
                a.MARKER,
                json.dumps(
                    {
                        "source": a.SOURCE,
                        "start": a.FIRST,
                        "end_exclusive": a.END,
                        "step_s": 300,
                    }
                ),
            ),
        )
        for ts, _, when, code, _outcome, n in rows[:3]:
            con.execute(
                "INSERT INTO fetch_log VALUES('5m',?,?,?,?,0)", (ts, (when + 999) // 1000, code, n)
            )
        con.execute("INSERT INTO bucket_5m VALUES(?,12,NULL,0,4,100)", (a.FIRST,))
    return tmp_path


def change(path, sql, args=()):
    with closing(sqlite3.connect(path)) as con, con:
        con.execute(sql, args)


def test_closed_open_window():
    assert a.TOTAL == 11860
    assert a.utc(a.FIRST).startswith("2026-09-30T08:00")
    assert a.utc(a.END - 300).startswith("2026-11-10T12:15")
    assert a.utc(a.END).startswith("2026-11-10T12:20")


def test_terminal_receipts_with_known_gaps(store):
    r = a.audit(store)
    assert r["status"] == "verified_with_gaps"
    assert (r["nonempty"], r["empty"], r["unavailable"], r["malformed"], r["pending"]) == (
        1,
        1,
        1,
        1,
        0,
    )
    assert r["physical_item_rows_verified"]
    assert [gap["kind"] for gap in r["gaps_closed_open"]] == ["empty", "unavailable", "malformed"]
    assert r["outcomes"]["retry"] == 1
    for _ in range(2):
        a.publish(r, store / "coverage.json", store / "handoff.md")
    assert (store / "handoff.md").read_text().count("## Official five-minute") == 1
    assert json.loads((store / "coverage.json").read_text())["status"] == r["status"]


@pytest.mark.parametrize(
    "file,sql,error",
    [
        ("market.db", "UPDATE fetch_log SET fetched_at=ts", "Market receipt disagrees"),
        ("market.db", "UPDATE fetch_log SET revised=1", "Unexpected endpoint or revised receipt"),
        (
            "market.db",
            "INSERT INTO bucket_5m SELECT ts+300,99,1,1,1,1 FROM bucket_5m",
            "Physical item rows disagree",
        ),
        ("market.db", "UPDATE bucket_5m SET high_vol=12", "Invalid stored price"),
        (
            "requests.db",
            "UPDATE attempts SET started_ms=started_ms-150000 WHERE id=2",
            "Request pacing or cooldown",
        ),
        ("requests.db", "UPDATE attempts SET ts=ts+300 WHERE id=2", "Unexpected request order"),
        ("market.db", "UPDATE poll_state SET etag='{}'", "Wrong market archive specification"),
        ("requests.db", "UPDATE progress SET not_before_ms=0", "Persisted next-attempt"),
    ],
)
def test_detects_corrupt_archive_or_request_history(store, file, sql, error):
    change(store / file, sql)
    r = a.audit(store)
    assert r["status"] == "failed"
    assert any(error in violation for violation in r["violations"])


def test_in_progress_allows_market_commit_just_ahead_of_journal(store):
    change(store / "requests.db", "DELETE FROM attempts WHERE id>2")
    change(store / "requests.db", "UPDATE progress SET next_ts=?", (a.FIRST + a.PERIOD,))
    change(store / "market.db", "DELETE FROM fetch_log WHERE ts>?", (a.FIRST + a.PERIOD,))
    r = a.audit(store)
    assert r["status"] == "in_progress"
    assert not r["physical_item_rows_verified"]
    assert (r["nonempty"], r["pending"]) == (1, 3)
    assert r["gaps_closed_open"] == [
        {"kind": "pending", "first": a.FIRST + a.PERIOD, "end_exclusive": a.END}
    ]


def test_read_only_open_does_not_create_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        a.audit(tmp_path)
    assert list(tmp_path.iterdir()) == []


def run_cli(directory, monkeypatch):
    receipt = directory / "coverage.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit",
            "--directory",
            str(directory),
            "--receipt",
            str(receipt),
            "--handoff",
            str(directory / "handoff.md"),
        ],
    )
    code = a.main()
    return code, json.loads(receipt.read_bytes())


def test_locked_audit_retries_then_verifies_same_archive(store, monkeypatch):
    original = a.readonly

    def locked_market(path):
        if path.name == "market.db":
            raise sqlite3.OperationalError("database is locked")
        return original(path)

    with monkeypatch.context() as failing:
        failing.setattr(a, "readonly", locked_market)
        code, report = run_cli(store, failing)
    assert code == a.TEMPORARY_ERROR and report["status"] == "retryable_error"
    assert report["error"] == "database is locked" and "violations" not in report
    code, report = run_cli(store, monkeypatch)
    assert code == 0 and report["physical_item_rows_verified"]
    assert report["journal_state"] == {"first": a.FIRST, "end_exclusive": a.END, "next_ts": a.END}


def test_missing_market_schema_is_terminal_integrity_evidence(store, monkeypatch):
    change(store / "market.db", "DROP TABLE fetch_log")
    code, report = run_cli(store, monkeypatch)
    assert code == a.DATA_ERROR and report["status"] == "failed"
    assert report["journal_state"] == {"first": a.FIRST, "end_exclusive": a.END, "next_ts": a.END}
    assert report["violations"] == ["no such table: fetch_log"]


def test_receipt_write_failure_requests_retry(store, monkeypatch):
    def no_space(*_):
        raise OSError("No space left on device")

    monkeypatch.setattr(a, "publish", no_space)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit",
            "--directory",
            str(store),
            "--receipt",
            str(store / "status.json"),
            "--handoff",
            str(store / "handoff.md"),
        ],
    )
    assert a.main() == a.TEMPORARY_ERROR
    assert not (store / "status.json").exists()
