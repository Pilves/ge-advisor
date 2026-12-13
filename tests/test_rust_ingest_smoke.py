"""No Docker or network. Replay recorded values from a synthetic market only."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from ge_advisor import db, wiki_api
from ge_advisor.config import Config
from scripts import _rust_ingest_replay as replay
from scripts import rust_ingest_smoke as smoke

NOW = 1_797_098_666
HOUR = NOW // 3600 * 3600


@pytest.fixture
def snapshot(tmp_path):
    cfg = Config(db_path=tmp_path / "synthetic.db")
    db.initialize_storage(cfg)
    with closing(db.market_connection(cfg)) as conn:
        db.upsert_items(conn, [(42, "Test", True, None, 10, 20, 100, "Test.png")], NOW)
        db.upsert_latest(conn, [(42, 100, NOW, None, None)], NOW)
        for period, step in (("5m", 300), ("1h", 3600)):
            for ts in (HOUR - step, HOUR - 2 * step):
                db.upsert_buckets(conn, period, ts, [(42, 102.5, 37, None, 0)], fetched_at=NOW)
    return cfg.db_path


def test_disconnected_replies_round_trip_in_reference_parser(snapshot):
    with closing(sqlite3.connect(snapshot)) as conn:
        api = replay.Replay(conn)

        def get(endpoint, query=""):
            return api.reply(endpoint, query, replay.AGENT)

        assert api.reply("latest", "", "unexpected")[0] == 403
        assert get("latest", "id=42")[0] == get("timeseries")[0] == 400
        assert get("latest")[0] == 503
        assert wiki_api.parse_latest(get("latest")[1]) == [(42, 100, NOW, None, None)]
        assert wiki_api.parse_mapping(get("mapping")[1]) == [
            (42, "Test", True, None, 10, 20, 100, "Test.png")
        ]
        for period, step in (("5m", 300), ("1h", 3600)):
            assert get(period, "timestamp=0")[0] == 404
            assert get(period, "timestamp=0&timestamp=1")[0] == 400
            code, data = get(period, f"timestamp={HOUR - step}")
            assert code == 200
            assert wiki_api.parse_bucket(data) == (HOUR - step, [(42, 102.5, 37, None, 0)])


def test_read_only_comparison_includes_pages_committed_to_wal(snapshot):
    with closing(sqlite3.connect(snapshot)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        writer.execute("UPDATE latest SET fetched_at=?", (NOW + 100,))
        writer.commit()
        assert Path(f"{snapshot}-wal").stat().st_size > 0
        with closing(replay.stopped_market(snapshot)) as reader:
            assert reader.execute("SELECT fetched_at FROM latest").fetchone() == (NOW + 100,)
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                reader.execute("DELETE FROM latest")


def test_comparison_rejects_missing_whole_bucket_and_extra_rows(snapshot):
    with closing(sqlite3.connect(":memory:")) as conn:
        with closing(sqlite3.connect(snapshot)) as source:
            source.backup(conn)
        conn.execute("ATTACH ? AS source", (str(snapshot),))
        conn.execute("UPDATE latest SET fetched_at=?", (NOW + 1,))
        conn.execute("UPDATE items SET updated_at=0")
        conn.commit()
        assert replay.compare(conn, NOW, NOW + 1)["bucket_5m"] == 2
        with pytest.raises(RuntimeError, match="clock"):
            replay.compare(conn, NOW - 10, NOW)
        for query in (
            "DELETE FROM bucket_5m WHERE ts=(SELECT max(ts) FROM bucket_5m)",
            "INSERT INTO latest VALUES (101,20,42,10,42,42)",
            "UPDATE items SET icon=NULL",
            "UPDATE bucket_1h SET avg_high=301",
        ):
            conn.execute(query)
            with pytest.raises(RuntimeError, match="Different"):
                replay.compare(conn, NOW, NOW + 1)
            conn.rollback()


def requests(**change):
    endpoints = ["latest", "1h", "mapping", "5m", "latest"]
    rows = [
        dict(at=i * 2, endpoint=key, ua=replay.AGENT, status=200 if i else 503)
        for i, key in enumerate(endpoints)
    ]
    rows[0].update(change)
    return "ready\n" + "\n".join(map(json.dumps, rows))


def test_arrivals_verify_all_endpoints_retry_spacing_and_identity():
    assert smoke._traffic(requests())["min_arrival_gap_s"] == 2
    for changes in ({"endpoint": "timeseries"}, {"ua": "wrong"}, {"at": 1.8}, {"status": 200}):
        with pytest.raises(RuntimeError):
            smoke._traffic(requests(**changes))

    extra = dict(at=10, endpoint="5m", ua=replay.AGENT, status=404)
    assert smoke._traffic(requests() + "\n" + json.dumps(extra))["requests"]["5m"] == 2
    with pytest.raises(RuntimeError, match="Unexpected bulk"):
        smoke._traffic(requests() + "\n" + json.dumps(extra | {"status": 400}))


def test_outage_and_receipt_require_specific_errors(monkeypatch):
    checks = {"latest": False}
    status = {"checks": checks, "endpoints": {"latest": {"last_error": "HTTP 503"}}}
    gate_errors = ["Waiting for first successful latest poll", "Market feeds are stale", None]

    def healthy(*, minimum_latest):
        if minimum_latest != 123 and (reason := gate_errors.pop(0)):
            raise RuntimeError("health checks failed") from ValueError(reason)

    monkeypatch.setenv("GE_RELEASE_PORTS", "1234,5678")
    monkeypatch.setenv("GE_RELEASE_HEALTH_SECONDS", "0")
    probe = {"health_report": lambda opener, port: status, "healthy": healthy}
    monkeypatch.setattr(replay.runpy, "run_path", lambda path: probe)
    replay.outage()
    checks["latest"] = True
    with pytest.raises(RuntimeError, match="injected"):
        replay.outage()
    replay.receipt(123)
    with pytest.raises(RuntimeError, match="health checks failed"):
        replay.receipt(123)
    with pytest.raises(RuntimeError, match="inherited"):
        replay.receipt(123)


@pytest.mark.parametrize("fail", [None, "network", "outage", "receipt", "writer", "compare"])
def test_disposable_resources_and_failures(snapshot, monkeypatch, fail):
    library = snapshot.parent / "libfaketime.so.1"
    library.write_bytes(b"\x7fELF synthetic")
    original = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    volume = "d" * 64
    created = {}
    removed = []
    calls = []

    def docker(*args):
        calls.append(args)
        match args:
            case ("volume", "create"):
                return volume
            case ("create", *options):
                cid = str(len(created) + 1) * 64
                created[cid] = options
                assert "--pull=never" in options and "--read-only" in options
                assert not any(str(snapshot) in arg or str(library) in arg for arg in options)
                assert not any(arg.startswith(("-p", "--publish")) for arg in options)
                for arg in options:
                    if arg.endswith(":/snapshot.db:ro"):
                        copy = Path(arg.removesuffix(":/snapshot.db:ro"))
                        assert copy != snapshot and copy.read_bytes() == snapshot.read_bytes()
                return cid
            case ("inspect", "-f", "{{.HostConfig.NetworkMode}}", cid):
                return (
                    "bridge"
                    if fail == "network"
                    else next(
                        arg.split("=", 1)[1] for arg in created[cid] if arg.startswith("--network=")
                    )
                )
            case ("inspect", "-f", "{{.State.ExitCode}}", _):
                return "0"
            case ("rm", "-f", "-v", cid):
                removed.append(cid)
            case ("volume", "rm", vol):
                removed.append(vol)
            case ("exec", _, *cmd):
                if "receipt" in cmd and fail == "receipt":
                    raise RuntimeError("no receipt")
            case ("start", _) | ("stop", "-t", "15", _):
                pass
            case _:
                pytest.fail(f"unexpected Docker command {args}")

    def result(cid, timeout):
        if "compare" in created[cid]:
            return (1, "Different latest") if fail == "compare" else (0, '{"items":1}')
        return (0, "") if fail == "writer" else (1, "market already has an ingester")

    def healthcheck(args, **kwargs):
        assert args == ["docker", "exec", "2" * 64, "ge-advisor", "healthcheck"]
        code = 0 if fail == "outage" else 1
        return smoke.subprocess.CompletedProcess(
            args, code, stderr="unhealthy response from /healthz"
        )

    monkeypatch.setattr(smoke.subprocess, "run", healthcheck)
    monkeypatch.setattr(smoke, "local", lambda tag: tag)
    monkeypatch.setattr(smoke.update, "rust_runtime", lambda tag: tag == "rust")
    monkeypatch.setattr(smoke, "docker", docker)
    monkeypatch.setattr(smoke, "_logs", lambda cid: requests())
    monkeypatch.setattr(smoke, "_result", result)
    args = (snapshot, "rust", "python", library)
    if fail:
        with pytest.raises(RuntimeError):
            smoke.rehearse(*args)
        if fail == "network":
            assert not any(call[0] == "start" for call in calls)
    else:
        summary = smoke.rehearse(*args)
        assert summary["clock"] == NOW // 300 * 300 + 150
        assert summary["snapshot_sha256"] == original
        server, private, public, second, audit = created.values()
        assert "--network=none" in server and "--network=none" in audit
        assert f"{volume}:/data:ro" in audit
        for service in (private, public, second):
            assert f"--network=container:{next(iter(created))}" in service
            assert f"{volume}:/data" in service
            assert "FAKETIME_DONT_FAKE_MONOTONIC=1" in service
            assert "GE_API_BASE=http://127.0.0.1:19893/v2/osrs" in service
        assert "GE_PORT=19999" in second
    assert removed == [*reversed(created), volume]
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == original
