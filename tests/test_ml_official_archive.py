"""Offline archive tests. The mock client performs no network I/O."""

import fcntl
import gzip
import json
import sqlite3
from contextlib import closing

import httpx
import pytest

from ge_advisor import db
from ge_advisor.config import Config
from ml import official_archive as archive

E = archive.EPOCH
ROW = (566, 295.5, 4, 291.2, 5)


def fixture_archive(tmp_path):
    src = tmp_path / "combined.db"
    dst = tmp_path / "ml" / "market.db"
    with closing(db.connect(src)) as conn:
        db.migrate(conn)
        for ts, available in ((E - 300, E), (E, E + 310), (E + 900, E + 3600)):
            db.upsert_buckets(conn, "5m", ts, [ROW], fetched_at=available)
        db.upsert_buckets(conn, "1h", E, [ROW], fetched_at=E + 3601)
        conn.execute("INSERT INTO settings VALUES ('private.example','{}')")
        conn.commit()
    return src, dst


def test_seed_copies_only_eligible_official_market_observations(tmp_path):
    src, dst = fixture_archive(tmp_path)
    idx = tmp_path / "requests.jsonl"
    payload = {
        "timestamp": E + 300,
        "data": {
            "566": {
                "avgHighPrice": 295.5,
                "highPriceVolume": 4,
                "avgLowPrice": 291.2,
                "lowPriceVolume": 5,
            }
        },
    }
    with gzip.open(tmp_path / "packet.gz", "wt") as f:
        json.dump(payload, f)
    entry = {"status": 200, "t_end_unix": E + 610, "raw": "packet.gz"}
    idx.write_text(
        "\n".join(
            json.dumps(entry | {"url": base + f"/5m?timestamp={E + 300}"})
            for base in ("https://example.invalid", archive.OFFICIAL)
        )
    )
    archive.seed(src, dst, E + 1800, E + 2400, idx)
    stats = archive.status(dst)
    assert stats["periods"]["5m"]["missing"] == 4
    assert stats["periods"]["5m"]["fetched"] == 2
    assert stats["recon_additions"] == [
        {"period": "5m", "ts": E + 300, "source_file": "packet.gz", "item_rows": 1}
    ]
    assert stats["periods"]["1h"]["expected"] == 0
    with closing(sqlite3.connect(dst)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
        assert tables == db.MARKET_TABLES
        assert [
            tuple(r) for r in conn.execute("SELECT ts,fetched_at FROM fetch_log ORDER BY ts")
        ] == [(E, E + 310), (E + 300, E + 610)]
    archive.seed(src, dst, E + 1800, E + 2400, idx)
    assert archive.status(dst) == stats
    with pytest.raises(ValueError, match="different"):
        archive.seed(src, dst, E + 2100, E + 2400, idx)


def test_downloader_retries_after_embargo_honors_pause_and_only_fetches_pilot_hours(tmp_path):
    src, dst = fixture_archive(tmp_path)
    archive.seed(src, dst, E, E + 2400, pilot_hours=2)
    now = [float(E + 5000)]
    requests = []

    def serve(req):
        requests.append((now[0], req))
        if len(requests) == 1:
            return httpx.Response(429, headers={"Retry-After": "720"})
        return httpx.Response(200, json={"timestamp": int(req.url.params["timestamp"]), "data": {}})

    cfg = Config(db_path=src, user_agent="synthetic-test-contact")

    def run():
        archive.download(
            dst,
            cfg=cfg,
            transport=httpx.MockTransport(serve),
            clock=lambda: now[0],
            sleep=lambda dt: now.__setitem__(0, now[0] + dt),
        )

    run()
    assert not requests
    archive.set_mode(dst, "active")
    with dst.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run()
    assert not requests
    run()
    assert len(requests) == 3
    assert [int(r.url.params["timestamp"]) for _, r in requests] == [E - 3600, E - 3600, E - 7200]
    assert requests[1][0] - requests[0][0] >= 720
    assert requests[2][0] - requests[1][0] >= 3
    for _, r in requests:
        assert str(r.url).split("?")[0] == archive.OFFICIAL + "/1h"
        assert r.headers["user-agent"] == cfg.user_agent
    with closing(sqlite3.connect(dst)) as conn:
        assert (
            conn.execute("SELECT fetched_at FROM fetch_log WHERE ts=?", (E - 3600,)).fetchone()[0]
            == E + 5720
        )
    run()
    assert len(requests) == 3
    archive.set_mode(dst, "stopped")
    with pytest.raises(ValueError, match="unstopped"):
        archive.set_mode(dst, "active")


@pytest.mark.parametrize(
    "code,retry,wait",
    [
        (500, None, 600),
        (503, "7", 600),
        (429, "721", 721),
        (503, "Wed, 30 Sep 2026 10:00:00 GMT", 7200),
    ],
)
def test_restart_remembers_server_backoff(tmp_path, code, retry, wait):
    src, dst = fixture_archive(tmp_path)
    archive.seed(src, dst, E, E + 2400, pilot_hours=1)
    archive.set_mode(dst, "active")

    def serve(req):
        return httpx.Response(code, headers={"Retry-After": retry} if retry else {})

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        with closing(sqlite3.connect(dst)) as conn:
            assert archive._step(conn, client, lambda: E) == wait
        with closing(sqlite3.connect(dst)) as conn:
            assert archive._step(conn, client, lambda: E + 1) == wait - 1


def test_post_epoch_gaps_cannot_be_downloaded_with_hourly_pilot_worker(tmp_path):
    src, dst = fixture_archive(tmp_path)
    archive.seed(src, dst, E + 1800, E + 2400)
    with pytest.raises(ValueError, match="restricted"):
        archive.set_mode(dst, "active")

    def unexpected(_):
        pytest.fail("An inventory-only archive made a network request")

    archive.download(dst, cfg=Config(db_path=src), transport=httpx.MockTransport(unexpected))
