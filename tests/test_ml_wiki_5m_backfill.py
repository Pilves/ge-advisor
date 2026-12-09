import fcntl
import sqlite3
from contextlib import closing
from itertools import pairwise

import httpx
import pytest

from ge_advisor import db
from ge_advisor.config import Config
from ml import wiki_5m_backfill as backfill


def clock_window(monkeypatch, count):
    end = backfill.EPOCH + count * 300
    monkeypatch.setattr(backfill, "END", end)
    monkeypatch.setattr(backfill, "SPEC", {**backfill.SPEC, "end_exclusive": end})
    return end


def test_window_is_exact():
    assert backfill.EPOCH == 1790755200
    assert backfill.END == 1794313200
    assert (backfill.END - backfill.EPOCH) // 300 == 11860


def test_paced_official_bulk_only_and_all_response_categories(tmp_path, monkeypatch):
    end = clock_window(monkeypatch, 4)
    seen = []
    now = [end + 86400.0]
    cfg = Config(db_path=tmp_path / "prod.db", user_agent="test-history-owner")

    def handle(request):
        t = int(request.url.params["timestamp"])
        seen.append((now[0], t))
        assert str(request.url).split("?")[0] == backfill.OFFICIAL + "/5m"
        assert request.headers["user-agent"] == cfg.user_agent
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={
                    "timestamp": t,
                    "data": {
                        "1": {
                            "avgHighPrice": 100,
                            "highPriceVolume": 4,
                            "avgLowPrice": 95,
                            "lowPriceVolume": 2,
                        }
                    },
                },
            )
        if len(seen) == 2:
            return httpx.Response(200, json={"timestamp": t, "data": {}})
        if len(seen) == 3:
            return httpx.Response(404)
        return httpx.Response(200, json={"timestamp": t - 300, "data": {}})

    def run():
        backfill.download(
            tmp_path,
            config=cfg,
            clock=lambda: now[0],
            sleep=lambda s: now.__setitem__(0, now[0] + s),
            transport=httpx.MockTransport(handle),
        )

    with (tmp_path / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run()
    assert not seen
    run()
    run()
    assert [v for _, v in seen] == list(range(backfill.EPOCH, end, 300))
    assert all(b[0] - a[0] >= 3 for a, b in pairwise(seen))
    with closing(sqlite3.connect(tmp_path / "market.db")) as con:
        assert {
            r[0] for r in con.execute("SELECT name FROM sqlite_schema WHERE type='table'")
        } == db.MARKET_TABLES
        assert list(con.execute("SELECT http_status,n_items FROM fetch_log ORDER BY ts")) == [
            (200, 1),
            (200, 0),
            (404, 0),
        ]
        assert con.execute("SELECT count(*) FROM bucket_5m").fetchone()[0] == 1
    with closing(sqlite3.connect(tmp_path / "requests.db")) as con:
        assert list(con.execute("SELECT http_status,outcome FROM attempts ORDER BY id")) == [
            (200, "nonempty"),
            (200, "empty"),
            (404, "unavailable"),
            (200, "invalid_WikiAPIError"),
        ]


@pytest.mark.parametrize("code,header,delay", [(429, {}, 600), (503, {"Retry-After": "730"}, 730)])
def test_gate_persists_through_restart(tmp_path, monkeypatch, code, header, delay):
    end = clock_window(monkeypatch, 1)
    now = end + 3600
    with closing(backfill._market(tmp_path / "market.db")) as market:
        with (
            closing(sqlite3.connect(tmp_path / "requests.db")) as journal,
            httpx.Client(
                transport=httpx.MockTransport(lambda _: httpx.Response(code, headers=header))
            ) as h,
        ):
            backfill._journal(journal)
            assert backfill._step(journal, market, h, lambda: now) == delay
        with closing(sqlite3.connect(tmp_path / "requests.db")) as journal:
            backfill._journal(journal)
            backfill._recover(journal, market, now + 1)
            assert backfill._step(journal, market, None, lambda: now + 1) == delay - 1
            assert journal.execute("SELECT http_status,outcome FROM attempts").fetchone() == (
                code,
                "retry",
            )


def test_interrupted_request_is_embargoed_and_committed_response_recovered(tmp_path, monkeypatch):
    end = clock_window(monkeypatch, 2)
    ts = backfill.EPOCH
    with (
        closing(backfill._market(tmp_path / "market.db")) as market,
        closing(sqlite3.connect(tmp_path / "requests.db")) as journal,
    ):
        backfill._journal(journal)
        for wrote in (False, True):
            journal.execute(
                "INSERT INTO attempts(ts,started_ms,outcome) VALUES(?,?,'in_flight')",
                (ts, end * 1000),
            )
            journal.commit()
            if wrote:
                db.upsert_buckets(market, "5m", ts, [], fetched_at=end)
            backfill._recover(journal, market, end + 1800)
            next_ts, due = journal.execute("SELECT next_ts,not_before_ms FROM progress").fetchone()
            if not wrote:
                assert (next_ts, due) == (ts, (end + 2400) * 1000)
            else:
                assert next_ts == ts + 300
        assert [v for (v,) in journal.execute("SELECT outcome FROM attempts ORDER BY id")] == [
            "interrupted",
            "empty",
        ]
