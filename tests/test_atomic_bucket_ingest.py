"""An observed market bucket and the evidence describing it become visible together."""

import asyncio
import sqlite3
from contextlib import closing

import pytest

from ge_advisor import db, ingest
from ge_advisor.config import Config

TS = 1790755200


def observation(conn, period):
    prices = [
        tuple(row)
        for row in conn.execute(
            f"SELECT item_id,avg_high,high_vol,avg_low,low_vol FROM bucket_{period} "
            "WHERE ts=? ORDER BY item_id",
            (TS,),
        )
    ]
    evidence = conn.execute(
        "SELECT fetched_at,n_items,revised FROM fetch_log WHERE endpoint=? AND ts=?",
        (period, TS),
    ).fetchone()
    return prices, tuple(evidence) if evidence else None


@pytest.mark.parametrize("period", ["5m", "1h"])
def test_revised_prices_and_fetch_evidence_share_one_commit(tmp_path, period):
    path = tmp_path / "market.db"
    with closing(db.connect(path)) as writer, closing(db.connect(path)) as reader:
        db.migrate(writer)
        db.upsert_buckets(writer, period, TS, [(1, 100.0, 2, 90.0, 3)], fetched_at=TS + 4000)
        before = observation(reader, period)
        during = []
        writer.set_trace_callback(
            lambda sql: (
                during.append(observation(reader, period))
                if "INSERT INTO fetch_log" in sql
                else None
            )
        )
        result = db.upsert_buckets(
            writer,
            period,
            TS,
            [(1, 101.0, 4, 91.0, 5), (2, 100.0, 1, 90.0, 1)],
            fetched_at=TS + 5000,
            repolled=True,
        )
        writer.set_trace_callback(None)
        assert during == [before]  # The new prices are still invisible at the metadata write.
        assert result == (1, 2)
        after = observation(reader, period)
        assert after[0] == [(1, 101.0, 4, 91.0, 5), (2, 100.0, 1, 90.0, 1)]
        assert after[1] == (TS + 5000, 2, 2)


@pytest.mark.parametrize("period", ["5m", "1h"])
def test_fetch_evidence_failure_rolls_back_new_and_revised_prices(tmp_path, period):
    with closing(db.connect(tmp_path / "market.db")) as conn:
        db.migrate(conn)
        db.upsert_buckets(conn, period, TS, [(1, 100.0, 2, 90.0, 3)], fetched_at=TS + 4000)
        before = observation(conn, period)
        conn.executescript("""
            CREATE TRIGGER fail_fetch BEFORE UPDATE ON fetch_log
            BEGIN SELECT RAISE(ABORT, 'injected fetch failure'); END;
        """)
        with pytest.raises(sqlite3.IntegrityError, match="injected fetch failure"):
            db.upsert_buckets(
                conn,
                period,
                TS,
                [(1, 101.0, 4, 91.0, 5), (2, 100.0, 1, 90.0, 1)],
                fetched_at=TS + 5000,
                repolled=True,
            )
        assert observation(conn, period) == before
        assert not conn.in_transaction


@pytest.mark.parametrize("mode", ["live", "backfill"])
def test_ingest_does_not_publish_prices_when_observation_write_fails(tmp_path, mode):
    class Client:
        async def bucket(self, period, ts):
            return ts, [(1, 100.0, 2, 90.0, 3)]

    with closing(db.connect(tmp_path / "market.db")) as conn:
        db.migrate(conn)
        conn.executescript("""
            CREATE TRIGGER fail_fetch BEFORE INSERT ON fetch_log
            BEGIN SELECT RAISE(ABORT, 'injected fetch failure'); END;
        """)
        source = ingest.Ingest(conn, Client(), Config(), clock=lambda: TS + 4000)
        seen = set()
        with pytest.raises(sqlite3.IntegrityError, match="injected fetch failure"):
            asyncio.run(
                ingest._fetch_live_bucket(source, "5m", TS, seen)
                if mode == "live"
                else ingest._fetch_backfill_bucket(source, "5m", TS)
            )
        assert observation(conn, "5m") == ([], None)
        assert seen == set()
