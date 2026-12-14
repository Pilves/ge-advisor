"""The bid placement test's record: outcome statistics with censoring, the stop rules, the
migration and the link that carries a buy's arm."""

import shutil
from contextlib import closing
from importlib.resources import files

import pytest
import test_ge_events as ev

from ge_advisor import db
from ge_advisor.engine.model import Bucket

NOW = 1_795_000_000
T = NOW - 7_200  # placement time of the synthetic buys
ITEM = 4151


def plus1(result, key, tier="under_1k"):
    return result[tier]["arms"]["plus1"]["metrics"][key]["value"]


def market(at, high, item=ITEM):
    """Closed 5m buckets in the 15 min before `at` with buyers at `high`."""
    end = at // 300 * 300
    return [Bucket(ts, float(high), 50, high - 10.0, 50) for ts in range(end - 900, end, 300)]


@pytest.fixture
def conn(tmp_path):
    with closing(db.connect(tmp_path / "t.db")) as c:
        db.migrate(c)
        yield c


def test_the_migration_adds_the_arm_columns_to_a_schema_26_database(tmp_path, monkeypatch):
    old = tmp_path / "migrations"
    old.mkdir()
    for entry in files("ge_advisor.migrations").iterdir():
        if entry.name.endswith(".sql") and int(entry.name[:4]) <= 26:
            shutil.copy(entry, old / entry.name)
    monkeypatch.setattr(db, "files", lambda _pkg: old)
    with closing(db.connect(tmp_path / "26.db")) as c:
        assert db.migrate(c) == 26
        ev.recommend(c, 1, NOW - 60, sampled=False)
        monkeypatch.undo()
        # The 26 -> 27 step on its own, independently of later schema additions.
        pending = db._pending
        monkeypatch.setattr(db, "_pending", lambda c: [(n, p) for n, p in pending(c) if n <= 27])
        assert db.migrate(c) == 27
        row = c.execute("SELECT rec_buy_price, bid_arm, bid_ref FROM screener_recommendations")
        assert tuple(row.fetchone()) == (976, None, None)
        cols = {r[1] for r in c.execute("PRAGMA table_info(event_offer_links)")}
        assert {"bid_arm", "bid_ref", "bid_test"} <= cols


def arm_rec(conn, rec_id, shown_ts, *, bid, arm, ref=975.6):
    ev.recommend(conn, rec_id, shown_ts, bid=bid)
    with conn:
        conn.execute(
            "UPDATE screener_recommendations SET bid_arm = ?, bid_ref = ? WHERE rec_id = ?",
            (arm, ref, rec_id),
        )


@pytest.fixture
def ev_conn(tmp_path):
    """test_ge_events' database: the whip and the buy helpers' item."""
    with closing(db.connect(tmp_path / "events.db")) as c:
        db.migrate(c)
        db.upsert_items(c, [(ev.ITEM, "Abyssal whip", True, 70, None, None, None)], ev.NOW)
        yield c
