import sqlite3

import pytest

from ge_advisor import db

T0 = 1790755200  # aligned to both 300 and 3600

MARKET_TABLES = {"items", "latest", "bucket_5m", "bucket_1h", "fetch_log", "poll_state"}
# Later migrations add tables of their own; these tests pin the runner and the market tables.
LATEST = len(db.pending_migrations(db.connect(":memory:")))


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "nested" / "dir" / "test.db")
    db.migrate(c)
    yield c
    c.close()


def schema(c):
    return c.execute("SELECT type, name, sql FROM sqlite_master ORDER BY name").fetchall()


def bucket(c, period, ts, item_id):
    return c.execute(
        f"SELECT avg_high, high_vol, avg_low, low_vol FROM bucket_{period}"
        " WHERE ts = ? AND item_id = ?",
        (ts, item_id),
    ).fetchone()


def test_migrate_fresh_file_db(tmp_path):
    path = tmp_path / "nested" / "dir" / "test.db"
    c = db.connect(path)
    assert path.parent.is_dir()
    assert db.migrate(c) == LATEST

    names = {r["name"] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert names >= MARKET_TABLES
    indexes = {r["name"] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
    assert {"bucket_5m_item_ts", "bucket_1h_item_ts"} <= indexes
    assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert c.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert c.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
    assert c.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    assert c.execute("PRAGMA user_version").fetchone()[0] == LATEST

    before = schema(c)
    assert db.migrate(c) == LATEST
    assert schema(c) == before
    c.close()


def test_pending_migrations(tmp_path):
    c = db.connect(tmp_path / "test.db")
    assert db.pending_migrations(c) == list(range(1, LATEST + 1))
    db.migrate(c)
    assert db.pending_migrations(c) == []
    c.execute("PRAGMA user_version = 1")
    assert db.pending_migrations(c) == list(range(2, LATEST + 1))
    c.close()


def test_connect_memory():
    c = db.connect(":memory:")
    assert db.migrate(c) == LATEST
    assert c.execute("PRAGMA journal_mode").fetchone()[0] == "memory"


def test_failed_migration_leaves_no_trace(tmp_path, monkeypatch):
    mig = tmp_path / "migrations"
    mig.mkdir()
    (mig / "0001_ok.sql").write_text("CREATE TABLE a (x INTEGER) STRICT;")
    (mig / "0002_broken.sql").write_text(
        "CREATE TABLE b (x INTEGER) STRICT;\nINSERT INTO nope VALUES (1);"
    )
    monkeypatch.setattr(db, "files", lambda _pkg: mig)
    c = db.connect(":memory:")

    with pytest.raises(sqlite3.OperationalError, match="nope"):
        db.migrate(c)

    assert c.execute("PRAGMA user_version").fetchone()[0] == 1
    names = {r["name"] for r in c.execute("SELECT name FROM sqlite_master")}
    assert names == {"a"}
    assert not c.in_transaction


def test_strict_rejects_wrong_type(conn):
    with pytest.raises(sqlite3.IntegrityError, match="cannot store TEXT"):
        db.upsert_buckets(conn, "5m", T0, [(1, 100.0, 1, 90.0, 1), (2, 100.0, "lots", 90.0, 1)])
    # The whole batch rolled back, not just the bad row.
    assert conn.execute("SELECT count(*) FROM bucket_5m").fetchone()[0] == 0


def test_members_check(conn):
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        db.upsert_items(conn, [(1, "Cannonball", 2, None, None, None, None)], updated_at=T0)


def test_fetch_log_endpoint_check(conn):
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        db.record_fetch(conn, "latest", T0, T0 + 60, 200, 10)


def test_upsert_items(conn):
    rows = [
        (2, "Cannonball", True, 11000, 2, 3, 5),
        (995, "Coins", False, None, None, None, None),
    ]
    assert db.upsert_items(conn, rows, updated_at=T0) == 2
    assert db.upsert_items(conn, rows, updated_at=T0) == 2  # idempotent: still 2 rows
    assert db.upsert_items(conn, [(2, "Cannonball", True, None, 2, 3, 5)], updated_at=T0 + 1) == 1

    got = [tuple(r) for r in conn.execute("SELECT * FROM items ORDER BY item_id")]
    assert got == [
        (2, "Cannonball", 1, None, 2, 3, 5, T0 + 1, None),
        (995, "Coins", 0, None, None, None, None, T0, None),
    ]


def test_upsert_latest(conn):
    rows = [(2, 8_344_785_778, T0 - 5, None, None), (2660, 100, T0 - 10, 90, T0 - 20)]
    assert db.upsert_latest(conn, rows, fetched_at=T0) == 2
    assert db.upsert_latest(conn, [(2, 8_350_000_000, T0, 8_000_000_000, T0)], T0 + 60) == 1

    got = [tuple(r) for r in conn.execute("SELECT * FROM latest ORDER BY item_id")]
    assert got == [
        (2, 8_350_000_000, T0, 8_000_000_000, T0, T0 + 60),
        (2660, 100, T0 - 10, 90, T0 - 20, T0),
    ]


def test_upsert_buckets_counts(conn):
    rows = [(1, 100.0, 5, 90.5, 3), (2, None, 0, 42.25, 7), (3, 235.0, 1, None, 0)]
    assert db.upsert_buckets(conn, "5m", T0, rows) == (3, 0)
    assert db.upsert_buckets(conn, "5m", T0, rows) == (0, 0)
    # The API sends whole averages as JSON ints; against a stored REAL that is not a revision.
    assert db.upsert_buckets(conn, "5m", T0, [(3, 235, 1, None, 0)]) == (0, 0)

    assert db.upsert_buckets(conn, "5m", T0, [(1, 100.0, 6, 90.5, 3)]) == (0, 1)
    assert db.upsert_buckets(conn, "5m", T0, [(2, 41.0, 1, 42.25, 7)]) == (0, 1)  # NULL -> value
    assert db.upsert_buckets(conn, "5m", T0, [(2, None, 0, 42.25, 7)]) == (0, 1)  # value -> NULL
    assert db.upsert_buckets(conn, "5m", T0, [(3, 235.0, 1, None, 0)]) == (0, 0)

    mixed = [(1, 100.0, 6, 90.5, 3), (2, None, 0, None, 0), (4, 1.0, 1, 1.0, 1)]
    assert db.upsert_buckets(conn, "5m", T0, mixed) == (1, 1)
    assert tuple(bucket(conn, "5m", T0, 2)) == (None, 0, None, 0)

    # Another bucket of the same items, and the 1h table, are counted independently.
    assert db.upsert_buckets(conn, "5m", T0 + 300, rows) == (3, 0)
    assert db.upsert_buckets(conn, "1h", T0, rows) == (3, 0)
    assert db.upsert_buckets(conn, "1h", T0, []) == (0, 0)


def test_large_price_and_two_decimal_average_round_trip(conn):
    db.upsert_buckets(conn, "1h", T0, [(2, 2_309_908_696.57, 1, 235.25, 2_925_749)])
    db.upsert_buckets(conn, "5m", T0, [(2, 235.4, 1, 2_305_000_000, 234_461)])
    db.upsert_latest(conn, [(2, 8_344_785_778, T0, 8_350_000_000, T0)], fetched_at=T0)

    assert tuple(bucket(conn, "1h", T0, 2)) == (2_309_908_696.57, 1, 235.25, 2_925_749)
    assert tuple(bucket(conn, "5m", T0, 2)) == (235.4, 1, 2_305_000_000, 234_461)
    high, low = conn.execute("SELECT high, low FROM latest WHERE item_id = 2").fetchone()
    assert (high, low) == (8_344_785_778, 8_350_000_000)
    assert all(isinstance(v, int) for v in (high, low))


@pytest.mark.parametrize(
    "period,ts",
    [("5m", T0 + 1), ("5m", T0 + 7), ("1h", T0 + 300), ("1h", T0 + 3599)],
)
def test_unaligned_ts_rejected(conn, period, ts):
    with pytest.raises(ValueError, match="divisible"):
        db.upsert_buckets(conn, period, ts, [(1, 1.0, 1, 1.0, 1)])
    assert conn.execute(f"SELECT count(*) FROM bucket_{period}").fetchone()[0] == 0


def test_unknown_period_rejected(conn):
    with pytest.raises(ValueError, match="period"):
        db.upsert_buckets(conn, "1d", T0, [(1, 1.0, 1, 1.0, 1)])


def test_record_fetch_upserts(conn):
    db.record_fetch(conn, "5m", T0, T0 + 60, 200, 0)
    db.record_fetch(conn, "5m", T0, T0 + 120, 200, 1500)
    rows = [tuple(r) for r in conn.execute("SELECT * FROM fetch_log")]
    assert rows == [("5m", T0, T0 + 120, 200, 1500, 0)]


def test_record_fetch_accumulates_revisions(conn):
    db.record_fetch(conn, "5m", T0, T0 + 15, 200, 426)
    db.record_fetch(conn, "5m", T0, T0 + 4200, 200, 1450, revised=1030)
    db.record_fetch(conn, "5m", T0, T0 + 4300, 200, 1450, revised=2)
    db.record_fetch(conn, "5m", T0, T0 + 4400, 200, 1450)  # default adds nothing
    row = conn.execute("SELECT fetched_at, n_items, revised FROM fetch_log").fetchone()
    assert tuple(row) == (T0 + 4400, 1450, 1032)


def test_prune_5m(conn):
    row = [(1, 1.0, 1, 1.0, 1), (2, 2.0, 2, 2.0, 2)]
    for ts in (T0, T0 + 300, T0 + 600):
        db.upsert_buckets(conn, "5m", ts, row)
        db.record_fetch(conn, "5m", ts, ts + 60, 200, 2)
    db.upsert_buckets(conn, "1h", T0, row)
    db.record_fetch(conn, "1h", T0, T0 + 60, 200, 2)

    assert db.prune_5m(conn, older_than_ts=T0 + 600) == 4

    assert [r[0] for r in conn.execute("SELECT DISTINCT ts FROM bucket_5m")] == [T0 + 600]
    fetched = [tuple(r) for r in conn.execute("SELECT endpoint, ts FROM fetch_log ORDER BY ts")]
    assert sorted(fetched) == [("1h", T0), ("5m", T0 + 600)]
    assert conn.execute("SELECT count(*) FROM bucket_1h").fetchone()[0] == 2
    assert db.prune_5m(conn, older_than_ts=T0 + 600) == 0


def test_poll_state(conn):
    def state():
        r = db.get_poll_state(conn, "mapping")
        return (r["last_ok_at"], r["last_error"], r["etag"])

    assert db.get_poll_state(conn, "mapping") is None

    db.set_poll_state(conn, "mapping", etag='"abc"')
    assert state() == (None, None, '"abc"')
    db.set_poll_state(conn, "mapping", ok_at=T0)
    assert state() == (T0, None, '"abc"')
    db.set_poll_state(conn, "mapping", error="HTTP 503")
    assert state() == (T0, "HTTP 503", '"abc"')  # a failure keeps the last success
    db.set_poll_state(conn, "mapping", etag='"def"')
    assert state() == (T0, "HTTP 503", '"def"')
    db.set_poll_state(conn, "mapping", ok_at=T0 + 60)
    assert state() == (T0 + 60, None, '"def"')  # a success clears the error
    db.set_poll_state(conn, "mapping", ok_at=T0 + 120, error="partial")
    assert state() == (T0 + 120, "partial", '"def"')

    assert db.get_poll_state(conn, "latest") is None
