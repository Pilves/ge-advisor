import sqlite3
from contextlib import closing

from ml.frozen_bid_fill_support import public_hit


def test_any_touching_bucket_counts_if_funded_and_markers_are_known():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE bucket_5m(ts,item_id,avg_low,low_vol)")
        conn.executemany(
            "INSERT INTO bucket_5m VALUES(?,?,?,?)",
            [(300, 1, 90, 0), (600, 1, 100, 1), (900, 1, 50, 4), (300, 2, 1, 20)],
        )
        markers = {300, 600, 900}
        assert public_hit(conn, markers, 399_001, 1, 100) is True
        assert public_hit(conn, markers, 399_001, 1, 99) is False
        assert public_hit(conn, markers, 300_000, 1, 100) is True
        assert public_hit(conn, {300}, 399_001, 1, 100) is None
        assert public_hit(conn, markers, 399_001, 3, 100) is False
