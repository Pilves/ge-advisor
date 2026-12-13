"""The differential screen harness must never count unavailable prints as observations."""

import math
import sqlite3
import sys
from collections import Counter
from contextlib import closing

import pytest

from ge_advisor.config import Config
from scripts import rust_score_parity as scoring
from scripts import rust_screen_parity as screens


def test_rewind_uses_recorded_fetches_and_discards_later_revisions_and_prints():
    cfg = Config()
    start = cfg.model_epoch
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(
            """
            CREATE TABLE latest (item_id INTEGER, fetched_at INTEGER, high_time INTEGER,
                                 low_time INTEGER);
            CREATE TABLE fetch_log (endpoint TEXT, ts INTEGER, n_items INTEGER,
                                    fetched_at INTEGER);
            CREATE TABLE bucket_5m (ts INTEGER);
            CREATE TABLE bucket_1h (ts INTEGER);
            """
        )
        conn.executemany(
            "INSERT INTO fetch_log VALUES (?,?,?,?)",
            [
                ("5m", start - 300, 10, start + 15),  # before model epoch
                ("5m", start, 10, start + 315),
                ("5m", start + 300, 10, start + 615),
                ("5m", start + 600, 0, start + 915),  # empty
                ("5m", start + 900, 10, start + 910),  # still open
                ("5m", start + 1200, 10, start + 3000),  # stale
                ("1h", start - 3600, 10, start + 500),  # revised later
            ],
        )
        conn.execute("INSERT INTO bucket_5m SELECT ts FROM fetch_log WHERE endpoint='5m'")
        conn.execute("INSERT INTO bucket_1h SELECT ts FROM fetch_log WHERE endpoint='1h'")
        conn.executemany(
            "INSERT INTO latest VALUES (?,?,?,?)",
            [
                (1, start + 300, start + 295, None),
                (2, start + 320, start + 295, None),
                (3, start + 310, start + 320, None),
                (4, start + 310, None, start + 320),
            ],
        )
        assert screens._decisions(conn, cfg, 2) == [start + 615, start + 315]
        with pytest.raises(ValueError, match="found 2"):
            screens._decisions(conn, cfg, 3)
        screens._rewind_private_copy(conn, start + 315)
        assert conn.execute("SELECT item_id FROM latest").fetchall() == [(1,)]
        assert conn.execute("SELECT ts FROM bucket_1h").fetchall() == []
        assert conn.execute("SELECT ts FROM bucket_5m").fetchall() == [(start - 300,), (start,)]
        assert screens._decisions(conn, cfg, 1) == [start + 315]


def test_comparison_detects_reordering_changed_bits_and_booleans():
    counts = Counter()
    scoring._compare((1.0, math.inf, None), [1.0, "Infinity", None], "row", counts)
    assert counts == {"float": 2, "NoneType": 1}
    for expected, actual in (
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
        ((1, 2), [2, 1]),
        (1.0, math.nextafter(1.0, 2.0)),
        (0.0, -0.0),
        (True, 1),
        (1, True),
    ):
        with pytest.raises(ValueError, match="row"):
            scoring._compare(expected, actual, "row", counts)


def test_native_python_reference_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "ge_advisor._ge", object())
    with pytest.raises(ValueError, match="without the native wheel"):
        screens.benchmark(tmp_path / "missing.db", tmp_path / "unused")
