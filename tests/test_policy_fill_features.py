"""Synthetic availability and frozen-model checks. All SQLite writes are in memory."""

import sqlite3

import pytest

from ge_advisor.engine import shadow
from ml.policy_fill.features import MODEL_EPOCH, frozen_model, make_scorer

T = 1795070025
ORDER = {"placed_ts": T, "item_id": 997, "price": 100, "total": 10}


@pytest.fixture
def conn():
    conn = sqlite3.connect(":memory:")
    conn.execute("create table fetch_log(endpoint, ts, fetched_at, http_status, n_items, revised)")
    for period in ["5m", "1h"]:
        conn.execute(
            f"create table bucket_{period}(ts, item_id, avg_high, high_vol, avg_low, low_vol)"
        )
    yield conn
    conn.close()


def add(conn, period, ts, *, fetched=None, status=200, count=100, revised=0, bucket=None):
    duration = 300 if period == "5m" else 3600
    conn.execute(
        "insert into fetch_log values (?,?,?,?,?,?)",
        (period, ts, ts + duration if fetched is None else fetched, status, count, revised),
    )
    if bucket:
        conn.execute(
            f"insert into bucket_{period} values (?,?,?,?,?,?)", (ts, ORDER["item_id"], *bucket)
        )


def test_known_vintage_matches_the_frozen_reference_probe(conn):
    table = frozen_model()
    five, hour = shadow.five_starts(T)[-1], shadow.hour_starts(T)[-1]
    add(conn, "5m", five, bucket=(110.0, 100, 98.0, 17))
    add(conn, "1h", hour, bucket=(111.0, 99, 89.0, 7), revised=1)
    result = make_scorer(conn)(ORDER)
    # Calculated directly through shadow.market_features, bid_features and probability at
    # the pinned ml-work commit for these exact grid values. The whole revision predates T.
    assert table.version == "r22-owner1117"
    assert result["score"] == pytest.approx(0.2176313499266045, abs=1e-14)
    assert result["pace"] == pytest.approx(10 / (0.765 * 8.5))
    assert (result["five_known12"], result["five_traded12"], result["hour_known24"]) == (1, 1, 1)


def test_late_fetched_or_unpublished_data_does_not_enter_features_or_coverage(conn):
    f, h = shadow.five_starts(T)[-1], shadow.hour_starts(T)[-1]
    score = make_scorer(conn)
    before = score(ORDER)
    for k, kwargs in enumerate(
        (
            dict(fetched=T + 40),
            dict(fetched=T),
            dict(fetched=T + 10, revised=5),
            dict(status=500),
            dict(count=0),
            dict(fetched=f - 10_000),
        )
    ):
        add(conn, "5m", f - k * 300, bucket=(1600, 100, 90, 5000), **kwargs)
    add(conn, "1h", h, fetched=T + 300, revised=1, bucket=(1000, 10, 999, 5))
    add(conn, "5m", f + 300, fetched=T - 1, bucket=(300, 100, 99, 100))
    add(conn, "1h", h + 3600, fetched=T - 1, bucket=(300, 100, 99, 100))
    add(conn, "5m", f + 9000, bucket=(1100, 100, 500, 90000))
    assert score(ORDER) == before
    assert before["five_known12"] == before["hour_known24"] == 0
    assert before["pace"] is None


def test_boundary_and_partial_publication_use_only_contemporaneous_coverage(conn):
    start = T // 300 * 300
    order = ORDER | {"placed_ts": start + 314}
    score = make_scorer(conn)
    # A completed successful fetch may predate the nominal model availability convention.
    add(conn, "5m", start, fetched=start + 301, bucket=(110, 10, 99, 11))
    assert score(order)["five_known12"] == 0
    assert score(order | {"placed_ts": start + 315})["five_known12"] == 1
    for i in (1, 2, 3):
        add(conn, "5m", start - i * 300, count=400)
    # Three previously known, fuller buckets make the latest a suspect publication.
    assert score(order | {"placed_ts": start + 315})["five_traded12"] == 0
    conn.execute("update fetch_log set fetched_at=? where ts=?", (start + 400, start - 300))
    # A count learned later cannot contribute to the trailing-median denominator at placement.
    assert score(order | {"placed_ts": start + 315})["five_traded12"] == 1


def test_epoch_applies_to_the_decision_and_all_market_history(conn):
    with pytest.raises(ValueError):
        make_scorer(conn)(ORDER | {"placed_ts": MODEL_EPOCH - 1})
    add(conn, "5m", MODEL_EPOCH - 300, bucket=(110, 10, 99, 11))
    add(conn, "1h", MODEL_EPOCH - 3600, bucket=(110, 10, 99, 11))
    result = make_scorer(conn)(ORDER | {"placed_ts": MODEL_EPOCH + 400})
    assert result["five_known12"] == result["hour_known24"] == 0
