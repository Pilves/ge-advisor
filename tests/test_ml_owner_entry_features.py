import sqlite3
from contextlib import closing

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ge_advisor import db  # noqa: E402
from ge_advisor.config import Config  # noqa: E402
from ml import owner_entry_features as entry  # noqa: E402

TS = 1796515230
ITEM = 999901


def market_fixture(tmp_path, *, mutate=None):
    market = tmp_path / "market.db"
    db.initialize_storage(Config(db_path=market))
    grid = entry._window(TS)
    with closing(sqlite3.connect(market)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        for u in range(grid.start - 24 * 300, grid.stop + 300, 300):
            conn.execute("INSERT INTO fetch_log VALUES ('5m',?,?,200,100,0)", (u, u + 315))
        for t in (grid[0], grid[18], grid[23], grid.stop):
            low, lv, high, hv = {
                grid[0]: (100, 4, 140, 5),
                grid[18]: (110, 2, 145, 3),
                grid[23]: (90, 8, 151, 2),
                # A subsequent large print must never change this decision's data.
                grid.stop: (10000, 50_000, 99_999, 30000),
            }[t]
            conn.execute("INSERT INTO bucket_5m VALUES (?,?,?,?,?,?)", (t, ITEM, high, hv, low, lv))
        if mutate:
            mutate(conn, grid)
        conn.commit()
    return market


def issued(**values):
    return pd.DataFrame([dict(ts=TS, item_id=ITEM, bid=100, qty=4) | values])


def test_volume_weighted_asof_prices_tax_size_and_sparse_item_data(tmp_path):
    market = market_fixture(tmp_path)
    rows = pd.concat([issued(), issued(), issued(item_id=100)])
    out = entry.build(rows, market).set_index("item_id")
    assert len(out) == 2 and list(out.loc[100, list(entry.FEATURES)].dropna()) == []
    assert out.loc[100, "feature_censor_reason"] == "insufficient_item_prints"
    r = out.loc[ITEM]
    assert r.features_ok and r.covered_buckets == 24 and r.latest_receipt_ts < TS
    assert (r.buyer_volume_2h, r.seller_volume_2h) == (10, 14)
    assert r.buyer_vwap_2h == pytest.approx((140 * 5 + 145 * 3 + 151 * 2) / 10)
    expected_low = (100 * 4 + 110 * 2 + 90 * 8) / 14
    assert r.seller_vwap_2h == pytest.approx(expected_low)
    assert r.net_margin_fraction == pytest.approx((143 - 2) / 100 - 1)
    assert r.bid_discount_fraction == pytest.approx(1 - 100 / expected_low)
    assert r.spread_fraction == pytest.approx(r.buyer_vwap_2h / expected_low - 1)
    assert (r.buyer_flow_per_order, r.seller_flow_per_order) == (2.5, 3.5)
    assert r.seller_move_30m == pytest.approx(((110 * 2 + 90 * 8) / 10) / 100 - 1)


def test_late_backfill_future_revision_and_current_partial_have_separate_asof_counts(tmp_path):
    def mutate(conn, grid):
        for u, col, value in [
            (grid[0], "fetched_at", TS),
            (grid[1], "revised", 1),
            (grid[2], "n_items", 1),
            (grid[3], "http_status", 503),
        ]:
            conn.execute(f"UPDATE fetch_log SET {col}=? WHERE ts=?", (value, u))
        # A future revision and price must appear missing rather than signal the future revision.
        conn.execute("UPDATE fetch_log SET revised=7,fetched_at=? WHERE ts=?", (TS + 1, grid[4]))

    out = entry.build(issued(), market_fixture(tmp_path, mutate=mutate)).iloc[0]
    assert not out.features_ok
    assert (out.missing_buckets, out.revised_buckets, out.suspect_buckets, out.failed_buckets) == (
        2,
        1,
        1,
        1,
    )
    assert out.covered_buckets == 19 and out.feature_censor_reason == "incomplete_market_window"
    assert out[list(entry.FEATURES)].isna().all()


def test_exclusive_grid_and_missing_short_or_old_trades():
    previous = TS // 300 * 300 - 300
    assert entry._window(previous + 315)[-1] == previous - 300
    assert entry._window(previous + 316)[-1] == previous
