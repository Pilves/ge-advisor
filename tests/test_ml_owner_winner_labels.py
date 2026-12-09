import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

pytest.importorskip("pandas")
from ml import owner_winner_labels as labels  # noqa: E402


def test_receipts_wait_for_the_whole_fifo_prefix_and_next_observation():
    clock = labels.ReceiptClock(
        [{"t_ms": t * 1000, "received_at": r} for t, r in [(40, 45), (20, 200), (30, 31)]]
    )
    assert clock.through(10) == 10
    assert clock.through(30) == 200
    assert clock.horizon(32) == 200
    assert clock.horizon(41) is None


def test_mark_requires_observed_closed_unrevised_bar():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE bucket_5m(ts,item_id,avg_low,low_vol)")
        conn.execute("CREATE TABLE fetch_log(endpoint,ts,fetched_at,http_status,n_items,revised)")
        for start, receipt, revised in [(0, 315, 0), (300, 915, 0), (600, 900, 1)]:
            conn.execute("INSERT INTO bucket_5m VALUES (?,1,55,2)", (start,))
            conn.execute(
                "INSERT INTO fetch_log VALUES ('5m',?,?,200,100,?)", (start, receipt, revised)
            )
        assert labels.closing_mark(conn, 1, 900) == (0, 55, 315)
        assert labels.closing_mark(conn, 1, 914) == (0, 55, 315)
        assert labels.closing_mark(conn, 1, 915) == (300, 55, 915)


def ticket(buys, sales, **overrides):
    at = labels.HORIZON + 100
    params = dict(
        start=100,
        observed=True,
        offer={"unobserved": 0, "item_id": 1},
        buys=buys,
        sales=sales,
        decants=[],
        forgotten=[],
        clock=labels.ReceiptClock(
            [{"t_ms": (at + lag) * 1000, "received_at": at + lag} for lag in (1, 120)]
        ),
        end=at + 300,
        market=None,
        market_last=at + 300,
        reporter=SimpleNamespace(GE_BOND=3, net=lambda price, exempt: price - 2),
        exempt=set(),
        closed_known=None,
    )
    return labels.horizon_label(**(params | overrides))


def test_partial_fifo_gain_and_residual_stock_maturity(monkeypatch):
    fill = {"ts": 101, "low_ts": None, "qty": 5, "gp": 500, "gp_known": 1}
    sale = {"sold_ts": 103, "qty": 2, "profit_gp": 40, "cost_gp": 200}
    at = 100 + labels.HORIZON
    monkeypatch.setattr(labels, "closing_mark", lambda *args: (at - 600, 92, at - 285))
    row = ticket([fill], [sale])
    assert row["label72_gp"] == 10  # 40 realized, 30 markdown on three units.
    assert row["label72_remaining_qty"] == 3
    assert row["label72_known_ts"] == at + 120
    monkeypatch.setattr(labels, "closing_mark", lambda *args: (at - 600, 115, at - 285))
    assert ticket([fill], [sale], closed_known=at + 10)["label72_gp"] == 40
    assert ticket([fill], [sale], closed_known=at + 10)["label72_known_ts"] == at + 10


def test_late_interval_and_unlogged_placement_cannot_label_a_bid():
    at = 100 + labels.HORIZON
    buy = {"ts": at + 30, "low_ts": at - 60, "basis": "offline", "qty": 1, "gp_known": 1}
    assert ticket([buy], [])["label72_censor"] == "fill interval straddles horizon"
    assert ticket([], [], observed=False)["label72_gp"] is None
