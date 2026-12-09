"""Prospective orders must use sealed terms and only published, elapsed market windows."""

import json
from contextlib import closing

import pytest

from ge_advisor import db

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import selloff_order_trial as trial  # noqa: E402

T = (trial.MODEL_EPOCH // 1800 + 32) * 1800
ITEM = 987654  # synthetic


def _seed(path):
    with closing(db.connect(path)) as c:
        db.migrate(c)
        c.execute(
            "INSERT INTO items(item_id,name,members,buy_limit,updated_at) VALUES (?,?,?,?,?)",
            (ITEM, "Synthetic item", 1, 4, T - 600),
        )
        c.commit()
        for k in range(-40, 72):
            low = 1940 if k > 0 else 2000
            db.upsert_buckets(
                c, "5m", T + 300 * k, [(ITEM, 2000, 200, low, 200)], fetched_at=T + 300 * k + 315
            )
        c.commit()


def _record(path, item=ITEM):
    picks = [{"item_id": item, "reference_gp": 2000, "onset_watch": True}]
    orders = trial.snapshot_orders(path, T, picks, now=T - 10)
    return json.loads(json.dumps({"ts": T, "orders": orders}, allow_nan=False))


def test_issue_preserves_terms_and_sets_aside_late_vintage_and_unpublished_bucket(tmp_path):
    path = tmp_path / "market.db"
    _seed(path)
    with closing(db.connect(path)) as c, c:
        c.execute("UPDATE fetch_log SET fetched_at=? WHERE ts=?", (T - 10, T - 600))
    order = _record(path)["orders"][0]
    assert (order["bid"], order["ask"], order["qty"], order["limit_updated_at"]) == (
        1940,
        2000,
        4,
        T - 600,
    )
    assert order["onset_watch"] is True and len(order["history"]) == 12
    assert order["history"][-2] == [[2000, 200], [2000, 200]]
    assert order["history"][-1] == [None, None]
    with closing(db.connect(path)) as c, c:
        c.execute("UPDATE items SET updated_at=?", (T + 100,))
    assert _record(path)["orders"][0]["qty"] is None


def test_settlement_waits_for_clock_keeps_sealed_size_and_replays_known_tax(tmp_path):
    path = tmp_path / "market.db"
    _seed(path)
    record = _record(path)
    with closing(db.connect(path)) as c, c:
        c.execute("UPDATE items SET buy_limit=3000, updated_at=?", (T + 900,))
    assert trial.settle_orders(path, record, now=T + 2 * 3600) == []
    after_two = trial.settle_orders(path, record, now=T + 2 * 3600 + 16)
    assert [(r["hours"], r["touch"]) for r in after_two] == [(2, 0.5), (2, 1)]
    assert all(r["strict_pnl_gp"] == 80 and r["qty"] == r["bought"] == 4 for r in after_two)
    after_six = trial.settle_orders(path, record, now=T + 6 * 3600 + 16)
    assert [r["valid_market_buckets"] for r in after_six] == [24, 24, 72, 72]
    assert all("history" not in r and r["onset_watch"] for r in after_six)
    assert json.loads(json.dumps(after_six, allow_nan=False)) == after_six
    with pytest.raises(ValueError, match="sealed"):
        trial.settle_orders(path, {**record, "ts": T + 1800}, now=T + 8 * 3600)


def test_uncertain_future_revisions_and_missing_limit_remain_unknown(tmp_path):
    path = tmp_path / "market.db"
    _seed(path)
    record = _record(path)
    with closing(db.connect(path)) as c, c:
        c.execute("UPDATE fetch_log SET fetched_at=? WHERE ts=?", (T + 9 * 3600, T + 300))
    revised = trial.settle_orders(path, record, now=T + 6 * 3600 + 16)
    assert all(r["strict_pnl_gp"] is None and r["uncertain_active_buckets"] == 1 for r in revised)
    unsized = trial.settle_orders(path, _record(path, ITEM + 1), now=T + 6 * 3600 + 16)
    assert len(unsized) == 4
    assert all(r["status"] == "unsized" and r["bought"] is None for r in unsized)
    assert all(r["pnl_lower_gp"] < 0 < r["pnl_upper_gp"] for r in unsized)
