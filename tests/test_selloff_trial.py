import json

import pytest

pytest.importorskip("sklearn")
from ml.selloff_trial import projection, seal


def test_forecast_is_complete_and_one_use(tmp_path):
    path = tmp_path / "forecasts" / "1800.json"
    with pytest.raises(TimeoutError):
        seal(path, {"value": "late"}, deadline=1800, clock=lambda: 1800)
    assert list(path.parent.iterdir()) == []
    seal(path, {"value": "before"}, deadline=1800, clock=lambda: 1799)
    with pytest.raises(FileExistsError):
        seal(path, {"value": "replacement"})
    assert json.loads(path.read_bytes()) == {"value": "before"}


def test_ui_projects_early_watch_even_when_outside_top_ten():
    rows = [{"item_id": i} for i in range(11)]
    rows[-1].update(
        onset_watch=True,
        reference_gp=1000.0,
        low_p50_gp=991,
        low_p10_gp=941,
        onset_probability=0.12,
        onset_item_baseline=0.09,
    )
    saved = {"as_of": 1800, "rows": rows}
    public = projection(saved)
    assert len(public["rows"]) == 10
    assert public["early_watch"]["item_id"] == 10
    assert len(saved["rows"]) == 11
    assert "early_watch" not in saved
    rows[0]["onset_watch"] = True
    with pytest.raises(ValueError, match="Only one"):
        projection(saved)


def test_price_slice_rejects_private_stores_and_excludes_older_rows(tmp_path):
    import sqlite3
    from contextlib import closing

    from ge_advisor import db
    from ge_advisor.config import Config
    from ml.selloff_slice import recent_market
    from ml.snapshots import open_snapshot

    now = 1_800_000_000
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    with closing(db.market_connection(cfg)) as market, market:
        for ts in (now - 9 * 3600, now - 600):
            db.upsert_buckets(market, "5m", ts, [(1, 102, 3, 100, 7)], fetched_at=ts + 315)
    with pytest.raises(ValueError, match="shared market"):
        recent_market(db.account_path(cfg), now)
    cropped = tmp_path / "recent.db"
    cropped.write_bytes(recent_market(cfg.db_path, now))
    with open_snapshot(cropped, market_only=True) as conn:
        assert conn.execute("SELECT ts FROM bucket_5m").fetchone()[0] == now - 600
        assert conn.execute("SELECT count(*) FROM bucket_5m").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError, match="no such table"):
            conn.execute("SELECT * FROM event_offers")


def test_execution_slice_keeps_only_catalogue_known_by_decision(tmp_path):
    from contextlib import closing

    from ge_advisor import db
    from ge_advisor.config import Config
    from ml.selloff_slice import recent_market
    from ml.snapshots import open_snapshot

    ts = 1_800_000_000
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    with closing(db.market_connection(cfg)) as conn, conn:
        conn.executemany(
            "INSERT INTO items(item_id,name,members,buy_limit,updated_at) VALUES(?,?,1,10,?)",
            [(1, "Known", ts - 1), (2, "Later", ts)],
        )
        conn.commit()
        old = ts - 11 * 3600
        db.upsert_buckets(conn, "5m", old, [(1, 102, 3, 100, 7)], fetched_at=old + 315)
    for flag in (False, True):
        dest = tmp_path / f"price-slice-{flag}.db"
        dest.write_bytes(recent_market(cfg.db_path, ts, execution_inputs=flag))
        with open_snapshot(dest, market_only=True) as conn:
            items = [row[0] for row in conn.execute("SELECT item_id FROM items")]
            buckets = [row[0] for row in conn.execute("SELECT ts FROM bucket_5m")]
            assert items == ([1] if flag else [])
            assert buckets == ([old] if flag else [])
