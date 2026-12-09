from contextlib import closing

from ge_advisor import bank_alerts, bank_snapshot, db
from ge_advisor.config import Config
from ge_advisor.engine.model import Params
from ge_advisor.web.trade_log import Snapshot


def test_alert_requires_coverage_and_uses_after_tax_proceeds(tmp_path):
    cfg = Config(db_path=tmp_path / "test.db")
    now = 1794906013
    with closing(db.connect(cfg.db_path)) as conn:
        db.migrate(conn)
        db.upsert_items(conn, [(2, "Cannonball", True, 11000, None, None, None)], now)
        bank_snapshot.save(conn, {"saved_at": now - 60, "items": [{"item_id": 2, "qty": 10}]}, now)
        recent = (now // 300 - 1) * 300
        db.upsert_buckets(conn, "5m", recent, [(2, 150.0, 20, 140.0, 20)])
        db.record_fetch(conn, "5m", recent, recent + 20, 200, 1500)
        snap = Snapshot(conn, now, cfg, Params(), frozenset())
        assert bank_alerts.find(conn, now, cfg, snap)[1] == []
        last = (now // 3600 - 3) * 3600
        for i in range(25):
            ts = last - i * 2 * 3600
            db.upsert_buckets(conn, "1h", ts, [(2, 100.0, 20, 90.0, 20)])
            db.record_fetch(conn, "1h", ts, ts + 20, 200, 1500)
        alerts = bank_alerts.find(conn, now, cfg, snap)[1]
        assert len(alerts) == 1
        assert alerts[0]["ask"] == 149 and alerts[0]["proceeds"] == 1470
        assert alerts[0]["increase"] == 0.5


def test_a_bank_alert_asks_off_a_multiple_of_50(tmp_path):
    cfg = Config(db_path=tmp_path / "test.db")
    now = 1794906013
    with closing(db.connect(cfg.db_path)) as conn:
        db.migrate(conn)
        db.upsert_items(conn, [(2, "Cannonball", True, 11000, None, None, None)], now)
        bank_snapshot.save(conn, {"saved_at": now - 60, "items": [{"item_id": 2, "qty": 10}]}, now)
        recent = (now // 300 - 1) * 300
        db.upsert_buckets(conn, "5m", recent, [(2, 151.0, 20, 140.0, 20)])
        db.record_fetch(conn, "5m", recent, recent + 20, 200, 1500)
        last = (now // 3600 - 3) * 3600
        for i in range(25):
            ts = last - i * 2 * 3600
            db.upsert_buckets(conn, "1h", ts, [(2, 100.0, 20, 90.0, 20)])
            db.record_fetch(conn, "1h", ts, ts + 20, 200, 1500)
        snap = Snapshot(conn, now, cfg, Params(), frozenset())
        (alert,) = bank_alerts.find(conn, now, cfg, snap)[1]
        # 1 gp under the 151 buyers is 150, asked as 149: 150 - 3 = 149 - 2, ten times over.
        assert (alert["ask"], alert["proceeds"]) == (149, 1470)
