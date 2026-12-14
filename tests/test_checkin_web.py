"""Private GE visits, funding and price evidence. All data here are synthetic."""

import hashlib
import json
from contextlib import closing
from zoneinfo import ZoneInfo

import pytest
from test_checkins import model
from test_ge_bridge import observation

from ge_advisor import checkin_market, db, ge_bridge
from ge_advisor.config import Config
from ge_advisor.engine import checkins
from ge_advisor.engine.filters import TRADEABLE_BOND

HOUR = checkins.HOUR
AT = 1794988800
NOW = AT + 120
ZONE = ZoneInfo("Europe/Tallinn")
ITEM = 90113


def populate(cfg):
    db.initialize_storage(cfg)
    with closing(db.market_connection(cfg)) as conn:
        db.upsert_items(conn, [(ITEM, "Example item", True, 400, None, None, None)], NOW - 3600)
        rows = [(ITEM, 110, 150, 90, 100)]
        for t in range(AT - HOUR * checkins.HISTORY, AT, HOUR):
            db.upsert_buckets(conn, "1h", t, rows, fetched_at=t + HOUR + 30)
        db.upsert_buckets(conn, "5m", AT - 300, rows, fetched_at=AT + 15)
        db.upsert_latest(conn, [(TRADEABLE_BOND, 12_345_671, NOW - 10, 12_345_670, NOW - 20)], NOW)
        db.set_poll_state(conn, "latest", ok_at=NOW)


@pytest.fixture()
def cfg(tmp_path):
    cfg = Config(db_path=tmp_path / "prices.db", checkin_dir=tmp_path / "ml")
    cfg.checkin_dir.mkdir()
    populate(cfg)
    return cfg


def empty():
    data = observation()
    data["slots"][0] = data["slots"][1] | dict(slot=0)
    data.update(saved_at=NOW - 1, inventory=[], bank_seen=NOW - 1, inventory_cash=50000)
    return data


def save(cfg, data, at=NOW):
    with closing(db.account_connection(cfg)) as conn:
        ge_bridge.save(conn, data, at)


def test_late_receipts_cannot_be_used_and_cache_key_changes(cfg):
    charts = checkin_market.Charts()
    first = charts.get(cfg, NOW, 12, 12, ("quartile",))
    assert len(first.menus) == 1 and first.count == 408
    assert first is charts.get(cfg, NOW, 12, 12, ("quartile",))
    with closing(db.market_connection(cfg)) as conn:
        db.record_fetch(conn, "1h", AT - HOUR, NOW + 10, 200, 1)
    before = charts.get(cfg, NOW, 12, 12, ("quartile",))
    assert before.count == 407 and before.last == AT - 2 * HOUR
    assert charts.get(cfg, NOW + 11, 12, 12, ("quartile",)).count == 408
    with closing(db.market_connection(cfg)) as conn, conn:
        conn.execute("DELETE FROM fetch_log WHERE endpoint='1h' AND ts>=?", (AT - 6 * HOUR,))
    with pytest.raises(checkin_market.Unavailable):
        charts.get(cfg, NOW + 11, 12, 12, ("quartile",))


def test_model_is_checked_before_scoring(tmp_path):
    p = json.dumps(model()).encode()
    digest = hashlib.sha256(p).hexdigest()
    f = tmp_path / (digest + ".json")
    f.write_bytes(p)
    assert checkin_market.weights(tmp_path, digest, NOW) == model()
    assert checkin_market.weights(tmp_path, digest, 19) is None
    f.write_bytes(p + b" ")
    assert checkin_market.weights(tmp_path, digest, NOW) is None
