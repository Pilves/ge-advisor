"""Private GE visits, funding and price evidence. All data here are synthetic."""

import hashlib
import json
from contextlib import closing
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from test_checkins import model
from test_ge_bridge import observation

from ge_advisor import checkin_account, checkin_market, db, ge_bridge, ignore_list, membership
from ge_advisor.accounts import DEVICE_COOKIE, Registry
from ge_advisor.config import Config
from ge_advisor.engine import checkins
from ge_advisor.engine.filters import TRADEABLE_BOND
from ge_advisor.web import checkins as web
from ge_advisor.web.app import create_app
from ge_advisor.web.public import create_public_app, provision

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


def test_schedule_crosses_midnight_and_uses_actual_summer_time():
    def at(d, h):
        return int(datetime.fromisoformat(d).replace(hour=h, minute=2, tzinfo=ZONE).timestamp())

    visits = web.schedule(at("2026-11-18", 10), ZONE, web.SCHEDULES["lunch"])
    assert (visits["buy"], visits["sell"]) == (4, 8)
    assert web.schedule(at("2026-11-18", 11), ZONE, (10, 14, 22))["first"] == "Today 22:00"
    assert web.schedule(at("2026-11-18", 22), ZONE, (10, 22))["first"] == "Tomorrow 10:00"
    assert web.schedule(at("2026-10-24", 22), ZONE, (10, 22))["buy"] == 13
    assert web.schedule(at("2027-03-27", 22), ZONE, (10, 22))["buy"] == 11


def test_cold_chart_and_no_account_or_stale_data_cannot_supply_live_bids(cfg):
    with TestClient(create_app(cfg, clock=lambda: NOW, run_ingest=False)) as c:
        home = c.get("/check-ins")
        assert home.status_code == 200 and "Live offers paused" in home.text
        assert 'data-copy="' not in home.text and 'data-item="' not in home.text
        demo = c.get("/check-ins?preview=50k&method=agreement")
        assert demo.status_code == 200 and "Paper preview" in demo.text
        assert f'data-item="{ITEM}"' in demo.text and 'data-copy="' not in demo.text
        assert "tested model is unavailable" in demo.text
        assert demo.headers["Cache-Control"] == "private, no-store"
        assert c.post("/check-ins").status_code == 405
        for bad in ["?preview=-1", "?preview=none", "?preview=0", "?layout=x", "?method=random"]:
            assert c.get("/check-ins" + bad).status_code == 422
        save(cfg, empty())
        live = c.get("/check-ins")
        assert "52,000 GP" in live.text and 'data-copy="90"' in live.text
        assert "Paper preview ·" not in live.text
        with closing(db.account_connection(cfg)) as conn:
            ignore_list.add(conn, ITEM, NOW)
        assert f'data-item="{ITEM}"' not in c.get("/check-ins").text
        with closing(db.market_connection(cfg)) as conn:
            db.set_poll_state(conn, "latest", ok_at=NOW - 500)
        paused = c.get("/check-ins?preview=14m")
        assert paused.status_code == 503 and 'data-item="' not in paused.text


def test_account_is_reloaded_after_every_placement(cfg):
    save(cfg, empty())
    data = observation()
    data["slots"][0].update(item_id=ITEM, qty=22, price=90, filled=0, spent=0)
    data.update(saved_at=NOW, bank_seen=NOW - 3601, inventory_cash=1200, inventory=[])
    save(cfg, data)
    charts = checkin_market.Charts()
    chart = charts.get(cfg, NOW, 12, 12, ("quartile",))
    with closing(db.account_connection(cfg)) as conn:
        a = checkin_account.account(conn, NOW, chart, "quartile")
        assert a.free == 7 and a.cash == 1200 and a.bank is None and a.capital == 3180
        assert a.tasks[0]["action"] == "Leave bid"
        assert ITEM in a.excluded and not checkin_account.buy_plan(chart, a, "rule", None)
        offline = checkin_account.account(conn, NOW + 181, chart, "quartile")
        assert offline.reason and not offline.tasks
        assert not checkin_account.buy_plan(chart, offline, "rule", None)
        assert checkin_account.buy_plan(chart, offline, "rule", None, preview=1200)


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


def test_tax_on_a_loss_and_unknown_or_untradeable_inventory(cfg):
    chart = checkin_market.Charts().get(cfg, NOW, 12, 12, ("quartile",))
    assert checkin_account.sale(chart, "quartile", ITEM, 3, 389) == dict(
        ask=110, floor=132, profit=-65
    )
    assert checkin_account.sale(chart, "quartile", ITEM, 3, None)["profit"] is None
    assert checkin_account.sale(chart, "quartile", TRADEABLE_BOND, 1, 1)["ask"] is None


def test_membership_saved_bundle_and_unknown_profit(cfg):
    with closing(db.account_connection(cfg)) as conn, conn:
        a = checkin_account.benchmark(conn, NOW, 2)
        assert a["days"] == 14 and a["daily"] == 881834 and a["net"] is None
        plan = membership.configure(conn, None, NOW, ZONE, date(2027, 1, 1), 3, 2)
        membership.save(conn, plan)
        b = checkin_account.benchmark(conn, NOW, 3)
        assert b["days"] == 45 and b["per_visit"] == (12_345_671 + 44) // 45
        assert b["renewal"]["missing"] == 1
        assert checkin_account.benchmark(conn, NOW + 901, 3)["daily"] is None


def test_model_is_checked_before_scoring(tmp_path):
    p = json.dumps(model()).encode()
    digest = hashlib.sha256(p).hexdigest()
    f = tmp_path / (digest + ".json")
    f.write_bytes(p)
    assert checkin_market.weights(tmp_path, digest, NOW) == model()
    assert checkin_market.weights(tmp_path, digest, 19) is None
    f.write_bytes(p + b" ")
    assert checkin_market.weights(tmp_path, digest, NOW) is None


def test_public_access_requires_the_specific_opted_in_account(cfg):
    origin = "https://game.test"
    registry = Registry(
        cfg.db_path.parent / "registry.db", provision=lambda store: provision(cfg, store)
    )
    registry.initialize()
    a, _ = registry.connect("1" * 64)
    b, _ = registry.connect("2" * 64)
    store = registry.device(a)
    label = hashlib.sha256(("check-ins/v1/" + store).encode()).hexdigest()
    flag = Path(cfg.checkin_dir) / "accounts" / label
    flag.parent.mkdir()
    flag.touch()
    app = create_public_app(cfg, registry=registry, origin=origin, clock=lambda: NOW)
    with TestClient(app, base_url=origin, follow_redirects=False) as c:
        assert c.get("/check-ins").status_code in (303, 401)
        good = {"Cookie": f"{DEVICE_COOKIE}={a}"}
        bad = {"Cookie": f"{DEVICE_COOKIE}={b}"}
        assert c.get("/check-ins", headers=bad).status_code == 404
        assert "/check-ins" not in c.get("/connect", headers=bad).text
        live = c.get("/check-ins", headers=good)
        assert live.status_code == 200 and "Synced account" in live.text
        assert 'id="ge-sync-access"' in live.text
        assert c.get("/check-ins?preview=50k", headers=bad).status_code == 404


def test_http_model_selection_standing_order_and_digest_fallback(cfg, monkeypatch):
    weights = model()
    for head in weights["heads"].values():
        head.update(trees=[[[0]]] * 96)
    weights["heads"]["upside"]["base"] = 0.8
    encoded = json.dumps(weights).encode()
    digest = hashlib.sha256(encoded).hexdigest()
    monkeypatch.setattr(web, "WEIGHTS", digest)
    path = cfg.checkin_dir / (digest + ".json")
    path.write_bytes(encoded)
    with closing(db.market_connection(cfg)) as conn, conn:
        conn.execute("UPDATE items SET buy_limit=45 WHERE item_id=?", (ITEM,))
    save(cfg, empty() | {"inventory_cash": 100000})
    with TestClient(create_app(cfg, clock=lambda: NOW, run_ingest=False)) as c:
        home = c.get("/check-ins")
        assert home.status_code == 200 and digest[:12] in home.text
        assert 'value="agreement" selected' in home.text
        assert 'value="spare" selected' in home.text
        assert 'data-copy="135"' in home.text
        assert "45 per 4h" in home.text
        assert 'data-copy="45"' in c.get("/check-ins?sizing=single").text
        assert 'data-copy="135"' not in c.get("/check-ins?sizing=single").text
        assert c.get("/check-ins?sizing=unsupported").status_code == 422
        path.write_bytes(b"{}")
        fall = c.get("/check-ins")
        assert fall.status_code == 200 and "tested model is unavailable" in fall.text
        assert 'value="rule" selected' in fall.text
        assert digest[:12] not in fall.text


def test_offer_opening_time_rules_out_reused_slot_and_early_cancel(cfg):
    stamp = NOW - 5 * HOUR
    old = observation()
    old.update(saved_at=stamp, bank_seen=stamp, inventory=[])
    old["slots"][0].update(item_id=ITEM, qty=310, filled=0, spent=0)
    save(cfg, old, stamp)
    old.update(saved_at=NOW, bank_seen=NOW)
    save(cfg, old)
    chart = checkin_market.Charts().get(cfg, NOW, 12, 12, ("quartile",))
    with closing(db.account_connection(cfg)) as conn:

        def at(due):
            account = checkin_account.account(
                conn, NOW, chart, "quartile", deadline=lambda first: first + due
            )
            return account.tasks[0]

        assert at(12 * HOUR)["action"] == "Leave bid"
        assert at(4 * HOUR)["action"] == "Cancel rest and collect"
        opened = conn.execute("SELECT * FROM offer_lifecycles WHERE state='OPEN'").fetchone()
        assert checkin_account.slot_age(opened, old["slots"][0] | {"price": 91}, NOW) is None
        assert checkin_account.slot_age(opened, old["slots"][0] | {"state": "SELLING"}, NOW) is None


def test_multiple_slot_actions_respect_the_sale_reservation_and_cash(cfg):
    data = empty()
    data["slots"][0].update(state="BOUGHT", item_id=ITEM, qty=4, filled=4, spent=360, price=90)
    data["slots"][1].update(
        state="SOLD", item_id=ITEM + 1, qty=100, filled=100, spent=50000, price=500
    )
    save(cfg, data)
    chart = checkin_market.Charts().get(cfg, NOW, 12, 12, ("quartile",))
    with closing(db.account_connection(cfg)) as conn:
        account = checkin_account.account(conn, NOW, chart, "quartile")
        assert [x["action"] for x in account.tasks] == ["Collect and refresh"] * 2
        assert account.cash == account.capital == 52_000
        assert account.free == 6 and {ITEM, ITEM + 1} <= account.excluded
        assert not checkin_account.buy_plan(chart, account, "rule", None)


def test_recent_oversized_bids_use_real_sales_include_unfilled_and_keep_previews_separate(cfg):
    import test_ge_events as history

    from ge_advisor import ge_events

    with closing(db.market_connection(cfg)) as conn:
        db.upsert_items(conn, [(history.ITEM, "Test item", True, 70, None, None, None)], NOW - 3600)
    with closing(db.account_connection(cfg)) as conn:
        events = history.partial_buy_cancelled() + history.quick_sale(60)
        events += [
            history.offer_event(kind, t, 3, "buy", history.ITEM, 923, 330, 0, 0)
            for t, kind in [(150, "placed"), (180, "cancelled"), (195, "cleared")]
        ]
        ge_events.save(conn, history.batch(events), history.NOW)
        zero, first = checkin_account.standing_history(conn, NOW)
        assert zero["done"] == 0 and zero["ended"] == "cancelled" and zero["profit"] is None
        assert first["done"] == first["sold"] == 40
        assert first["profit"] == 4080
        assert not checkin_account.standing_history(conn, NOW + 14 * 86400)
    with TestClient(create_app(cfg, clock=lambda: NOW, run_ingest=False)) as c:
        home = c.get("/check-ins")
        assert "40 / 4,334 bought" in home.text and "0 / 330 bought" in home.text
        assert "4,080 GP after tax" in home.text
        assert "40 / 4,334 bought" not in c.get("/check-ins?preview=25k").text
