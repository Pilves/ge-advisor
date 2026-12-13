from contextlib import closing, contextmanager
from threading import Event

import test_web_trade_log as web
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import bank_snapshot, db, fu_snapshot, holding_watch
from ge_advisor.web.app import create_app
from ge_advisor.web.render_cache import Policy


@contextmanager
def blocked_renderer(client):
    cache = client.app.state.render_cache
    cache.settle()
    release = Event()
    blocked = cache.run(lambda: release.wait(15))
    try:
        yield
    finally:
        release.set()
        blocked.result(timeout=15)


def section(client, name, wait=True):
    params = {"wait": "1"} if wait else {}
    if name in ("night", "morning"):
        params["mode"] = name
    if name == "night":
        params["started"] = web.NOW
    response = client.get(f"/flip/section/{name}", params=params)
    assert response.status_code == 200
    assert (f'id="upd-{name}-' in response.text) is not wait
    return response.text


def test_watching_a_carried_item_withdraws_listing_from_cached_and_fresh_plans(tmp_path):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    slots = {
        0: ("BOUGHT", web.WHIP, 1000, 10, 10, 10000),
        1: ("SELLING", web.BOND, 1500, 3, 0, 0),
    }
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        web.bridge(conn, (clock.now, slots, [(web.WHIP, 1000)]))
        fu_snapshot.save(
            conn,
            {
                "saved_at": clock.now,
                "slots": [
                    {
                        "slot": 0,
                        "state": "BOUGHT",
                        "item_id": web.WHIP,
                        "qty": 10,
                        "price": 1000,
                        "filled": 10,
                    },
                    {
                        "slot": 1,
                        "state": "BOUGHT",
                        "item_id": web.BOND,
                        "qty": 10,
                        "price": 1000,
                        "filled": 10,
                    },
                ],
            },
            clock.now,
        )
    app = create_app(cfg, clock=clock, run_ingest=False, render_policy=Policy(wait_s=0.01))
    with TestClient(app) as client, closing(seed_connection(cfg)) as conn:

        def fu_rows():
            return (
                client.get("/flip")
                .text.split('id="snapshot-sells"', 1)[1]
                .split("</details>", 1)[0]
            )

        assert "List at" in web.row(section(client, "sell"), "held", web.WHIP)
        assert "<td>Abyssal whip</td>" in fu_rows()
        assert web.row(section(client, "overnight"), "hold", web.WHIP)
        for name, key in (("morning", "sod"), ("night", "eos")):
            assert f'id="{key}-held-{web.WHIP}"' in section(client, name)

        def check_watch(wait):
            sell = section(client, "sell", wait)
            assert web.row(sell, "held", web.WHIP) is None
            assert "Collect 10" in web.row(sell, "slot", 0) and not web.copied(
                web.row(sell, "slot", 0)
            )
            assert "Old school bond" in web.row(sell, "slot", 1)
            assert f'id="watch-{web.WHIP}"' in sell and "× 1,000" in sell
            watch = sell.split(f'id="watch-{web.WHIP}"', 1)[1].split("</li>", 1)[0]
            # The slot's buy was first seen already bought, so its cost is unknown.
            assert "cost unknown" in watch and "market 1,099" in watch
            assert 'data-next="review"' not in sell
            fu = fu_rows()
            assert "<td>Abyssal whip</td>" not in fu and "<td>Old school bond</td>" in fu
            assert not web.row(section(client, "overnight", wait), "hold", web.WHIP)
            for name, key in (("morning", "sod"), ("night", "eos")):
                plan = section(client, name, wait)
                assert f'id="{key}-held-{web.WHIP}"' not in plan
                collect = plan.split(f'id="{key}-collect-0"', 1)[1].split("</tr>", 1)[0]
                assert "10 bought" in collect and "then list" not in collect
                assert f'id="{key}-sell-1"' in plan
                assert "1 to list" not in plan

        with blocked_renderer(client):
            holding_watch.save(conn, web.WHIP, clock.now, cfg)
            check_watch(False)
            # Reversing the watch before a render must leave the original quote available. The
            # section waits for the worker to confirm the release.
            holding_watch.release(conn, web.WHIP)
            assert client.get("/flip/section/sell").status_code == 204
            restored = client.get("/flip").text
            assert f'id="watch-{web.WHIP}"' not in restored
            assert "List at" in web.row(restored, "held", web.WHIP)
            holding_watch.save(conn, web.WHIP, clock.now, cfg)
        check_watch(True)


def test_banked_watch_with_confirmed_recovery_is_review_only(tmp_path):
    cfg = web.make_cfg(tmp_path / "bank.db")
    clock = web.Clock(web.NOW)
    both = (web.WHIP, web.TBOW)

    def prices(conn, interval, ts, gp):
        db.upsert_buckets(conn, interval, ts, [(i, gp, 20, gp - 10, 20) for i in both])
        db.record_fetch(conn, interval, ts, ts + 20, 200, 1500)

    with closing(seed_connection(cfg)) as conn:
        web.bridge(conn, (clock.now, {}, []))
        bank_snapshot.save(
            conn,
            {"saved_at": clock.now, "items": [{"item_id": i, "qty": 10_000} for i in both]},
            clock.now,
        )
        last = (clock.now // 3600 - 3) * 3600
        for i in range(25):
            prices(conn, "1h", last - i * 2 * 3600, 100)
        for i in range(4, 0, -1):
            prices(conn, "5m", web.T - i * web.M5, 150)

    app = create_app(
        cfg, clock=clock, run_ingest=False, render_policy=Policy(wait_s=0.01, previous_s=1200)
    )
    with TestClient(app) as client, closing(seed_connection(cfg)) as conn:
        original = section(client, "bank")
        assert all(web.row(original, "bank", item) for item in both)
        assert 'id="holding-reviews"' not in section(client, "sell")
        with blocked_renderer(client):
            holding_watch.save(conn, web.WHIP, clock.now, cfg)
            bank = section(client, "bank", False)
            assert not web.row(bank, "bank", web.WHIP) and web.row(bank, "bank", web.TBOW)
            sell = section(client, "sell", False)
            assert 'id="kept-for-later"' in sell and 'data-next="review"' not in sell
            assert "× 10,000 in bank" in sell
            watch = sell.split(f'id="watch-{web.WHIP}"', 1)[1].split("</li>", 1)[0]
            assert "cost unknown" in watch and "market 149" in watch  # no logged buy
            prices(conn, "5m", web.T + web.M5, 170)
            clock.now += 2 * web.M5
            assert 'data-next="review"' not in section(client, "sell", False)
            prices(conn, "5m", web.T + 2 * web.M5, 170)
            clock.now += web.M5
            sell = section(client, "sell", False)
            assert 'data-next="review"' in sell and "150 → 170" in sell
        sell = section(client, "sell")
        assert 'data-next="review"' in sell and web.row(sell, "held", web.WHIP) is None
        bank = section(client, "bank")
        assert not web.row(bank, "bank", web.WHIP) and web.row(bank, "bank", web.TBOW)


def test_warming_then_watching_a_bank_item_never_records_a_hidden_sale(tmp_path):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    with closing(seed_connection(cfg)) as conn, conn:
        web.seed_market(conn)
        web.bridge(conn, (clock.now, {}, []))
        bank_snapshot.save(
            conn,
            {"saved_at": clock.now, "items": [{"item_id": web.WHIP, "qty": 10_000}]},
            clock.now,
        )
        conn.execute("UPDATE bucket_1h SET avg_high=800 WHERE item_id=?", (web.WHIP,))

    app = create_app(
        cfg, clock=clock, run_ingest=False, render_policy=Policy(warm=True, wait_s=0.01)
    )
    with TestClient(app) as client, closing(seed_connection(cfg)) as conn:
        with blocked_renderer(client):
            holding_watch.save(conn, web.WHIP, clock.now, cfg)
            assert not web.row(section(client, "bank", False), "bank", web.WHIP)
            assert not conn.execute("SELECT 1 FROM shown_sells").fetchone()
        holding_watch.release(conn, web.WHIP)
        assert web.row(section(client, "bank"), "bank", web.WHIP)
        sells = conn.execute("SELECT item_id, price, qty FROM shown_sells WHERE panel='bank'")
        assert [tuple(row) for row in sells] == [(web.WHIP, 1099, 10_000)]
