from fastapi.testclient import TestClient

from ge_advisor import db
from ge_advisor.config import Config
from ge_advisor.web.app import create_app


def test_snapshot_is_read_only_and_rejects_invalid_or_older_updates(tmp_path):
    cfg = Config(db_path=tmp_path / "test.db")
    now = 1794906000
    payload = {
        "saved_at": now - 60,
        "slots": [
            {"slot": 0, "item_id": 2, "state": "BUYING", "qty": 10, "filled": 3, "price": 100},
        ],
    }
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: now)) as client:
        with db.market_connection(cfg) as conn:
            db.upsert_items(conn, [(2, "Cannonball", True, 11000, None, None, None)], now)
        url = "/integration/flipping-utilities"
        assert client.post(url, json=payload).status_code == 403
        assert client.post(url, json=payload, headers={"HX-Request": "true"}).status_code == 200
        sells = client.get("/flip").text.split('id="snapshot-sells"', 1)[1].split("</details>")[0]
        assert '<td>Cannonball</td><td class="n">3</td><td class="n">100</td>' in sells
        bad = {"saved_at": now, "slots": [payload["slots"][0] | {"filled": 11}]}
        assert client.post(url, json=bad, headers={"HX-Request": "true"}).status_code == 422
        old = {"saved_at": now - 120, "slots": []}
        assert client.post(url, json=old, headers={"HX-Request": "true"}).status_code == 200
        with db.account_connection(cfg) as conn:
            assert conn.execute("SELECT saved_at FROM fu_snapshot").fetchone()[0] == now - 60
            assert conn.execute("SELECT count(*) FROM event_offers").fetchone()[0] == 0
            assert conn.execute("SELECT count(*) FROM event_fills").fetchone()[0] == 0


def test_recent_buys_show_sell_guidance_without_creating_ledger_entries(tmp_path):
    cfg = Config(db_path=tmp_path / "test.db")
    now = [1794906000]
    payload = {
        "saved_at": now[0] - 60,
        "slots": [
            {"slot": 0, "item_id": 2, "state": "BOUGHT", "qty": 10, "filled": 10, "price": 100},
            {"slot": 1, "item_id": 3, "state": "SOLD", "qty": 4, "filled": 4, "price": 200},
        ],
    }
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: now[0])) as client:
        with db.market_connection(cfg) as conn:
            db.upsert_items(conn, [(2, "Cannonball", True, 11000, None, None, None)], now[0])
        assert (
            client.post(
                "/integration/flipping-utilities", json=payload, headers={"HX-Request": "true"}
            ).status_code
            == 200
        )
        page = client.get("/flip").text
        sells = page.split('id="snapshot-sells"', 1)[1].split("</details>", 1)[0]
        # Bought 10 at 100; break-even 102 after tax; no current sell price to suggest.
        assert (
            '<td>Cannonball</td><td class="n">10</td><td class="n">100</td>'
            '<td class="n">102</td><td class="n">–</td>' in sells
        )
        assert sells.count("<tr><td>") == 1  # the SOLD slot is not something to sell again
        with db.account_connection(cfg) as conn:
            assert conn.execute("SELECT count(*) FROM event_offers").fetchone()[0] == 0
            assert conn.execute("SELECT count(*) FROM event_fills").fetchone()[0] == 0
        now[0] += 301
        assert 'id="snapshot-sells"' not in client.get("/flip").text
