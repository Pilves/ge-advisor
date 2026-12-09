from fastapi.testclient import TestClient

from ge_advisor import db
from ge_advisor.config import Config
from ge_advisor.web.app import create_app


def test_bank_snapshot_is_validated_and_separate_from_ledger(tmp_path):
    cfg = Config(db_path=tmp_path / "test.db")
    now = 1794906000
    payload = {"saved_at": now - 60, "items": [{"item_id": 2, "qty": 250}]}
    headers = {"HX-Request": "true"}
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: now)) as client:
        with db.market_connection(cfg) as conn:
            db.upsert_items(conn, [(2, "Cannonball", True, 11000, None, None, None)], now)
        url = "/integration/bank-memory"
        assert client.post(url, json=payload).status_code == 403
        assert client.post(url, json=payload, headers=headers).status_code == 200
        assert (
            client.post(
                url, json={**payload, "items": payload["items"] * 2}, headers=headers
            ).status_code
            == 422
        )
        assert (
            client.post(url, json={"saved_at": now - 120, "items": []}, headers=headers).status_code
            == 200
        )
        page = client.get("/positions").text
        assert "Cannonball" in page and "250" in page
        item_href = "/items/2?back=%2Fpositions%23bank-2"
        assert f'href="{item_href}"' in page and 'id="bank-2"' in page
        assert 'href="/positions#bank-2">Back to Items &amp; bank</a>' in client.get(item_href).text
        assert "not automatically matched" in page
        with db.account_connection(cfg) as conn:
            assert conn.execute("SELECT saved_at FROM bank_snapshot").fetchone()[0] == now - 60
            assert conn.execute("SELECT count(*) FROM event_offers").fetchone()[0] == 0
            assert conn.execute("SELECT count(*) FROM event_fills").fetchone()[0] == 0


def test_bank_sale_estimates_use_recent_prices_and_tax(tmp_path):
    cfg = Config(db_path=tmp_path / "test.db")
    now = 1794906013
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: now)) as client:
        with db.market_connection(cfg) as conn:
            db.upsert_items(conn, [(2, "Cannonball", True, 11000, None, None, None)], now)
            ts = (now // 300 - 1) * 300
            db.upsert_buckets(conn, "5m", ts, [(2, 1100.0, 20, 1000.0, 20)])
            db.record_fetch(conn, "5m", ts, ts + 20, 200, 1500)
        response = client.post(
            "/integration/bank-memory",
            headers={"HX-Request": "true"},
            json={"saved_at": now - 60, "items": [{"item_id": 2, "qty": 250}]},
        )
        assert response.status_code == 200
        page = client.get("/positions").text
        assert "1,099 gp" in page
        assert "269,500 gp" in page
        assert "purchase cost is unknown" in page
