"""A wrong address shows a person a page with the way back; htmx and scripts keep the JSON."""

from contextlib import closing

import pytest
import test_web_trade_log as t
from fastapi.testclient import TestClient

from ge_advisor import db, screener
from ge_advisor.web.app import create_app

PAGE = {"Accept": "text/html,application/xhtml+xml"}


@pytest.fixture
def client(tmp_path):
    cfg = t.make_cfg(tmp_path / "errors.db")
    with closing(db.market_connection(cfg)) as conn:
        t.seed_market(conn)
    screener._cached = None
    with TestClient(create_app(cfg, run_ingest=False, clock=t.Clock(t.NOW))) as c:
        yield c
    screener._cached = None


@pytest.mark.parametrize(
    ("path", "status", "text"),
    [
        ("/nope", 404, "Page not found"),
        ("/items/999999999", 404, "unknown item"),
        ("/flip?budget=abc", 400, "budget must be a whole number of gp"),
        ("/flip?slots=9", 400, "Cannot show this page"),
        ("/pnl?page=0", 422, "Cannot show this page"),
    ],
)
def test_a_person_gets_a_page_with_the_way_back(client, path, status, text):
    response = client.get(path, headers=PAGE)
    assert response.status_code == status
    assert response.headers["content-type"].startswith("text/html")
    assert text in response.text
    assert 'href="/flip"' in response.text and "<nav" in response.text


@pytest.mark.parametrize("headers", [{}, {"HX-Request": "true", **PAGE}, {"Accept": "*/*"}])
def test_scripts_and_htmx_keep_the_json(client, headers):
    response = client.get("/items/999999999", headers=headers)
    assert response.status_code == 404 and response.json() == {"detail": "unknown item"}


def test_wrong_method_keeps_the_allow_header(client):
    response = client.get("/holdings/1/restore", headers=PAGE)
    assert response.status_code == 405
    assert "POST" in response.headers["allow"]


def test_a_budget_in_the_pages_own_notation_plans(client):
    assert client.get("/flip?budget=5m&slots=3", headers=PAGE).status_code == 200
