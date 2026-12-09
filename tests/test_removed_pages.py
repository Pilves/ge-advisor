"""The hand-entry pages are gone: their URLs 404 and no remaining page links or posts to them."""

import re
from contextlib import closing

import pytest
import test_web_trade_log as t
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import ge_bridge, screener
from ge_advisor.web.app import create_app
from ge_advisor.web.cockpit import SECTIONS

REMOVED = ("/offers", "/fills", "/pnl/ledger", "/pnl/cash", "/settings", "/import", "/items/search")
REMOVED_GETS = [
    "/offers",
    "/fills",
    "/fills?show=all",
    "/pnl/ledger",
    "/import",
    "/import/review/1",
    "/settings",
    "/items/search?item=Abyssal",
]
REMOVED_POSTS = [
    "/offers/place",
    "/offers/manual",
    "/offers/1/fill",
    "/offers/1/fill-all",
    "/offers/1/cancel",
    "/offers/1/reconcile",
    "/fills/1/price",
    "/pnl/cash",
    "/settings",
    "/settings/opening",
    "/import",
    "/import/review/1/retry",
]
PAGES = [
    "/flip",
    "/flip?mode=night",
    "/flip?mode=morning",
    "/flip?open=overnight",
    *(f"/flip/section/{name}" for name in SECTIONS),
    "/pnl",
    "/market",
    "/market?view=watchlist",
    "/positions",
    "/calibration",
    "/quality",
    f"/items/{t.WHIP}",
    f"/items/{t.WHIP}?mode=overnight",
]
LINK = re.compile(r'\b(?:href|action|hx-get|hx-post)="([^"]*)"')


@pytest.fixture(scope="module", params=["no bridge", "live bridge"])
def client(request, tmp_path_factory):
    cfg = t.make_cfg(tmp_path_factory.mktemp("removed") / "removed.db")
    with closing(seed_connection(cfg)) as conn:
        t.seed_market(conn)
        if request.param == "live bridge":
            slots = {
                0: ("BUYING", t.WHIP, 1_000, 10, 2, 2_000),
                1: ("SELLING", t.TBOW, 900, 1, 0, 0),
            }
            ge_bridge.save(conn, t.bridge_snapshot(t.NOW - 10, slots), t.NOW - 10)
    screener._cached = None
    with TestClient(create_app(cfg, run_ingest=False, clock=t.Clock(t.NOW))) as c:
        yield c
    screener._cached = None


@pytest.mark.parametrize("path", REMOVED_GETS)
def test_removed_pages_404(client, path):
    assert client.get(path).status_code == 404


@pytest.mark.parametrize("path", REMOVED_POSTS)
def test_removed_writes_404(client, path):
    assert client.post(path, headers=t.HX).status_code == 404


@pytest.mark.parametrize("path", PAGES)
def test_no_page_links_or_posts_to_a_removed_path(client, path):
    response = client.get(path)
    assert response.status_code == 200
    stale = [
        v
        for v in LINK.findall(response.text)
        for r in REMOVED
        if v == r or v.startswith((r + "/", r + "?", r + "#"))
    ]
    assert stale == []
