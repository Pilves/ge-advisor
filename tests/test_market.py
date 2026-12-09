"""Research must keep historical prices distinct from fresh target alerts."""

from contextlib import closing
from html import escape
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import db, market
from ge_advisor.config import Config
from ge_advisor.web.app import create_app

NOW = 1794906450


@pytest.fixture
def cfg(tmp_path):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    with closing(db.market_connection(cfg)) as conn:
        db.upsert_items(
            conn,
            [
                (1, "Air rune", False, 18000, None, None, None),
                (2, "Cannonball", True, 11000, None, None, None),
                (3, "100% item", False, None, None, None, None),
            ],
            NOW,
        )
        db.upsert_latest(
            conn,
            [
                (1, 1000, NOW - 60, 900, NOW - 60),
                (2, 2000, NOW - 60, 1700, NOW - 60),
            ],
            NOW,
        )
    return cfg


def browse(cfg, **kwargs):
    with closing(db.account_connection(cfg)) as conn:
        return market.browse(conn, NOW, cfg, frozenset(), **kwargs)


def test_search_literal_membership_and_pagination(cfg):
    assert [r["item_id"] for r in browse(cfg, query="%")["rows"]] == [3]
    assert [r["item_id"] for r in browse(cfg, query="2")["rows"]] == [2]
    assert [r["item_id"] for r in browse(cfg, query="AIR")["rows"]] == [1]
    assert [r["item_id"] for r in browse(cfg, access="members")["rows"]] == [2]
    assert len(browse(cfg, access="f2p")["rows"]) == 2
    assert browse(cfg, page=1000)["page"] == 1


def test_tax_and_missing_prices(cfg):
    rows = {r["item_id"]: r for r in browse(cfg)["rows"]}
    assert rows[1]["margin"] == 80
    assert rows[2]["margin"] == 260
    assert rows[3]["margin"] is None and not rows[3]["fresh"]
    with closing(db.account_connection(cfg)) as conn:
        exempt = market.browse(conn, NOW, cfg, frozenset({1}), query="Air")["rows"][0]
    assert exempt["margin"] == 100


@pytest.mark.parametrize(
    "column,value",
    [
        ("high_time", NOW - 901),
        ("low_time", NOW - 901),
        ("fetched_at", NOW - 181),
        ("high_time", NOW + 1),
        ("low_time", None),
        ("high", 0),
    ],
)
def test_stale_missing_and_future_prices_never_trigger_target(cfg, column, value):
    with closing(seed_connection(cfg)) as conn, conn:
        conn.execute("INSERT INTO watchlist VALUES (2, 1, ?)", (NOW,))
        conn.execute(f"UPDATE latest SET {column} = ? WHERE item_id = 2", (value,))
    rows = browse(cfg, sort="margin")["rows"]
    assert rows[0]["item_id"] == 1  # Fresh prices sort before stale high spreads.
    stale = next(r for r in rows if r["item_id"] == 2)
    assert not stale["fresh"] and not stale["target_hit"]


def test_watch_target_roundtrip_and_restart(cfg):
    app = create_app(cfg, run_ingest=False, clock=lambda: NOW)
    with TestClient(app) as client:
        assert "Your watchlist starts here" in client.get("/market?view=watchlist").text
        result = client.post("/watchlist/2", data={"action": "add"}, follow_redirects=False)
        assert result.status_code == 303
        assert "Cannonball" in client.get("/market?view=watchlist").text
        result = client.post("/watchlist/2", data={"action": "save", "target_margin": "260"})
        assert "Target reached" in result.text
        client.post("/watchlist/2", data={"action": "add"})  # Double-add must preserve target.
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        assert "Target reached" in client.get("/market?view=watchlist").text
        client.post("/watchlist/2", data={"action": "save", "target_margin": ""})
        assert browse(cfg, watched=True)["rows"][0]["target_margin"] is None
        client.post("/watchlist/2", data={"action": "remove"})
        assert browse(cfg, watched=True)["rows"] == []


@pytest.mark.parametrize("value", ["-1", "0", "NaN", "1.5", "9000000000000001", "9" * 5000])
def test_invalid_target_does_not_mutate(cfg, value):
    with TestClient(create_app(cfg, run_ingest=False)) as client:
        result = client.post("/watchlist/2", data={"target_margin": value})
    assert result.status_code == 422 and "Nothing was changed" in result.text
    assert browse(cfg, watched=True)["total"] == 0


def test_mutation_origin_unknown_item_and_safe_redirect(cfg):
    with TestClient(create_app(cfg, run_ingest=False)) as client:
        assert (
            client.post("/watchlist/2", headers={"origin": "https://evil.test"}).status_code == 403
        )
        assert (
            client.post("/watchlist/2", headers={"sec-fetch-site": "cross-site"}).status_code == 403
        )
        assert client.post("/watchlist/999").status_code == 404
        response = client.post(
            "/watchlist/2", data={"return_to": "//evil.test"}, follow_redirects=False
        )
        assert response.headers["location"] == "/market?view=watchlist"
        response = client.post(
            "/watchlist/2", data={"return_to": "/items/2"}, follow_redirects=False
        )
        assert response.headers["location"] == "/items/2"


def test_market_render_escapes_names_and_item_watch_form(cfg):
    with closing(db.market_connection(cfg)) as conn:
        db.upsert_items(
            conn, [(4, "<script>alert(1)</script>", False, None, None, None, None)], NOW
        )
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        page = client.get("/market?q=%3Cscript%3E")
        assert page.status_code == 200
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page.text
        assert "<script>alert(1)</script>" not in page.text
        assert "/watchlist/2" in client.get("/items/2").text


def test_target_error_preserves_filters_page_and_submitted_value(cfg):
    with closing(db.market_connection(cfg)) as conn:
        db.upsert_items(
            conn,
            [(i, f"Cannonball {i:03}", True, 11000, None, None, None) for i in range(100, 162)],
            NOW,
        )
    with closing(db.account_connection(cfg)) as conn, conn:
        conn.executemany(
            "INSERT INTO watchlist VALUES (?, 260, ?)", [(i, NOW) for i in range(100, 162)]
        )
        conn.commit()
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        page = client.post(
            "/watchlist/161",
            data={
                "action": "save",
                "target_margin": "1e3",
                "return_to": "/market?q=Cannonball&view=watchlist&access=members&sort=name&page=2",
            },
        )
    assert page.status_code == 422
    assert 'name="q" value="Cannonball"' in page.text
    assert '<option value="members" selected>Members-only</option>' in page.text
    assert "Page 2 of 2" in page.text
    assert 'id="market-item-161" class="invalid-target"' in page.text
    assert 'aria-invalid="true" aria-describedby="target-error-161"' in page.text
    assert 'value="1e3"' in page.text
    with closing(db.account_connection(cfg)) as conn:
        assert (
            conn.execute("SELECT target_margin FROM watchlist WHERE item_id=161").fetchone()[0]
            == 260
        )


def test_target_error_ignores_external_return_filters_and_escapes_input(cfg):
    with closing(db.account_connection(cfg)) as conn, conn:
        conn.execute("INSERT INTO watchlist VALUES (2, 260, ?)", (NOW,))
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        page = client.post(
            "/watchlist/2",
            data={
                "target_margin": "<script>alert(1)</script>",
                "return_to": "https://evil.test/market?q=Air&view=all",
            },
        )
    assert page.status_code == 422
    assert 'name="view" value="watchlist"' in page.text
    assert 'name="q" value=""' in page.text
    assert 'value="&lt;script&gt;alert(1)&lt;/script&gt;"' in page.text
    assert "<script>alert(1)</script>" not in page.text
    assert "Cannonball" in page.text and "Air rune" not in page.text


def test_market_freshness_and_refresh_are_visible_outside_disclosure(cfg):
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        page = client.get("/market?q=Cannonball&view=all&access=members&sort=margin")
    visible = page.text.split('<details class="guide">', 1)[0]
    assert "Refresh prices to check your targets." in visible
    assert "Refresh prices</a>" in visible
    assert "q=Cannonball&amp;view=all&amp;access=members&amp;sort=margin&amp;page=1" in visible


def test_filtered_watchlist_item_returns_to_the_same_page_and_row_after_actions(cfg, monkeypatch):
    monkeypatch.setattr(market, "PAGE_SIZE", 1)
    with closing(db.market_connection(cfg)) as conn:
        db.upsert_items(
            conn,
            [(i, f"Shot & shell {i}", True, 50, None, None, None) for i in (10, 11)],
            NOW,
        )
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        for item_id in (10, 11):
            client.post(f"/watchlist/{item_id}", data={"action": "add"}, follow_redirects=False)
        filters = dict(q="Shot & shell", view="watchlist", access="members", sort="targets", page=2)
        listing = "/market?" + urlencode(filters)
        row = listing + "#market-item-11"
        detail = "/items/11?" + urlencode({"back": row})
        page = client.get(listing)
        assert f'href="{escape(detail)}"' in page.text
        assert f'name="return_to" value="{escape(row)}"' in page.text
        all_tab = "/market?" + urlencode(filters | {"view": "all", "page": 1})
        assert f'href="{escape(all_tab)}">All items</a>' in page.text
        saved = client.post(
            "/watchlist/11",
            data={"action": "save", "target_margin": 80, "return_to": row},
            follow_redirects=False,
        )
        assert saved.headers["location"] == row
        page = client.get(detail)
        assert f'href="{escape(row)}">Back to Watchlist</a>' in page.text
        assert f'name="return_to" value="{escape(detail)}"' in page.text
        assert 'href="/market" aria-current="page"' in page.text
        removed = client.post(
            "/watchlist/11", data={"action": "remove", "return_to": detail}, follow_redirects=False
        )
        assert removed.headers["location"] == detail
        assert f'href="{escape(listing)}#market-h">Back to Watchlist' in client.get(detail).text
        added = client.post("/watchlist/11", data={"action": "add", "return_to": detail})
        assert f'href="{escape(row)}">Back to Watchlist' in added.text
        assert "Page 2 of 2" in client.get(row).text


def test_overnight_mode_survives_watch_and_ignore_actions(cfg):
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        detail = "/items/2?mode=overnight"
        page = client.get(detail)
        assert 'href="/overnight">Back to Overnight</a>' in page.text
        assert 'href="/flip" aria-current="page"' in page.text
        assert page.text.count(f'name="return_to" value="{detail}"') == 2
        watch = client.post("/watchlist/2", data={"action": "add", "return_to": detail})
        assert str(watch.url).endswith(detail)
        ignore = client.post(
            "/ignored/2/add", data={"return_to": detail}, headers={"HX-Request": "true"}
        )
        assert f'name="return_to" value="{detail}"' in ignore.text
        undo = client.post("/ignored/2/remove", data={"return_to": detail}, follow_redirects=False)
        assert undo.headers["location"] == detail
        away = "/items/2?" + urlencode({"back": "//elsewhere.test/market"})
        watch = client.post("/watchlist/2", data={"action": "remove", "return_to": away})
        assert str(watch.url).endswith("/items/2") and "elsewhere.test" not in watch.text
