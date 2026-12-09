"""The ignore list's endpoints and page parts: Ignore in a row's details swaps the row for an Undo
line and the next render fills its slot; the folded list and the item page's toggle; checks on
origin and item; one list per public account. Posted the way htmx posts them."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest
import test_web_trade_log as web
from fastapi.testclient import TestClient
from store_fixture import seed_connection
from test_cockpit_holding_watch import blocked_renderer
from test_ignore_list import seed_item

from ge_advisor import db, ge_bridge, ignore_list
from ge_advisor.accounts import DEVICE_COOKIE, Registry
from ge_advisor.config import Config
from ge_advisor.web.app import create_app
from ge_advisor.web.public import account_config, create_public_app, provision
from ge_advisor.web.render_cache import Policy

WHIP, TBOW, BOND = web.WHIP, web.TBOW, web.BOND
HX = {"HX-Request": "true"}


@pytest.fixture
def cfg(tmp_path):
    return web.make_cfg(tmp_path / "ge.db")


@pytest.fixture
def conn(cfg):
    with closing(seed_connection(cfg)) as c:
        yield c


@pytest.fixture
def client(cfg):
    with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(web.NOW))) as c:
        yield c


@pytest.fixture
def two(tmp_path):
    """Two items the real screen passes; with one slot it plans the whip and not the bow."""
    cfg = web.make_cfg(tmp_path / "market.db")
    conn = seed_connection(cfg)
    seed_item(conn, WHIP, 1000.0, 1100.0)
    seed_item(conn, TBOW, 2000.0, 2150.0)
    yield cfg, conn
    conn.close()


def one_free_slot(conn):
    """Logged in, 1M coins carried, seven slots buying bonds and one empty."""
    slots = {i: ("BUYING", BOND, 10, 100, 0, 0) for i in range(7)}
    ge_bridge.save(conn, web.bridge_snapshot(web.NOW - 30, slots), web.NOW - 30)


def shown(conn, item_id):
    return conn.execute(
        "SELECT count(*) FROM recommendation_exposures JOIN screener_recommendations "
        "USING (rec_id) WHERE item_id = ? AND record_only IS NULL",
        (item_id,),
    ).fetchone()[0]


def test_ignoring_a_buy_now_row_replaces_it_in_place_and_the_next_render_refills_the_slot(
    two, set_params
):
    cfg, conn = two
    set_params(bid_experiment=False)  # with it on, volume flips in the test are recorded too
    one_free_slot(conn)
    app = create_app(cfg, run_ingest=False, clock=web.Clock(web.NOW))
    woken = []
    app.state.pulse.ignored_items_changed = lambda: woken.append(1)
    with TestClient(app) as client:
        before = client.get("/flip").text
        assert web.row(before, "plan", WHIP) and not web.row(before, "plan", TBOW)
        assert web.row(before, "idea", TBOW)
        assert f'hx-post="/ignored/{WHIP}/add"' in web.row(before, "plan", WHIP)
        assert 'id="ignored-items"' in before and 'hx-trigger="load, ignore-changed' in before
        assert "<b>0</b> not suggested for buying" in client.get("/ignored").text
        assert shown(conn, WHIP) == 1 and shown(conn, TBOW) == 0

        line = client.post(
            f"/ignored/{WHIP}/add", data={"height": "212", "top": "200", "span": "6"}, headers=HX
        )
        assert line.status_code == 200
        assert line.text.startswith('<tbody class="ignored-line"')
        assert 'colspan="6" style="height:212px"><p style="padding-top:172px">' in line.text
        assert "Ignored Abyssal whip." in line.text and ">Undo</button>" in line.text
        assert '"ignore-changed"' in line.headers["HX-Trigger-After-Settle"]
        assert woken == [1]  # other tabs must withdraw this recommendation as well
        assert ignore_list.ids(conn) == {WHIP}

        after = client.get("/flip").text
        assert web.row(after, "plan", TBOW) and 'data-next="buy"' in web.row(after, "plan", TBOW)
        for table in ("plan", "idea", "vol"):
            assert web.row(after, table, WHIP) is None, table
        assert "<b>1</b> not suggested for buying" in client.get("/ignored").text
        # Shown rows are recorded; the ignored item is not shown and so not recorded again.
        assert shown(conn, WHIP) == 1 and shown(conn, TBOW) == 1

        back = client.post(
            f"/ignored/{WHIP}/remove", data={"height": "212", "span": "6"}, headers=HX
        )
        assert back.status_code == 200 and "Abyssal whip is back in your suggestions." in back.text
        assert woken == [1, 1] and ignore_list.ids(conn) == frozenset()
        assert web.row(client.get("/flip").text, "plan", WHIP)


def test_slow_render_does_not_suggest_an_ignored_item_again_on_reload(two, set_params, monkeypatch):
    cfg, conn = two
    set_params(bid_experiment=False)
    one_free_slot(conn)
    clock = web.Clock(web.NOW)
    app = create_app(cfg, run_ingest=False, clock=clock, render_policy=Policy(wait_s=0.01))
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        assert web.row(client.get("/flip").text, "plan", WHIP)
        cache = app.state.render_cache
        queued = Event()
        target = cache._target

        def observe(*args):
            result = target(*args)
            queued.set()
            return result

        with blocked_renderer(client):
            assert client.post(f"/ignored/{WHIP}/add", headers=HX).status_code == 200
            clock.now += 1
            monkeypatch.setattr(cache, "_target", observe)
            reload = pool.submit(client.get, "/flip")
            assert queued.wait(2)
            with pytest.raises(TimeoutError):
                reload.result(timeout=0.15)
        response = reload.result(timeout=3)
        assert response.status_code == 200
        assert not web.row(response.text, "plan", WHIP)
        assert web.row(response.text, "plan", TBOW)


def test_endpoints_check_origin_item_and_return_plain_forms_to_their_page(client, conn):
    assert (
        client.post(f"/ignored/{WHIP}/add", headers=HX | {"Origin": "http://evil"}).status_code
        == 403
    )
    assert (
        client.post(
            f"/ignored/{WHIP}/add", headers=HX | {"Sec-Fetch-Site": "cross-site"}
        ).status_code
        == 403
    )
    assert client.post("/ignored/999/add", headers=HX).status_code == 404
    # A restored account can hold a preference for an item missing from this market mapping.
    ignore_list.add(conn, 999, web.NOW)
    assert "Item 999" in client.get("/ignored").text
    assert client.post("/ignored/999/remove", headers=HX).status_code == 200
    assert "Item 999" not in client.get("/ignored").text
    assert client.post(f"/ignored/{WHIP}/mute", headers=HX).status_code == 404
    odd = client.post(f"/ignored/{WHIP}/add", data={"height": "9e9", "span": "x"}, headers=HX)
    assert '<td colspan="1">' in odd.text and "height:" not in odd.text
    assert ignore_list.remove(conn, WHIP)

    page = client.get(f"/items/{WHIP}").text
    assert f'action="/ignored/{WHIP}/add"' in page and "Not suggested for buying." not in page
    done = client.post(
        f"/ignored/{WHIP}/add", data={"return_to": f"/items/{WHIP}"}, follow_redirects=False
    )
    assert done.status_code == 303 and done.headers["location"] == f"/items/{WHIP}"
    page = client.get(f"/items/{WHIP}").text
    assert "Not suggested for buying." in page and f'action="/ignored/{WHIP}/remove"' in page
    away = client.post(
        f"/ignored/{WHIP}/remove", data={"return_to": "https://evil/"}, follow_redirects=False
    )
    assert away.headers["location"] == "/flip" and ignore_list.ids(conn) == frozenset()

    # The page posts it with htmx (a plain form post is the no-script fallback): it swaps itself.
    item = {"return_to": f"/items/{WHIP}"}
    swapped = client.post(f"/ignored/{WHIP}/add", data=item, headers=HX)
    assert swapped.text.startswith("<form") and f'hx-post="/ignored/{WHIP}/remove"' in swapped.text
    assert "Not suggested for buying." in swapped.text and ignore_list.ids(conn) == {WHIP}
    swapped = client.post(f"/ignored/{WHIP}/remove", data=item, headers=HX)
    assert f'hx-post="/ignored/{WHIP}/add"' in swapped.text and not ignore_list.ids(conn)

    listed = client.get("/ignored")
    assert listed.status_code == 200 and 'id="ignored-items"' in listed.text
    assert "Nothing ignored." in listed.text


def test_each_public_account_has_its_own_list(tmp_path):
    origin, now = "https://game.test", 2_000_000_000
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    with closing(db.market_connection(cfg)) as market:
        db.upsert_items(market, [(123, "Synthetic resource", False, 20, None, None, 40)], now)
    reg = Registry(tmp_path / "registry.db", provision=lambda store: provision(cfg, store))
    app = create_public_app(cfg, registry=reg, origin=origin, clock=lambda: now)
    with TestClient(app, base_url=origin, follow_redirects=False) as client:
        one, _ = reg.connect("1" * 64)
        two, _ = reg.connect("2" * 64)

        def as_(token):
            return {"Cookie": f"{DEVICE_COOKIE}={token}", "Origin": origin} | HX

        assert client.post("/ignored/123/add", headers=as_(one)).status_code == 200
        assert "Synthetic resource" in client.get("/ignored", headers=as_(one)).text
        assert "Nothing ignored." in client.get("/ignored", headers=as_(two)).text
        cross = as_(two) | {"Origin": "https://elsewhere.test"}
        assert client.post("/ignored/123/add", headers=cross).status_code == 403
    for token, expected in ((one, {123}), (two, set())):
        with closing(db.account_connection(account_config(cfg, reg.device(token)))) as conn:
            assert ignore_list.ids(conn) == expected
    with closing(db.account_connection(cfg)) as conn:
        assert ignore_list.ids(conn) == frozenset()
