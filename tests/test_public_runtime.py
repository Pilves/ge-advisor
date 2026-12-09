import asyncio
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from ge_advisor import db, ge_bridge, holding_watch
from ge_advisor.accounts import DEVICE_COOKIE, Registry
from ge_advisor.config import Config
from ge_advisor.pulse import Pulse
from ge_advisor.web.public import account_config, create_public_app, provision
from ge_advisor.web.public_stream import account_messages

ORIGIN = "https://game.test"
NOW = 2_000_000_000
ONE, TWO = "1" * 64, "2" * 64


@pytest.fixture
def setup(tmp_path):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    reg = Registry(tmp_path / "registry.db", provision=lambda store: provision(cfg, store))
    app = create_public_app(cfg, registry=reg, origin=ORIGIN, clock=lambda: NOW, max_active=1)
    with TestClient(app, base_url=ORIGIN, follow_redirects=False) as client:
        yield cfg, reg, client


def device(token, **headers):
    return {"Cookie": f"{DEVICE_COOKIE}={token}", **headers}


def test_private_routes_are_guarded_before_credentials_or_account_creation(setup):
    cfg, _, client = setup
    for path in (
        "/connect",
        "/flip",
        "/positions",
        "/profit",
        "/market",
        "/quality",
        "/items/1",
        "/flip/section/buy",
        "/flip/stream",
        "/integration/ge-bridge-events/cursor",
        "/static/connect.js",
        "/openapi.json",
        "/any-new-route",
    ):
        response = client.get(path)
        assert response.status_code in (303, 401), path
        assert response.headers["Cache-Control"] == "private, no-store"
    assert not (db.account_path(cfg).parent / "visitors").exists()
    assert client.get("/").status_code == 200  # the front page, for visitors who are not signed in
    assert client.get("/access").status_code == 200
    assert client.get("/access", headers={"Host": "evil.test"}).status_code == 400
    assert client.get("/healthz", headers={"Host": "localhost"}).status_code in (200, 503)


def test_public_health_exposes_feed_freshness_without_operator_error_details(setup):
    cfg, _, client = setup
    with closing(db.market_connection(cfg)) as conn:
        db.set_poll_state(conn, "latest", error="local diagnostic")
    response = client.get("/healthz")
    assert response.status_code == 503
    assert not response.json()["checks"]["latest"]
    assert "last_ok_age_s" in response.json()["endpoints"]["latest"]
    assert "local diagnostic" not in response.text


def test_public_membership_form_can_submit_with_its_page_origin(setup):
    _, reg, client = setup
    session, _ = reg.connect(ONE)
    headers = device(session)
    page = client.get("/pnl", headers=headers)
    assert page.status_code == 200
    assert page.headers["Referrer-Policy"] == "same-origin"
    assert client.get("/access", headers=headers).headers["Referrer-Policy"] == "no-referrer"

    form = dict(action="save", version=0, bonds=3, held=2, expires="2033-06-01")
    rejected = client.post("/pnl/membership", data=form, headers=headers | {"Origin": "null"})
    assert rejected.status_code == 403
    saved = client.post("/pnl/membership", data=form, headers=headers | {"Origin": ORIGIN})
    assert saved.status_code == 303
    assert saved.headers["location"] == "/pnl#membership"
    assert "Buy 1 more bond" in client.get(saved.headers["location"], headers=headers).text


def test_expired_session_returns_an_auth_error_to_fragment_refreshes(setup, caplog):
    _, _, client = setup
    caplog.set_level("INFO", logger="ge_advisor.web.public")
    headers = {"HX-Request": "true", "Accept": "text/html"}
    response = client.get("/flip/section/sell", headers=headers)
    assert response.status_code == 401
    assert "Location" not in response.headers
    # A request that names no account must not be able to write to the log at will.
    assert not [r for r in caplog.records if r.msg == "cockpit_refresh_failed"]
    assert client.get("/flip", headers={"Accept": "text/html"}).headers["Location"] == "/access"


def test_account_section_failures_are_logged_once_per_section_and_minute(tmp_path, caplog):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    reg = Registry(tmp_path / "registry.db", provision=lambda store: provision(cfg, store))
    now = [NOW]
    app = create_public_app(cfg, registry=reg, origin=ORIGIN, clock=lambda: now[0])
    caplog.set_level("INFO", logger="ge_advisor.web.public")
    with TestClient(app, base_url=ORIGIN) as client:
        guest, _ = reg.connect(TWO)
        path = db.account_path(account_config(cfg, reg.device(guest)))
        path.rename(path.with_suffix(".saved"))

        def failures():
            return [r.fields for r in caplog.records if r.msg == "cockpit_refresh_failed"]

        for _ in range(3):
            assert client.get("/flip/section/buy", headers=device(guest)).status_code == 503
        assert client.get("/flip/section/sell", headers=device(guest)).status_code == 503
        assert failures() == [
            {"section": "buy", "status": 503},
            {"section": "sell", "status": 503},
        ]
        now[0] += 61
        assert client.get("/flip/section/buy", headers=device(guest)).status_code == 503
        assert failures()[-1] == {"section": "buy", "status": 503, "suppressed": 2}


def test_server_warnings_are_limited_while_serving(tmp_path, caplog):
    import logging

    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    server = logging.getLogger("uvicorn.error")
    caplog.set_level("WARNING", logger="uvicorn.error")
    with TestClient(create_public_app(cfg, origin=ORIGIN, clock=lambda: NOW)):
        for _ in range(5):
            server.warning("Unsupported upgrade request.")
        server.warning("Invalid HTTP request received.")
    server.warning("Unsupported upgrade request.")
    assert [r.getMessage() for r in caplog.records] == [
        "Unsupported upgrade request.",
        "Invalid HTTP request received.",
        "Unsupported upgrade request.",
    ]


def test_each_kind_of_unhandled_error_keeps_its_first_traceback(tmp_path, caplog):
    import logging

    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    server = logging.getLogger("uvicorn.error")
    caplog.set_level("ERROR", logger="uvicorn.error")
    with TestClient(create_public_app(cfg, origin=ORIGIN, clock=lambda: NOW)):
        for error in (KeyError("a"), KeyError("b"), ValueError("c"), ValueError("d")):
            server.error("Exception in ASGI application\n", exc_info=error)
    assert [r.exc_info[1].args for r in caplog.records] == [("a",), ("c",)]


def test_browser_uploads_scope_each_folder_and_collector_tokens_are_write_only(setup):
    cfg, reg, client = setup
    owner, _ = reg.connect(ONE, owner_claim=reg.owner_claim())
    guest, _ = reg.connect(TWO)
    owner_headers = device(owner, **{"HX-Request": "true", "Origin": ORIGIN, "X-GE-Folder": ONE})
    guest_headers = device(guest, **{"HX-Request": "true", "Origin": ORIGIN, "X-GE-Folder": TWO})
    data = dict(
        saved_at=NOW,
        logged_in=True,
        bank_seen=0,
        bank_loaded=False,
        inventory_loaded=True,
        ge_loaded=True,
        bank_cash=0,
        inventory_cash=13700,
        slots=[
            dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
            for i in range(8)
        ],
    )
    post = "/integration/ge-bridge"
    first = client.post(post, json=data, headers=owner_headers)
    assert first.status_code == 200, first.text
    assert (
        client.post(
            post, json=data, headers={**owner_headers, "Origin": "https://example.test"}
        ).status_code
        == 403
    )
    assert (
        client.post(post, json=data, headers={**guest_headers, "X-GE-Folder": ONE}).status_code
        == 403
    )
    assert (
        client.post(post, json=data | {"inventory_cash": 29000}, headers=guest_headers).status_code
        == 200
    )
    assert reg.device(owner) == "default"
    for token, amount, other in (
        (owner, 13700, 29000),
        (guest, 29000, 13700),
        (owner, 13700, 29000),
    ):
        # max_active=1 forces eviction and dispatch back to the requested store.
        html = client.get("/flip/section/strip", headers=device(token)).text
        assert f'data-budget="{amount}"' in html
        assert f'data-budget="{other}"' not in html
    collector = reg.issue(guest, "collector")
    bearer = {"Authorization": f"Bearer {collector}", "HX-Request": "true"}
    assert client.get("/flip", headers=bearer).status_code == 401
    assert client.get("/integration/ge-bridge-events/cursor", headers=bearer).status_code == 200
    assert (
        client.get(
            "/integration/ge-bridge-events/cursor", headers=device(owner, **bearer)
        ).status_code
        == 401
    )
    for digest, status in ((ONE, 403), (TWO, 200)):
        response = client.get(
            "/integration/ge-bridge-events/cursor", headers=bearer | {"X-GE-Folder": digest}
        )
        assert response.status_code == status
    guest_cfg = account_config(cfg, reg.device(guest))
    db.account_path(guest_cfg).rename(db.account_path(guest_cfg).with_suffix(".saved"))
    assert client.get("/flip", headers=device(guest)).status_code == 503
    assert not db.account_path(guest_cfg).exists()


def test_separate_private_collector_and_shared_ingester_wake_only_the_right_stream(setup):
    cfg, reg, _ = setup
    guest, _ = reg.connect(TWO)
    other = account_config(cfg, reg.device(guest))

    async def check():
        owner_stream = account_messages(cfg, Pulse(), lambda: True, check_s=0.01, ping_s=1)
        guest_stream = account_messages(other, Pulse(), lambda: True, check_s=0.01, ping_s=1)
        try:
            assert "retry" in await anext(owner_stream)
            assert "retry" in await anext(guest_stream)
            g = asyncio.create_task(anext(guest_stream))
            with closing(db.account_connection(cfg)) as conn, conn:
                conn.execute("INSERT INTO ge_bridge_event_cursor VALUES(1,4,'abc',NULL,0,10)")
            assert '"bridge"' in await asyncio.wait_for(anext(owner_stream), 0.5)
            with closing(db.account_connection(cfg)) as conn:
                holding_watch.save(conn, 566, NOW, cfg)
            assert '"bridge"' in await asyncio.wait_for(anext(owner_stream), 0.5)
            owner = asyncio.create_task(anext(owner_stream))
            with closing(db.account_connection(cfg)) as conn, conn:
                conn.execute("INSERT INTO settings VALUES('unrelated','{}')")
            await asyncio.sleep(0.04)
            assert not owner.done()
            assert not g.done()
            with closing(db.market_connection(cfg)) as conn:
                db.upsert_items(conn, [(1, "Synthetic", False, 1, None, None, 10)], NOW)
            assert '"prices"' in await asyncio.wait_for(g, 0.5)
            assert '"prices"' in await asyncio.wait_for(owner, 0.5)
        finally:
            await guest_stream.aclose()
            await owner_stream.aclose()

    asyncio.run(check())


def test_public_heartbeat_updates_the_clock_and_game_changes_refresh_listings(setup):
    from test_web_trade_log import bridge_snapshot

    cfg, _, _ = setup
    now = [NOW]

    async def check():
        stream = account_messages(cfg, Pulse(), lambda: True, check_s=0.01, clock=lambda: now[0])
        try:
            assert "retry" in await anext(stream)
            with closing(db.account_connection(cfg)) as conn:
                for elapsed, quantity, topic in (
                    (0, 50, "bridge"),
                    (10, 50, "link"),  # only the save and receipt time advance
                    (10, 20, "bridge"),
                    (ge_bridge.MAX_AGE + 1, 20, "bridge"),  # fresh again after a gap
                    (10, 0, "bridge"),
                ):
                    now[0] += elapsed
                    data = bridge_snapshot(now[0], inventory=[(561, quantity)] if quantity else [])
                    data["bank_seen"] = NOW
                    ge_bridge.save(conn, data, now[0])
                    message = await asyncio.wait_for(anext(stream), 1)
                    assert f'data: ["{topic}"]' in message
        finally:
            await stream.aclose()

    asyncio.run(check())


def test_provision_refuses_existing_paths_and_historical_store(setup):
    cfg, reg, _ = setup
    token, _ = reg.connect(TWO)
    with pytest.raises(FileExistsError):
        provision(cfg, reg.device(token))
    with pytest.raises(ValueError):
        provision(cfg, "default")
    with pytest.raises(ValueError):
        account_config(cfg, "../default")


def test_guest_routes_use_existing_market_read_only_and_no_second_ingester(setup, monkeypatch):
    cfg, reg, client = setup
    guest, _ = reg.connect(TWO)
    req = device(guest, Origin=ORIGIN)
    from ge_advisor.web import app as private_web

    def unexpected(*args, **kwargs):
        pytest.fail("Public service attempted to start a market ingester")

    monkeypatch.setattr(private_web.ingest, "start", unexpected)
    monkeypatch.setattr(private_web, "WikiClient", unexpected)
    with closing(db.market_connection(cfg)) as seed:
        db.upsert_items(seed, [(123, "Synthetic resource", False, 20, None, None, 40)], NOW)
    with closing(db.market_connection(cfg, readonly=True)) as observer:
        before = observer.execute("PRAGMA data_version").fetchone()[0]
        for path in ("/flip", "/market", "/quality", "/items/123"):
            assert client.get(path, headers=req).status_code == 200
        result = client.post("/watchlist/123", data={"action": "add"}, headers=req)
        assert result.status_code in (200, 303)
        for route in (
            "/integration/flipping-utilities",
            "/integration/ge-bridge",
            "/integration/bank-memory",
            "/integration/ge-bridge-events",
            "/integration/collector",
        ):
            response = client.post(route, json={}, headers=req | {"HX-Request": "true"})
            assert response.status_code == 403, route
        assert observer.execute("PRAGMA data_version").fetchone()[0] == before
    with closing(db.account_connection(account_config(cfg, reg.device(guest)))) as conn:
        assert conn.execute("SELECT count(*) FROM watchlist").fetchone()[0] == 1
        with pytest.raises(Exception, match="readonly"):
            conn.execute("DELETE FROM market.items")
    with closing(db.account_connection(cfg)) as conn:
        assert conn.execute("SELECT count(*) FROM watchlist").fetchone()[0] == 0


def test_disk_reserve_and_upload_limit(setup, monkeypatch):
    import shutil

    from ge_advisor.accounts import AccessError
    from ge_advisor.web.public import MAX_UPLOAD

    cfg, reg, client = setup
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(100, 99, 1))
    with pytest.raises(AccessError, match="space"):
        reg.connect(TWO)
    assert not list((db.account_path(cfg).parent / "visitors").iterdir())
    result = client.post(
        "/access/connect", content=b"a" * (MAX_UPLOAD + 1), headers={"Origin": ORIGIN}
    )
    assert result.status_code == 413


def _snapshot():
    slots = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    return dict(
        saved_at=NOW,
        logged_in=True,
        bank_seen=0,
        bank_loaded=False,
        inventory_loaded=True,
        ge_loaded=True,
        bank_cash=0,
        inventory_cash=13700,
        slots=slots,
    )


@pytest.mark.parametrize(
    "limits,free,message",
    [
        ({"visitor_store_bytes": 1}, 10**12, "STORE_FULL"),
        ({"visitor_budget_bytes": 1}, 10**12, "SERVER_FULL"),
        ({"min_free_disk_bytes": 10**9}, 10**9 - 1, "SERVER_FULL"),
    ],
)
def test_visitor_storage_limits_explain_themselves_and_spare_the_owner(
    tmp_path, monkeypatch, limits, free, message
):
    import shutil

    from ge_advisor.web import public

    cfg = Config(db_path=tmp_path / "market.db", **limits)
    db.initialize_storage(cfg)
    reg = Registry(tmp_path / "registry.db", provision=lambda store: provision(cfg, store))
    app = create_public_app(cfg, registry=reg, origin=ORIGIN, clock=lambda: NOW)
    with TestClient(app, base_url=ORIGIN) as client:
        owner, _ = reg.connect(ONE, owner_claim=reg.owner_claim())
        guest, _ = reg.connect(TWO)
        monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(0, 0, free))

        def upload(token, digest):
            headers = {"HX-Request": "true", "Origin": ORIGIN, "X-GE-Folder": digest}
            return client.post(
                "/integration/ge-bridge", json=_snapshot(), headers=device(token, **headers)
            )

        refused = upload(guest, TWO)
        assert (refused.status_code, refused.json()) == (507, {"detail": getattr(public, message)})
        accepted = upload(owner, ONE)
        assert (accepted.status_code, accepted.json()) == (200, {"ok": True})
        if message == "SERVER_FULL":
            signup = client.post(
                "/access/connect", json={"digest": "3" * 64}, headers={"Origin": ORIGIN}
            )
            assert (signup.status_code, signup.json()) == (507, {"error": public.SIGNUP_FULL})


def test_private_service_ignores_visitor_storage_limits(tmp_path, monkeypatch):
    import shutil

    from ge_advisor.web.app import create_app

    cfg = Config(
        db_path=tmp_path / "market.db",
        visitor_budget_bytes=1,
        visitor_store_bytes=1,
        min_free_disk_bytes=10**9,
    )
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(0, 0, 1))
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        response = client.post(
            "/integration/ge-bridge", json=_snapshot(), headers={"HX-Request": "true"}
        )
        assert (response.status_code, response.json()) == (200, {"ok": True})


def test_activation_migrates_existing_visitor_and_rebuilds_pending_events(setup):
    from importlib.resources import files

    from ge_advisor import ge_events

    cfg, reg, client = setup
    token, _ = reg.connect(TWO)
    private = account_config(cfg, reg.device(token))
    path = db.account_path(private)
    path.rename(path.with_suffix(".current"))
    path.touch(mode=0o600, exist_ok=False)
    with closing(db._open_file(path)) as c, c:
        c.executescript(
            files("ge_advisor.migrations.account").joinpath("0001_baseline.sql").read_text()
        )
        c.execute("PRAGMA user_version=1")
        c.execute(f"PRAGMA application_id={db.ACCOUNT_ID}")
    assert client.get("/positions", headers=device(token)).status_code == 200
    with closing(db.account_connection(private)) as c:
        assert db.pending_migrations(c) == []
        assert "shadow_fill5" in {
            r[1] for r in c.execute("PRAGMA table_info(screener_recommendations)")
        }
        assert (
            c.execute("SELECT version FROM event_ledger_state").fetchone()[0] == ge_events.VERSION
        )


def test_startup_refuses_lost_registry_with_existing_visitors(tmp_path):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    provision(cfg, "f" * 32)
    reg = Registry(tmp_path / "missing-registry.db")
    with (
        pytest.raises(ValueError, match="Missing registry"),
        TestClient(create_public_app(cfg, registry=reg)),
    ):
        pass
    assert not reg.path.exists()


def test_body_admission_precedes_reading_and_releases_on_cancellation(tmp_path):
    import httpx

    app = create_public_app(Config(db_path=tmp_path / "market.db"), origin=ORIGIN, max_requests=1)
    headers = {"Origin": ORIGIN, "Content-Type": "application/json"}

    async def check():
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_body():
            started.set()
            await release.wait()
            yield b"{}"

        async def unread_body():
            pytest.fail("A full ingress budget must reject before reading")
            yield b"{}"

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=ORIGIN, headers=headers
        ) as client:
            first = asyncio.create_task(client.post("/access/unused", content=slow_body()))
            try:
                await started.wait()
                busy = await client.post("/access/unused", content=unread_body())
                assert busy.status_code == 429
            finally:
                first.cancel()
                await asyncio.gather(first, return_exceptions=True)
            assert (await client.post("/access/unused", json={})).status_code == 404

    asyncio.run(check())


def test_upload_deadline_frees_the_slot(tmp_path, monkeypatch):
    import httpx

    from ge_advisor.web import public

    app = create_public_app(Config(db_path=tmp_path / "market.db"), origin=ORIGIN, max_requests=1)
    monkeypatch.setattr(public, "BODY_TIMEOUT_S", 0.02)

    async def delayed():
        await asyncio.Event().wait()
        yield b"{}"

    async def check():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=ORIGIN, headers={"Origin": ORIGIN}
        ) as client:
            response = await client.post("/access/unused", content=delayed())
            assert response.status_code == 408
            assert (await client.post("/access/unused", json={})).status_code == 404

    asyncio.run(check())


def test_access_body_limit_stops_at_first_oversized_chunk(tmp_path):
    import httpx

    app = create_public_app(Config(db_path=tmp_path / "market.db"), origin=ORIGIN)

    async def body():
        yield b"x" * 1025
        pytest.fail("The access route should stop reading as soon as its 1 KiB limit is exceeded")

    async def check():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url=ORIGIN
        ) as client:
            response = await client.post(
                "/access/unused", content=body(), headers={"Origin": ORIGIN}
            )
            assert response.status_code == 413

    asyncio.run(check())


def _asgi_get(token, path, headers=()):
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "https",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "server": ("game.test", 443),
        "client": ("127.0.0.1", 1),
        "headers": [
            (b"host", b"game.test"),
            (b"cookie", f"{DEVICE_COOKIE}={token}".encode()),
            *headers,
        ],
    }


def test_a_new_player_is_served_by_retiring_a_live_page_which_reconnects(tmp_path, monkeypatch):
    from ge_advisor.web import public

    stop = public._stop
    slow = []

    async def slow_first_stop(entry):
        # The retired account is mid-computation: the new player must not wait for it.
        if not slow:
            slow.append(entry)
            await asyncio.sleep(3)
        await stop(entry)

    monkeypatch.setattr(public, "_stop", slow_first_stop)
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    reg = Registry(tmp_path / "registry.db", provision=lambda store: provision(cfg, store))
    app = create_public_app(cfg, registry=reg, origin=ORIGIN, clock=lambda: NOW, max_active=1)

    async def check():
        async with app.router.lifespan_context(app):
            watching, _ = reg.connect(ONE)
            arriving, _ = reg.connect(TWO)
            open_page = asyncio.Event()

            async def page():
                sent = []
                closed = asyncio.Event()

                async def receive():
                    await closed.wait()
                    return {"type": "http.disconnect"}

                async def send(message):
                    sent.append(message)
                    if message.get("body", b"").startswith(b"retry:"):
                        open_page.set()

                try:
                    await app(_asgi_get(watching, "/flip/stream"), receive, send)
                finally:
                    closed.set()
                return sent

            stream = asyncio.create_task(page())
            await asyncio.wait_for(open_page.wait(), 5)
            answered = []

            async def nothing():
                return {"type": "http.request", "body": b""}

            async def keep(message):
                answered.append(message)

            cursor = _asgi_get(
                arriving,
                "/integration/ge-bridge-events/cursor",
                [(b"hx-request", b"true"), (b"x-ge-folder", TWO.encode())],
            )
            await asyncio.wait_for(app(cursor, nothing, keep), 2)
            assert answered[0]["status"] == 200
            # The retired page's stream ends by itself; its EventSource then reconnects.
            sent = await asyncio.wait_for(stream, 5)
            assert sent[0]["status"] == 200
            assert sent[-1] == {"type": "http.response.body", "body": b"", "more_body": False}
            open_page.clear()
            again = asyncio.create_task(page())
            await asyncio.wait_for(open_page.wait(), 5)
            again.cancel()
            await asyncio.gather(again, return_exceptions=True)

    asyncio.run(check())


def test_public_command_raises_its_open_file_limit(monkeypatch):
    import resource

    from ge_advisor import __main__ as entry

    monkeypatch.setattr(entry, "configure_logging", lambda level: None)
    monkeypatch.setattr(entry.uvicorn, "run", lambda *args, **kwargs: None)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(soft, 512), hard))
    try:
        assert entry.main(["public"]) == 0
        assert resource.getrlimit(resource.RLIMIT_NOFILE) == (hard, hard)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_a_used_browser_session_gets_its_cookie_renewed_at_most_once_a_day(tmp_path):
    from ge_advisor.accounts import DEVICE_SECONDS

    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    now = [NOW]
    reg = Registry(
        tmp_path / "registry.db",
        clock=lambda: now[0],
        provision=lambda store: provision(cfg, store),
    )
    app = create_public_app(cfg, registry=reg, origin=ORIGIN, clock=lambda: now[0])
    with TestClient(app, base_url=ORIGIN) as client:
        guest, _ = reg.connect(TWO)
        headers = device(guest, **{"HX-Request": "true", "X-GE-Folder": TWO})
        cursor = "/integration/ge-bridge-events/cursor"
        assert "set-cookie" not in client.get(cursor, headers=headers).headers
        now[0] += 2 * 86400
        renewed = client.get(cursor, headers=headers)
        assert renewed.status_code == 200
        cookie = renewed.headers["set-cookie"]
        assert cookie.startswith(f"{DEVICE_COOKIE}={guest};")
        for part in (
            f"Max-Age={DEVICE_SECONDS}",
            "HttpOnly",
            "Path=/",
            "SameSite=strict",
            "Secure",
        ):
            assert part in cookie
        assert "set-cookie" not in client.get(cursor, headers=headers).headers
        for path in ("/access", "/", cursor):
            now[0] += DEVICE_SECONDS - 1
            response = client.get(path, headers=headers, follow_redirects=False)
            assert response.status_code in (200, 303)
            assert f"Max-Age={DEVICE_SECONDS}" in response.headers["set-cookie"]


def test_only_confirmed_visitor_deletion_erases_one_account_and_revokes_all_devices(setup):
    cfg, reg, client = setup
    from ge_advisor.accounts import AccessError

    owner, _ = reg.connect(ONE, owner_claim=reg.owner_claim())
    token, recovery = reg.connect(TWO)
    second, _ = reg.redeem(reg.issue(token, "pair"), "pair")
    pair = reg.issue(token, "pair")
    collector = reg.issue(token, "collector")
    store = reg.device(token)
    folder = account_config(cfg, store).accounts_dir
    url = "/access/delete"
    confirmed = {"confirm": "DELETE"}
    assert client.post(url, json=confirmed, headers={"Origin": ORIGIN}).status_code == 401
    assert client.post(url, json=confirmed, headers=device(owner, Origin=ORIGIN)).status_code == 403
    assert client.post(url, json=confirmed, headers=device(token)).status_code == 403
    assert client.post(url, json={}, headers=device(token, Origin=ORIGIN)).status_code == 400
    assert folder.exists()
    assert client.get("/positions", headers=device(token)).status_code == 200
    response = client.post(url, json=confirmed, headers=device(token, Origin=ORIGIN))
    assert response.status_code == 200
    assert "Max-Age=0" in response.headers["set-cookie"]
    assert reg.device(token) is reg.device(second) is reg.collector(collector) is None
    for value, kind in [(pair, "pair"), (recovery, "recovery")]:
        with pytest.raises(AccessError):
            reg.redeem(value, kind)
    assert not folder.exists()
    assert reg.device(owner) == "default" and db.account_path(cfg).is_file()
    new_token, _ = reg.connect(TWO)
    assert reg.device(new_token) != store


def test_deleting_a_retired_account_waits_for_its_worker(setup, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from ge_advisor.web import public

    cfg, reg, client = setup
    one, _ = reg.connect(ONE)
    two, _ = reg.connect(TWO)
    store = reg.device(one)
    folder = account_config(cfg, store).accounts_dir
    entered, release = threading.Event(), threading.Event()
    orig = public._stop

    async def pause(entry):
        if entry.cfg.accounts_dir == folder:
            entered.set()
            await asyncio.to_thread(release.wait, 5)
        await orig(entry)

    monkeypatch.setattr(public, "_stop", pause)
    for visitor in (one, two):
        assert client.get("/positions", headers=device(visitor)).status_code == 200
    assert entered.wait(2)
    with ThreadPoolExecutor() as executor:
        deletion = executor.submit(
            client.post,
            "/access/delete",
            json={"confirm": "DELETE"},
            headers=device(one, Origin=ORIGIN),
        )
        try:
            with pytest.raises(TimeoutError):
                deletion.result(timeout=0.1)
            assert folder.exists()
        finally:
            release.set()
        assert deletion.result(timeout=5).status_code == 200
    assert not folder.exists()


def test_interrupted_erasure_is_excluded_from_backups_and_finishes_at_startup(tmp_path):
    from ge_advisor import storage_backup
    from ge_advisor.accounts import registry_path

    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    reg = Registry(registry_path(cfg), provision=lambda k: provision(cfg, k))
    reg.initialize()
    device_token, _ = reg.connect(ONE)
    store = reg.device(device_token)
    folder = account_config(cfg, store).accounts_dir
    reg.delete_visitor(device_token, store)
    dest = tmp_path / "backup"
    storage_backup.backup(cfg, dest)
    storage_backup.verify(dest)
    assert not (dest / "accounts" / "visitors" / store).exists()
    assert folder.is_dir()
    with TestClient(create_public_app(cfg, registry=reg, origin=ORIGIN)):
        assert reg.pending_deletions() == []
        assert not folder.exists()


def test_large_event_sync_and_activation_use_a_separate_interpreter(setup, monkeypatch):
    from ge_advisor import ge_events
    from ge_advisor.web import public_ledger

    cfg, reg, client = setup
    guest, _ = reg.connect(TWO)
    monkeypatch.setattr(public_ledger, "ISOLATE_BYTES", 1)
    # Spawned children import their own interpreter state.
    monkeypatch.setattr(ge_events, "refresh", lambda *a, **kw: pytest.fail("Folded in web process"))
    headers = device(guest, **{"Origin": ORIGIN, "HX-Request": "true", "X-GE-Folder": TWO})
    route = "/integration/ge-bridge-events"
    assert client.get(route + "/cursor", headers=headers).status_code == 200
    payload = {
        "from": 0,
        "to": 20,
        "anchor": "a" * 64,
        "eof": True,
        "read_at": NOW * 1000,
        "skipped": 0,
        "events": [{"type": "login", "t": NOW * 1000}],
    }
    res = client.post(route, headers=headers, json=payload)
    assert res.status_code == 200 and res.json()["inserted"] == 1
    with closing(db.account_connection(account_config(cfg, reg.device(guest)))) as c:
        assert c.execute("SELECT last_event_id FROM event_ledger_state").fetchone()[0] == 1


def test_one_busy_ledger_leaves_a_worker_for_another_account(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from ge_advisor.web import public_ledger

    started, resume = threading.Event(), threading.Event()
    entered = []

    def fold(account, now):
        entered.append((account, now))
        if (account, now) == ("A", 1):
            started.set()
            assert resume.wait(8)
        return account

    # Hold one ordinary fold at a known point; no disk or machine-speed dependency.
    monkeypatch.setattr(public_ledger, "refresh_file", fold)
    monkeypatch.setattr(
        public_ledger,
        "ProcessPoolExecutor",
        lambda max_workers, mp_context: ThreadPoolExecutor(max_workers=max_workers),
    )
    ledgers = public_ledger.LedgerWorkers()
    a, b = [ledgers.for_account(key, lambda: public_ledger.ISOLATE_BYTES) for key in ("A", "B")]
    try:
        with ThreadPoolExecutor(max_workers=3) as callers:
            first = callers.submit(a, None, now=1)
            assert started.wait(2)
            again = callers.submit(a, None, now=2)
            try:
                assert callers.submit(b, None, now=1).result(2) == "B"
                assert ("A", 2) not in entered
            finally:
                resume.set()
            assert first.result(2) == again.result(2) == "A"
    finally:
        ledgers.close()


def test_each_browser_keeps_its_own_place_in_its_own_pcs_log(setup):
    cfg, reg, client = setup
    guest, _ = reg.connect(TWO)
    headers = device(guest, **{"Origin": ORIGIN, "HX-Request": "true", "X-GE-Folder": TWO})
    pc, laptop = headers | {"X-GE-Reader": "a" * 32}, headers | {"X-GE-Reader": "b" * 32}
    route = "/integration/ge-bridge-events"

    def batch(to, anchor, t, base):
        return {
            "from": 0,
            "to": to,
            "anchor": anchor,
            "eof": True,
            "read_at": NOW * 1000,
            "skipped": 0,
            "events": [{"type": "login", "t": t}],
            "base": base,
        }

    def at(reader):
        answer = client.get(route + "/cursor", headers=reader).json()
        return answer["offset"], answer["anchor"]

    start = {"offset": 0, "anchor": ""}
    assert (
        client.post(route, headers=pc, json=batch(20, "a" * 64, NOW * 1000, start)).json()["offset"]
        == 20
    )
    # A browser new to the account is offered the newest position; it fits nothing on the
    # laptop, so the laptop's log is read from 0 and only the laptop's position moves.
    assert at(laptop) == (20, "a" * 64)
    offered = {"offset": 20, "anchor": "a" * 64}
    moved = client.post(route, headers=laptop, json=batch(30, "b" * 64, NOW * 1000 - 1, offered))
    assert moved.json()["offset"] == 30
    assert (at(pc), at(laptop)) == ((20, "a" * 64), (30, "b" * 64))
    bad = headers | {"X-GE-Reader": "not-a-reader"}
    assert client.get(route + "/cursor", headers=bad).status_code == 422
    assert client.post(route, headers=bad, json=batch(5, "c" * 64, 1, start)).status_code == 422
