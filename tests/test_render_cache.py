"""Current and explicitly previous renders follow both split SQLite files and the clock."""

import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest
import test_web_trade_log as web
from fastapi.testclient import TestClient
from store_fixture import seed_connection
from test_web_buy_now import BONDS, full_slots

from ge_advisor import bid_test, db, ge_bridge, shadow_scores
from ge_advisor.config import Config
from ge_advisor.engine import placement, shadow
from ge_advisor.web import cockpit
from ge_advisor.web.app import create_app
from ge_advisor.web.render_cache import EXPIRES, Policy, RenderCache, StoreChangedError


def test_payload_clock_and_query_isolation_across_stores(tmp_path):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    now = [100]
    calls = []

    def compute(query, names, at):
        with closing(db.account_connection(cfg)) as conn, conn:
            conn.execute("BEGIN")
            private = conn.execute("SELECT count(*) FROM settings").fetchone()[0]
            public = conn.execute("SELECT count(*) FROM items").fetchone()[0]
            calls.append((query, at))
            yield EXPIRES, at + 5
            for name in names:
                yield name, (query.get("budget"), private, public)

    cache = RenderCache(compute, lambda: now[0], Policy(max_age_s=60, hot_s=0, max_keys=2))
    cache.start(cfg)

    def get(q):
        return cache.get(q, ("buy",), now[0], wait=True)["buy"]

    try:
        assert get({}).value == (None, 0, 0)
        assert get({}).value == (None, 0, 0) and len(calls) == 1
        assert get({"budget": "20m"}).value == ("20m", 0, 0)
        with closing(db.account_connection(cfg)) as c, c:
            c.execute("INSERT INTO settings VALUES ('x', '1')")
        assert get({}).value == (None, 1, 0)
        with closing(db.market_connection(cfg)) as c:
            db.upsert_items(c, [(1, "One", False, 10, None, None, 10)], now[0])
        assert get({}).value == (None, 1, 1)
        n = len(calls)
        now[0] += 5
        assert get({}).computed_at == 105 and len(calls) == n + 1
        assert get({"budget": "30m"}).value == ("30m", 1, 1)
        assert get({"budget": "20m"}).value == ("20m", 1, 1) and len(cache._slots) == 2
    finally:
        cache.stop()


def test_commit_during_a_read_cannot_make_the_previous_snapshot_fresh(tmp_path):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    blocked = Event()
    release = Event()
    gate = [False]

    def compute(query, names, now):
        with closing(db.account_connection(cfg)) as c, c:
            c.execute("BEGIN")
            n = c.execute("SELECT count(*) FROM settings").fetchone()[0]
            yield EXPIRES, now + 30
            if gate[0]:
                gate[0] = False
                blocked.set()
                assert release.wait(10)
            yield "buy", n

    cache = RenderCache(compute, lambda: 100, Policy(max_age_s=30, wait_s=0.01, hot_s=0))
    cache.start(cfg)

    def change(k):
        with closing(db.account_connection(cfg)) as c, c:
            c.execute("INSERT INTO settings VALUES (?, ?)", (k, "true"))

    def get(wait):
        return cache.get({}, ("buy",), 100, wait=wait)["buy"]

    try:
        assert get(True).value == 0
        gate[0] = True
        change("one")
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(get, True)
            try:
                assert blocked.wait(10)
                change("two")
                older = get(False)
                assert not older.fresh and older.value == 0
            finally:
                release.set()
            got = pending.result(timeout=10)
            assert got.fresh and got.value == 2
    finally:
        release.set()
        cache.stop()


def test_a_queued_computation_reads_at_the_clock_its_read_starts(tmp_path):
    """A GE Bridge save that lands while a computation waits in the queue is stamped later than
    the request: computed at the request's clock it would look like the future, so not fresh."""
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    clock = [100]

    def compute(query, names, now):
        yield EXPIRES, now + 60
        for name in names:
            yield name, now

    cache = RenderCache(compute, lambda: clock[0], Policy(max_age_s=60, hot_s=0))
    cache.start(cfg)
    release = Event()
    try:
        blocked = cache.run(lambda: release.wait(10))
        cache.preload({}, ("sell",), 100)
        clock[0] = 107
        release.set()
        blocked.result(timeout=10)
        got = cache.get({}, ("sell",), 100, wait=True)["sell"]
        assert got.fresh and got.value == 107 and got.computed_at == 100
    finally:
        release.set()
        cache.stop()


@pytest.mark.parametrize("store", ["account", "market"])
def test_replacing_or_removing_a_store_refuses_even_a_previous_render(tmp_path, store):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)

    def compute(query, names, now):
        yield EXPIRES, now + 60
        yield "sell", "private row"

    cache = RenderCache(compute, lambda: 100, Policy(max_age_s=60, hot_s=0))
    cache.start(cfg)
    path = db.account_path(cfg) if store == "account" else cfg.db_path
    try:
        assert cache.get({}, ("sell",), 100)["sell"].fresh
        renamed = path.with_suffix(".moved")
        path.rename(renamed)
        with pytest.raises(StoreChangedError):
            cache.get({}, ("sell",), 101)
        shutil.copyfile(renamed, path)
        with pytest.raises(StoreChangedError):
            cache.get({}, ("sell",), 101, wait=True)
    finally:
        cache.stop()


def test_stale_card_records_frozen_shadow_only_when_a_request_displays_it(tmp_path, monkeypatch):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    monkeypatch.setattr(placement, "arm_for", lambda item_id, now: "join")
    monkeypatch.setattr(
        shadow_scores,
        "score_rows",
        lambda conn, rows, *, now, **kw: {
            r.item_id: shadow.Scores(now, "clock", 0.5, "frozen") for r in rows
        },
    )
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        full_slots(conn, [*BONDS, ("EMPTY", 0, 0, 0, 0, 0)], cash=30_000)
    app = create_app(
        cfg,
        run_ingest=False,
        clock=clock,
        render_policy=Policy(max_age_s=60, warm=True, wait_s=0.01),
    )
    ready = Event()
    release = Event()

    def occupy_worker():
        ready.set()
        assert release.wait(10)

    with TestClient(app) as client, closing(seed_connection(cfg)) as conn:
        # Warming a page is not a display and cannot start the assignment clock.
        assert not conn.execute("SELECT 1 FROM recommendation_exposures").fetchone()
        assert bid_test.started(conn) is None
        clock.now += 2
        blocked = app.state.render_cache.run(occupy_worker)
        try:
            assert ready.wait(10)
            slots = dict(enumerate([*BONDS, ("EMPTY", 0, 0, 0, 0, 0)]))
            payload = web.bridge_snapshot(clock.now, slots)
            payload["inventory_cash"] = 60_000
            ge_bridge.save(conn, payload, clock.now)
            # A section refresh answers "no change yet": nothing is shown, nothing recorded.
            pending = client.get("/flip/section/buy")
            assert pending.status_code == 204 and not pending.content
            assert pending.headers["X-Cockpit-Wait"] == "/flip/section/buy?wait=1"
            assert not conn.execute("SELECT 1 FROM recommendation_exposures").fetchone()
            prev = client.get("/flip")
            assert "data-updating=" in prev.text and "updating ·" not in prev.text
            assert web.copied(web.row(prev.text, "plan", web.WHIP))["Qty"] == 29
            row = conn.execute(
                "SELECT rec_qty,shadow_a8,created_ts FROM screener_recommendations"
            ).fetchone()
            assert tuple(row) == (29, web.NOW, clock.now)
            assert bid_test.started(conn) == clock.now
        finally:
            release.set()
            blocked.result(timeout=10)
        fresh = client.get("/flip/section/buy?wait=1")
        assert "data-updating=" not in fresh.text
        assert web.copied(web.row(fresh.text, "plan", web.WHIP))["Qty"] != 29
        assert conn.execute("SELECT count(*) FROM recommendation_exposures").fetchone()[0] == 2


def test_account_directory_retarget_never_reuses_the_other_accounts_cards(tmp_path):
    for name in ("first", "second"):
        db.initialize_storage(Config(db_path=tmp_path / name / "market.db"))
    link = tmp_path / "selected"
    link.symlink_to(tmp_path / "first" / "accounts", target_is_directory=True)
    cfg = Config(db_path=tmp_path / "first" / "market.db", accounts_dir=link)

    def compute(query, names, at):
        yield EXPIRES, at + 60
        yield "buy", "first"

    cache = RenderCache(compute, lambda: 100, Policy(max_age_s=60, hot_s=0))
    cache.start(cfg)
    try:
        assert cache.get({}, ("buy",), 100)["buy"].value == "first"
        link.unlink()
        link.symlink_to(tmp_path / "second" / "accounts", target_is_directory=True)
        with pytest.raises(StoreChangedError):
            cache.get({}, ("buy",), 101)
    finally:
        cache.stop()


def test_real_game_state_ages_out_even_without_a_new_sqlite_commit(tmp_path):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        at = web.NOW - ge_bridge.MAX_AGE
        ge_bridge.save(conn, web.bridge_snapshot(at), at)
    app = create_app(cfg, run_ingest=False, clock=clock, render_policy=Policy(max_age_s=60))
    with TestClient(app) as client:
        assert 'data-current="1"' in client.get("/flip/section/strip?wait=1").text
        clock.now += 1
        assert 'data-current="0"' in client.get("/flip/section/strip?wait=1").text


def test_a_waiting_section_request_lets_go_of_its_connection_while_the_worker_is_busy(tmp_path):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        web.bridge(conn, (clock.now, {}, [(web.WHIP, 1000)]))
    app = create_app(
        cfg, run_ingest=False, clock=clock, render_policy=Policy(warm=True, wait_s=0.01)
    )
    with TestClient(app) as client, closing(seed_connection(cfg)) as conn:
        assert client.get("/flip/section/buy?wait=1").status_code == 200
        release = Event()
        blocked = app.state.render_cache.run(lambda: release.wait(30))
        try:
            clock.now += 10
            web.bridge(conn, (clock.now, {}, [(web.WHIP, 1000)]))
            started = time.monotonic()
            pending = client.get("/flip/section/buy?wait=1")
            assert time.monotonic() - started < cockpit.WAIT_S + 5
            assert pending.status_code == 204
            assert pending.headers["X-Cockpit-Wait"] == "/flip/section/buy?wait=1"
        finally:
            release.set()
            blocked.result(timeout=10)


@pytest.mark.parametrize("sale", [True, False], ids=["new-inventory", "expired-inventory"])
def test_superseded_listing_is_withheld_while_sell_is_recalculated(tmp_path, sale):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        web.bridge(conn, (clock.now, {}, [(web.WHIP, 1000)]))
    app = create_app(
        cfg, run_ingest=False, clock=clock, render_policy=Policy(warm=True, wait_s=0.01)
    )
    with TestClient(app) as client, closing(seed_connection(cfg)) as conn:
        initial = client.get("/flip/section/sell?wait=1").text
        assert "List at" in web.row(initial, "held", web.WHIP)
        release = Event()
        blocked = app.state.render_cache.run(lambda: release.wait(10))
        try:
            if sale:
                clock.now += 10
                web.bridge(conn, (clock.now, {}, []))
            else:
                clock.now += ge_bridge.MAX_AGE + 1
            for url in ("/flip/section/sell", "/flip"):
                response = client.get(url)
                previous = response.text
                if not sale and url == "/flip/section/sell":
                    # Nothing can be confirmed gone: a refresh leaves the rows on screen.
                    assert response.status_code == 204
                    assert response.headers["X-Cockpit-Wait"] == "/flip/section/sell?wait=1"
                    continue
                assert 'id="upd-sell-' in previous
                assert web.row(previous, "held", web.WHIP) is None
                assert 'data-actions="0"' in previous
                assert "Refreshing changed rows" not in previous and "updating ·" not in previous
                # The sold stack leaves at once; only a first load may wait behind a placeholder.
                assert ("Updating your inventory and offers" in previous) == (not sale)
                if sale:
                    assert "nothing carried to sell" in previous
                if url == "/flip":
                    assert "<title>Flip" in previous
        finally:
            release.set()
            blocked.result(timeout=10)
        current = client.get("/flip/section/sell?wait=1").text
        assert 'id="upd-sell-' not in current
        if sale:
            assert "nothing carried to sell" in current
        else:
            assert "Last seen" in web.row(current, "held", web.WHIP)
            assert "List at" not in current


def test_cached_raise_is_withdrawn_when_its_carried_coins_are_spent(tmp_path):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    slots = {0: ("BUYING", web.WHIP, 990, 1_000, 0, 0)}

    def save(conn, cash):
        payload = web.bridge_snapshot(clock.now, slots, inventory=[])
        payload["inventory_cash"] = cash
        ge_bridge.save(conn, payload, clock.now)

    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        save(conn, 12_000)
    app = create_app(
        cfg, run_ingest=False, clock=clock, render_policy=Policy(warm=True, wait_s=0.01)
    )
    with TestClient(app) as client, closing(seed_connection(cfg)) as conn:
        route = "/flip/section/sell"
        assert "Raise to" in client.get(route + "?wait=1").text
        release = Event()
        blocked = app.state.render_cache.run(lambda: release.wait(10))
        try:
            clock.now += 5
            save(conn, 11_000)  # still covers the original 1,000-unit raise by 11 gp
            assert client.get(route).status_code == 204
            clock.now += 5
            save(conn, 10_000)
            html = client.get(route).text
            assert 'data-sell-verified="1"' in html
            assert "Raise to" not in html
        finally:
            release.set()
            blocked.result(timeout=10)
        row = web.row(client.get(route + "?wait=1").text, "slot", 0)
        assert "Raise to" in row and 'data-copy="999"' in row


def test_pending_sell_keeps_rows_on_screen_and_removes_only_gone_stacks(tmp_path):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    # Two separately observed offers and one carried stack, initially with an actionable ask.
    complete = ("BOUGHT", web.BOND, 100, 10, 10, 1000)
    active = ("SELLING", web.TBOW, 1500, 3, 0, 0)
    slots = {0: complete, 1: active}

    def snapshot():
        return web.bridge_snapshot(clock.now, slots, inventory=[(web.WHIP, 1000)])

    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        payload = snapshot()
        ge_bridge.save(conn, payload, clock.now)
    app = create_app(
        cfg, run_ingest=False, clock=clock, render_policy=Policy(warm=True, wait_s=0.01)
    )
    with TestClient(app) as client, closing(seed_connection(cfg)) as conn:
        initial = client.get("/flip/section/sell?wait=1").text
        price = web.copied(web.row(initial, "held", web.WHIP))
        assert price
        release = Event()
        blocked = app.state.render_cache.run(lambda: release.wait(10))
        try:

            def pending():
                html = client.get("/flip/section/sell").text
                assert 'data-sell-verified="1"' in html and 'id="upd-sell-' in html
                return html

            def no_change():
                response = client.get("/flip/section/sell")
                assert response.status_code == 204 and not response.content

            clock.now += 10
            ge_bridge.save(conn, snapshot(), clock.now)
            no_change()
            # A changed collection counter changes that offer's numbers, not whether it exists:
            # the row stays as shown until the new result replaces it in place.
            clock.now += 10
            payload = snapshot()
            payload["slots"][0]["collected_qty"] = 4
            ge_bridge.save(conn, payload, clock.now)
            no_change()
            # Some supported collectors send cash and slots without an inventory observation.
            # Missing the observation cannot confirm the stack was sold.
            clock.now += 10
            payload = snapshot()
            del payload["inventory"]
            ge_bridge.save(conn, payload, clock.now)
            no_change()
            # Moving the whole carried stack into a new offer must immediately withdraw
            # the old held-item price while leaving the other rows in place.
            clock.now += 10
            slots[2] = ("SELLING", web.WHIP, 1100, 1000, 0, 0)
            ge_bridge.save(conn, web.bridge_snapshot(clock.now, slots, inventory=[]), clock.now)
            sold = pending()
            assert web.row(sold, "held", web.WHIP) is None
            assert web.row(sold, "slot", 0) and web.row(sold, "slot", 1)
        finally:
            release.set()
            blocked.result(timeout=10)
        current = client.get("/flip/section/sell?wait=1").text
        assert "data-sell-verified" not in current
        assert web.row(current, "slot", 2) and web.row(current, "held", web.WHIP) is None


def test_verified_sell_checks_same_second_collections_and_noted_item_identity(tmp_path):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    slots = {0: ("BOUGHT", web.BOND, 100, 10, 10, 1000)}
    payload = web.bridge_snapshot(clock.now, slots, inventory=[(web.WHIP, 1000)])
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        for key in ("collected_gp", "collected_qty"):
            del payload["slots"][0][key]
        ge_bridge.save(conn, payload, clock.now)
    policy = Policy(warm=True, wait_s=0.01)
    with TestClient(create_app(cfg, run_ingest=False, clock=clock, render_policy=policy)) as client:
        initial = client.get("/flip/section/sell?wait=1").text
        assert web.row(initial, "slot", 0)
        price = web.copied(web.row(initial, "held", web.WHIP))
        assert price
        release = Event()
        future = client.app.state.render_cache.run(lambda: release.wait(10))
        try:
            with closing(seed_connection(cfg)) as conn:
                # A current collector can fill missing collection counters at the original second:
                # the offer is still there, so the page keeps its rows.
                payload["slots"][0].update(collected_qty=4, collected_gp=0)
                ge_bridge.save(conn, payload, clock.now)
                assert client.get("/flip/section/sell").status_code == 204
                # An equivalent noted stack stays on screen; an unrelated id+1 does not.
                payload["inventory"] = [
                    {"item_id": web.WHIP + 1, "qty": 1000, "name": "Abyssal whip"}
                ]
                clock.now += 10
                payload["saved_at"] = clock.now
                ge_bridge.save(conn, payload, clock.now)
                assert client.get("/flip/section/sell").status_code == 204
                payload["inventory"][0]["name"] = "Another item"
                clock.now += 10
                payload["saved_at"] = clock.now
                ge_bridge.save(conn, payload, clock.now)
                gone = client.get("/flip/section/sell").text
                assert 'data-sell-verified="1"' in gone
                assert web.row(gone, "held", web.WHIP) is None and web.row(gone, "slot", 0)
        finally:
            release.set()
            future.result(timeout=10)


def test_six_minute_old_inventory_does_not_prompt_another_sale(tmp_path):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        web.bridge(
            conn,
            (clock.now - 30, {}),
            (clock.now - 20, {0: ("BOUGHT", web.WHIP, 1_000, 1000, 1000, 1_000_000)}),
            (clock.now, {}, [(web.WHIP, 1000)]),
        )
    with TestClient(create_app(cfg, run_ingest=False, clock=clock)) as client:
        assert 'data-actions="1"' in client.get("/flip/section/sell").text
        clock.now += 360
        sell = client.get("/flip/section/sell").text
        assert 'data-actions="0"' in sell
        held = web.row(sell, "held", web.WHIP)
        assert "Last seen" in held
        assert "List at" not in held
        assert not web.copied(held)
        for mode, prefix in [("night", "eos"), ("morning", "sod")]:
            plan = client.get(f"/flip/section/{mode}?mode={mode}").text
            held = plan.split(f'id="{prefix}-held-{web.WHIP}">', 1)[1].split("</tr>", 1)[0]
            assert "Waiting for a fresh inventory" in held
            assert not web.copied(held)


def test_overnight_preload_queues_without_writes_and_open_joins_it(tmp_path, monkeypatch):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        web.bridge(conn, (clock.now, {}, []))
    app = create_app(
        cfg, run_ingest=False, clock=clock, render_policy=Policy(max_age_s=60, hot_s=0)
    )
    entered, release, opening = Event(), Event(), Event()
    calls = []

    def screen(conn, now, cfg, params, ctx, mode):
        assert mode == "overnight"
        calls.append(mode)
        entered.set()
        assert release.wait(5)
        return [web.cand()], web.meta()

    cache = app.state.render_cache
    get = cache.get

    def visible_get(query, names, now, *, wait=False):
        opening.set()
        return get(query, names, now, wait=wait)

    monkeypatch.setattr(web.screener, "run_screen", screen)
    monkeypatch.setattr(cache, "get", visible_get)
    with TestClient(app) as client, closing(db.account_connection(cfg)) as account:

        def versions():
            return tuple(
                account.execute(f"PRAGMA {store}.data_version").fetchone()[0]
                for store in ("main", "market")
            )

        before = versions()
        release.set()
        assert client.get("/flip/preload/overnight").status_code == 204
        cache.settle()
        assert calls == ["overnight"]
        assert versions() == before
        assert web.count(account, "recommendation_exposures") == 0
        with account:
            account.execute("INSERT INTO settings VALUES ('new-input', '1')")
        entered.clear()
        release.clear()
        before = versions()
        try:
            first = client.get("/flip/preload/overnight")
            assert first.status_code == 204 and not first.content
            assert entered.wait(2), "worker should compute without keeping the HTTP request open"
            assert client.get("/flip/preload/overnight").status_code == 204
            with ThreadPoolExecutor(max_workers=1) as pool:
                opened = pool.submit(client.get, "/flip/section/overnight")
                assert opening.wait(2)
                assert versions() == before
                assert web.count(account, "recommendation_exposures") == 0
                release.set()
                page = opened.result(timeout=5)
            assert page.status_code == 200 and "Abyssal whip" in page.text
            assert calls == ["overnight", "overnight"]
            assert web.count(account, "recommendation_exposures") == 1
        finally:
            release.set()


def test_collapsed_overnight_stays_current_after_a_commit_and_keeps_what_if_keys(tmp_path):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    app = create_app(
        cfg, run_ingest=False, clock=clock, render_policy=Policy(max_age_s=60, hot_s=30)
    )
    cache = app.state.render_cache
    compute = cache.compute
    calls = []

    def observe(query, names, now):
        calls.append((dict(query), names))
        yield from compute(query, names, now)

    cache.compute = observe
    query = {"budget": "20m", "slots": "2"}
    warm = "/flip/preload/overnight?budget=20m&slots=2"
    with TestClient(app) as client, closing(db.account_connection(cfg)) as account:
        assert client.get(warm).status_code == 204
        cache.settle()
        assert calls == [(query, ("overnight",))]
        assert client.get(warm).status_code == 204
        cache.settle()
        assert len(calls) == 1
        with account:
            account.execute("INSERT INTO settings VALUES ('new-input', '1')")
        cache.settle()
        assert calls == [(query, ("overnight",))] * 2
        assert web.count(account, "recommendation_exposures") == 0
        assert client.get("/flip/section/overnight?budget=20m&slots=2").status_code == 200
        assert len(calls) == 2
        assert client.get("/flip/section/overnight?budget=30m&slots=2").status_code == 200
        assert calls[-1] == (query | {"budget": "30m"}, ("overnight",))


def _game(conn):
    return conn.execute("SELECT value_json FROM settings WHERE key = 'game'").fetchone()


@pytest.mark.parametrize("content", [_game, None], ids=["content", "every-commit"])
def test_a_commit_repeating_the_game_state_leaves_parts_until_asked(tmp_path, content):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    calls = []

    def compute(query, names, now):
        with closing(db.account_connection(cfg)) as conn, conn:
            conn.execute("BEGIN")
            game = _game(conn)
            calls.append(names)
            yield EXPIRES, now + 60
            for name in names:
                yield name, (name, game and game[0])

    def put(key, value):
        with closing(db.account_connection(cfg)) as c, c:
            c.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, value))

    cache = RenderCache(
        compute,
        lambda: 100,
        Policy(max_age_s=60, wait_s=0.01, hot_s=600),
        content=(
            (
                lambda c: (
                    content(c),
                    c.execute("SELECT value_json FROM settings WHERE key='beat'").fetchone(),
                )
            )
            if content is not None
            else None
        ),
    )
    cache.start(cfg)
    try:
        assert cache.get({}, ("strip", "buy"), 100, wait=True)["buy"].value == ("buy", None)
        put("beat", "1")  # a heartbeat leaves even the last part served to the next request
        cache.settle()
        assert len(calls) == (2 if content is None else 1)
        put("beat", "2")
        cache.settle()
        if content is None:  # every commit is worth recomputing ahead, as before
            assert calls == [("buy", "strip")] * 3
            return
        assert calls == [("buy", "strip")]
        assert cache.get({}, ("strip",), 100, wait=True)["strip"].fresh
        assert calls[-1] == ("strip",)
        release = Event()
        blocked = cache.run(lambda: release.wait(10))
        try:
            # The strip-only result does not drop the previous Buy now.
            older = cache.get({}, ("buy",), 100)["buy"]
            assert not older.fresh and older.value == ("buy", None)
        finally:
            release.set()
            blocked.result(timeout=10)
        cache.settle()
        assert calls[-1] == ("buy", "strip")  # strip was looked at since it was computed
        n = len(calls)
        put("game", "sold")  # the game state changed: everything asked for lately, ahead
        cache.settle()
        assert calls[n:] == [("buy", "strip")]
        with closing(db.market_connection(cfg)) as c:
            db.upsert_items(c, [(1, "One", False, 10, None, None, 10)], 100)
        cache.settle()
        assert calls[n + 1 :] == [("buy", "strip")]
        assert cache.get({}, ("buy",), 100)["buy"].value == ("buy", "sold")
    finally:
        cache.stop()


def test_repeated_bridge_save_does_not_recompute_buy_now_ahead(tmp_path):
    def save(conn, at, inventory):
        snapshot = web.bridge_snapshot(at, inventory=inventory) | {"bank_seen": web.NOW - 20}
        ge_bridge.save(conn, snapshot, at)

    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        save(conn, web.NOW - 20, [(web.WHIP, 1000)])
    app = create_app(
        cfg, run_ingest=False, clock=clock, render_policy=Policy(max_age_s=60, hot_s=600)
    )
    cache = app.state.render_cache
    compute = cache.compute
    calls = []

    def observe(query, names, now):
        calls.append(names)
        yield from compute(query, names, now)

    cache.compute = observe
    with TestClient(app) as client, closing(seed_connection(cfg)) as conn:
        assert client.get("/flip/section/buy?wait=1").status_code == 200
        cache.settle()
        # Even a buyer who just looked at the current result should not trigger a second
        # evaluation when the plugin next reports that same game state.
        assert cache.get({}, ("buy",), clock.now, wait=True)["buy"].fresh
        n = len(calls)
        save(conn, web.NOW - 10, [(web.WHIP, 1000)])
        cache.settle()
        assert len(calls) == n
        save(conn, web.NOW - 8, [(web.WHIP, 1000)])
        cache.settle()
        assert len(calls) == n
        assert "Abyssal whip" in client.get("/flip/section/sell?wait=1").text
        assert calls[-1] == ("sell",)
        save(conn, web.NOW - 5, [])  # sold: every recently asked part, ahead
        cache.settle()
        assert calls[-1] == ("sell", "buy")


def test_a_result_someone_saw_is_refreshed_ahead_when_it_expires(tmp_path):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    now, calls = [100], []

    def compute(query, names, at):
        calls.append(at)
        yield EXPIRES, at + 5
        for name in names:
            yield name, at

    cache = RenderCache(
        compute, lambda: now[0], Policy(max_age_s=60, hot_s=600), content=lambda conn: (None, None)
    )
    cache.start(cfg)
    try:
        assert cache.get({}, ("buy",), 100, wait=True)["buy"].value == 100
        now[0] = 106
        cache.settle()
        assert calls == [100, 106]
        now[0] = 112
        cache.settle()
        assert calls == [100, 106]
    finally:
        cache.stop()
