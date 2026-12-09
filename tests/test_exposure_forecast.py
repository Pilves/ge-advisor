"""Forecasts belong to the sampled response that precedes a buy."""

import json
from contextlib import closing
from threading import Event

import pytest
import test_ge_events as events
import test_web_trade_log as web
from fastapi.testclient import TestClient
from store_fixture import seed_connection
from test_offer_ledger import candidate, feed, snapshot
from test_web_buy_now import BONDS, full_slots

from ge_advisor import ge_bridge, ge_events, offer_ledger
from ge_advisor.web.app import create_app
from ge_advisor.web.render_cache import Policy

conn = events.conn


def sample(conn, ts, sold, recorded_ms=None, *, remaining=50):
    row = candidate(
        bid=976,
        remaining=remaining,
        expected_completed_qty=sold,
        sell_end_at=ts + 7200,
        shown={"panel": "plan"},
    )
    with conn:
        offer_ledger.persist_recommendations(
            conn,
            [row],
            now=ts,
            mode="session",
            window_end_ts=None,
            computed_at=ts - 2,
            recorded_at_ms=recorded_ms if recorded_ms is not None else ts * 1000,
        )


def test_delayed_event_uses_exact_sample_and_a_rebuild_preserves_it(conn):
    placed = events.T0 // 1000
    sample(conn, placed - 650, 8)
    sample(conn, placed - 200, 17.125)
    sample(conn, placed - 195, 19)  # deduped re-render
    sample(conn, placed - 200, 20, remaining=40)  # same-second collision, first sample wins
    sample(conn, placed + 200, 54)  # latest scalar has changed before the event arrives
    records = conn.execute(
        "SELECT rec_id, shown_ts, forecast_json FROM recommendation_exposures ORDER BY shown_ts"
    ).fetchall()
    assert len({r["rec_id"] for r in records}) == 1
    assert [json.loads(r["forecast_json"])["expected_sold_qty"] for r in records] == [8, 17.125, 54]
    ge_events.save(
        conn, events.batch(events.partial_buy_cancelled() + events.quick_sale(60)), events.NOW
    )
    query = (
        "SELECT status, shown_ts, expected_sold_qty, forecast_json, shown_json "
        "FROM event_offer_links"
    )
    link = conn.execute(query).fetchone()
    assert tuple(link)[:3] == ("app", placed - 200, 17.125)
    assert link["forecast_json"] == records[1]["forecast_json"]
    assert json.loads(link["shown_json"])["sell_end_at"] == placed - 200 + 7200
    earned = conn.execute("SELECT sum(profit_gp) FROM event_trips").fetchone()[0]
    assert earned > 0
    with conn:
        conn.execute("DELETE FROM recommendation_exposures")
        conn.execute("DELETE FROM screener_recommendations")
    ge_events.rebuild(conn)
    ge_events.link_buys(conn, events.NOW + 60, relink=True)
    assert tuple(conn.execute(query).fetchone()) == tuple(link)
    assert conn.execute("SELECT sum(profit_gp) FROM event_trips").fetchone()[0] == earned


@pytest.mark.parametrize(
    ("record_offset_ms", "receive_offset_s", "qualifies"),
    [
        (199, 60, True),
        (200, 60, False),
        (201, 60, False),
        (199, 0, False),
    ],
)
def test_response_must_precede_both_placement_and_server_receipt(
    conn, record_offset_ms, receive_offset_s, qualifies
):
    placed = events.T0 // 1000
    sample(conn, placed - 10, 7.5, events.T0 + record_offset_ms)
    placed_event = events.partial_buy_cancelled()[0] | {"t": events.T0 + 200}
    ge_events.save(conn, events.batch([placed_event]), placed + receive_offset_s)
    row = conn.execute("SELECT * FROM event_offer_links").fetchone()
    if not qualifies:
        assert row["status"] == "unknown"
        assert row["rec_id"] is None and row["shown_rec_id"] is None and row["shown_json"] is None
        assert row["bid_arm"] is None and row["ml_model"] is None
        return
    assert (row["status"], row["shown_ts"], row["rec_bid"]) == ("app", placed - 10, 976)
    assert row["expected_sold_qty"] == (7.5 if qualifies else None)
    assert (row["forecast_json"] is not None) == qualifies
    shown = json.loads(row["shown_json"])
    assert ("sell_end_at" in shown) == qualifies


def test_late_same_price_card_cannot_displace_the_earlier_affordable_match(conn):
    placed = events.T0 // 1000
    events.recommend(conn, 1, placed - 300, sold=9)
    events.recommend(conn, 2, placed, sold=99)
    with conn:
        conn.execute(
            "UPDATE screener_recommendations SET bid_arm='join', bid_ref=976 WHERE rec_id=1"
        )
        conn.execute("UPDATE screener_recommendations SET ml_model='new' WHERE rec_id=2")
        conn.execute(
            "UPDATE recommendation_exposures SET forecast_json=json_set(forecast_json,"
            "'$.recorded_at_ms', ?) WHERE rec_id=2",
            (events.T0 + 800,),
        )
    ge_events.save(conn, events.batch(events.partial_buy_cancelled()), events.NOW)
    row = conn.execute("SELECT * FROM event_offer_links").fetchone()
    assert (row["rec_id"], row["shown_rec_id"], row["expected_sold_qty"]) == (1, 1, 9)
    assert (row["ml_model"], row["bid_arm"], row["bid_test"]) == (None, "join", 1)


def test_snapshot_matching_uses_only_samples_before_the_placement_bracket(conn):
    placed = events.T0 // 1000
    sample(conn, placed - 60, 7.5)
    # This otherwise identical card is in a different bid-placement arm and arrived while
    # the slot could already have been occupied.
    row = candidate(bid=976, bid_arm="join", bid_ref=976, expected_completed_qty=19)
    with conn:
        offer_ledger.persist_recommendations(
            conn,
            [row],
            now=placed + 10,
            mode="session",
            window_end_ts=None,
            computed_at=placed,
            recorded_at_ms=(placed + 10) * 1000,
        )
    feed(conn, (0, {}), (60, {0: ("BUYING", events.ITEM, 976, 20, 0, 0)}))
    row = conn.execute(
        "SELECT recommendation_id,attribution_status FROM offer_lifecycles"
    ).fetchone()
    assert tuple(row) == (1, "EXACT")


@pytest.mark.parametrize("retry", [False, True])
def test_fast_game_clock_does_not_make_an_in_bracket_response_eligible(conn, retry):
    now = events.T0 // 1000
    ge_bridge.save(conn, snapshot(now + 5), now)
    sample(conn, now + 2, 10)
    occupied = snapshot(now + 10, {0: ("BUYING", events.ITEM, 976, 20, 0, 0)})
    if retry:
        ge_bridge.save(conn, snapshot(now + 5), now + 7)
    ge_bridge.save(conn, occupied, now + (10 if retry else 5))
    assert conn.execute("SELECT recommendation_id FROM offer_lifecycles").fetchone()[0] is None


def test_historical_exposure_has_no_verified_forecast_on_backfill(conn):
    placed = events.T0 // 1000
    events.recommend(conn, 1, placed - 20, sold=123, sampled=False)
    ge_events.save(conn, events.batch(events.partial_buy_cancelled()), events.NOW)
    row = conn.execute("SELECT * FROM event_offer_links").fetchone()
    assert row["rec_id"] == 1 and row["shown_ts"] == placed - 20
    assert row["forecast_json"] is None and row["expected_sold_qty"] is None
    assert json.loads(row["shown_json"])["forecast_source"] == "uncaptured"


def test_cached_page_records_served_sample_while_no_change_fragment_records_nothing(
    tmp_path, set_params
):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    set_params(bid_experiment=False)
    with closing(seed_connection(cfg)) as db:
        web.seed_market(db)
        full_slots(db, BONDS, cash=30_000)
    app = create_app(
        cfg, run_ingest=False, clock=clock, render_policy=Policy(warm=True, wait_s=0.01)
    )
    query = """
        SELECT e.shown_ts,e.forecast_json FROM recommendation_exposures e
        JOIN screener_recommendations r USING(rec_id)
        WHERE r.item_id=? AND e.forecast_json ->> '$.panel'='plan' ORDER BY e.shown_ts
    """
    with TestClient(app) as client, closing(seed_connection(cfg)) as db:
        assert web.row(client.get("/flip").text, "plan", web.WHIP)
        first = db.execute(query, (web.WHIP,)).fetchone()
        assert first is not None
        ready, release = Event(), Event()

        def block_worker():
            ready.set()
            assert release.wait(10)

        blocked = app.state.render_cache.run(block_worker)
        try:
            assert ready.wait(10)
            clock.now += offer_ledger.EXPOSURE_INTERVAL_S + 1
            payload = web.bridge_snapshot(clock.now, dict(enumerate(BONDS)))
            payload["inventory_cash"] = 30_000
            ge_bridge.save(db, payload, clock.now)
            assert client.get("/flip/section/buy", headers=web.HX).status_code == 204
            assert len(db.execute(query, (web.WHIP,)).fetchall()) == 1
            clock.now += 0.25
            assert web.row(client.get("/flip").text, "plan", web.WHIP)
            first, second = db.execute(query, (web.WHIP,)).fetchall()
            original, cached = [json.loads(r["forecast_json"]) for r in (first, second)]
            assert cached["computed_at"] == original["computed_at"] == web.NOW
            assert cached["recorded_at_ms"] == int(clock.now * 1000)
            assert second["shown_ts"] == int(clock.now)
        finally:
            release.set()
            blocked.result(timeout=10)


@pytest.mark.parametrize(
    ("first_request", "last_request", "same_card"),
    [
        (-6, -10, True),  # requests completed out of order
        (-6, -6, False),  # different cards in the same request second
        (-6, -1900, True),  # request waited beyond the window but its response was shown in time
    ],
)
def test_order_by_response_handoff_and_keep_exact_request_key(
    conn, first_request, last_request, same_card
):
    placed = events.T0 // 1000
    sample(conn, placed + first_request, 8, events.T0 - 550)
    row = candidate(bid=976, remaining=40, expected_completed_qty=19)
    if not same_card:
        row.numbers["bid_arm"], row.numbers["bid_ref"] = "join", 976
    with conn:
        offer_ledger.persist_recommendations(
            conn,
            [row],
            now=placed + last_request,
            mode="session",
            window_end_ts=None,
            computed_at=placed + last_request,
            recorded_at_ms=events.T0 - 150,
        )
    ge_events.save(conn, events.batch(events.partial_buy_cancelled()), events.NOW)
    link = conn.execute("SELECT * FROM event_offer_links").fetchone()
    assert link["expected_sold_qty"] == 19
    assert link["shown_ts"] == placed + last_request
    assert json.loads(link["shown_json"])["expected_sold_qty"] == 19
    assert json.loads(link["forecast_json"])["recorded_at_ms"] == events.T0 - 150


def test_provably_fast_event_clock_with_a_delayed_receipt_has_unknown_attribution(conn):
    placed = events.T0 // 1000
    events.recommend(conn, 1, placed - 4000, bid=900)
    sample(conn, placed - 10, 15, events.T0 - 6000)
    # A response served before receipt may still have followed actual placement.
    ge_events.save(conn, events.batch([events.partial_buy_cancelled()[0]]), placed - 5)
    row = conn.execute(
        "SELECT status,rec_id,shown_rec_id,forecast_json,bid_arm,ml_model FROM event_offer_links"
    ).fetchone()
    assert tuple(row) == ("unknown", None, None, None, None, None)


@pytest.mark.parametrize("path", ["/flip", "/flip/section/buy"])
@pytest.mark.parametrize("unsent", [False, True])
def test_capture_follows_the_final_body_send_and_uses_the_worker_clock(
    tmp_path, set_params, monkeypatch, path, unsent
):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    set_params(bid_experiment=False)
    with closing(seed_connection(cfg)) as db:
        web.seed_market(db)
        full_slots(db, BONDS, cash=30_000)
    app = create_app(cfg, run_ingest=False, clock=clock, render_policy=Policy(hot_s=0))

    # The request starts at NOW. The worker starts reading five seconds later and the server
    # hands off the final HTML a further two seconds later. Delay the writer again afterwards.
    get = app.state.render_cache.get

    def delayed_worker(*args, **kwargs):
        clock.now = web.NOW + 5
        return get(*args, **kwargs)

    monkeypatch.setattr(app.state.render_cache, "get", delayed_worker)
    persist = offer_ledger.persist_recommendations

    def slow_writer(*args, **kwargs):
        clock.now = web.NOW + 12
        return persist(*args, **kwargs)

    monkeypatch.setattr(offer_ledger, "persist_recommendations", slow_writer)

    class BodyHandoff:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            async def handoff(message):
                if message["type"] == "http.response.body" and not message.get("more_body"):
                    clock.now = web.NOW + 7.125
                    if unsent:
                        raise OSError("response body not handed off")
                await send(message)

            await self.app(scope, receive, handoff)

    app.add_middleware(BodyHandoff)
    with TestClient(app) as client, closing(seed_connection(cfg)) as db:
        if unsent:
            with pytest.raises(OSError, match="response body not handed off"):
                client.get(path, headers=web.HX)
            assert db.execute("SELECT count(*) FROM recommendation_exposures").fetchone()[0] == 0
            return
        response = client.get(path, headers=web.HX)
        assert response.status_code == 200 and web.row(response.text, "plan", web.WHIP)
        samples = db.execute(
            "SELECT shown_ts, forecast_json FROM recommendation_exposures"
        ).fetchall()
        assert samples
        for row in samples:
            forecast = json.loads(row["forecast_json"])
            assert (row["shown_ts"], forecast["computed_at"], forecast["recorded_at_ms"]) == (
                web.NOW,
                web.NOW + 5,
                web.NOW * 1000 + 7125,
            )


@pytest.mark.parametrize("prior", ["absent", "modern", "legacy", "legacy-panel"])
def test_sent_page_recovers_only_provably_newer_evidence_from_a_raced_offer(
    tmp_path, set_params, monkeypatch, prior
):
    from concurrent.futures import ThreadPoolExecutor

    from ge_advisor.web import cockpit

    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    set_params(bid_experiment=False)
    with closing(seed_connection(cfg)) as store:
        web.seed_market(store)
        full_slots(store, BONDS, cash=30_000)
        if prior != "absent":
            events.recommend(store, 1, web.NOW - 60, bid=1_001, sold=7, sampled=prior == "modern")
            if prior == "legacy-panel":
                with store:
                    store.execute(
                        "UPDATE screener_recommendations SET record_only=1 WHERE rec_id=1"
                    )
    app = create_app(cfg, run_ingest=False, clock=clock)
    run = cockpit.run_in_threadpool
    sent, release = Event(), Event()

    async def pause_writer(fn, *args):
        sent.set()
        assert await run(release.wait, 10)
        return await run(fn, *args)

    monkeypatch.setattr(cockpit, "run_in_threadpool", pause_writer)
    query = "SELECT * FROM event_offer_links"
    with (
        TestClient(app) as client,
        ThreadPoolExecutor(1) as pool,
        closing(seed_connection(cfg)) as store,
    ):
        page = pool.submit(client.get, "/flip")
        try:
            assert sent.wait(10)
            clock.now = web.NOW + 2
            e = events.partial_buy_cancelled()[0] | {
                "itemId": web.WHIP,
                "price": 1_001,
                "total": 29,
                "t": (web.NOW + 1) * 1000,
            }
            ge_events.save(store, events.batch([e], read_at=clock.now * 1000), clock.now)
            before = dict(store.execute(query).fetchone())
            assert before["status"] == ("unknown" if prior in ("absent", "legacy-panel") else "app")
        finally:
            release.set()
        assert web.row(page.result(timeout=10).text, "plan", web.WHIP)
        after = dict(store.execute(query).fetchone())
        if prior == "legacy":
            assert before == after
        else:
            assert after["status"] == "app" and after["shown_ts"] == web.NOW
            assert after["expected_sold_qty"] > 7
            assert json.loads(after["forecast_json"])["recorded_at_ms"] == web.NOW * 1000
            if prior == "legacy-panel":
                assert (after["shown_rec_id"], after["shown_json"]) == (1, before["shown_json"])
            else:
                assert json.loads(after["shown_json"])["recorded_at_ms"] == web.NOW * 1000


def test_own_pick_coverage_begins_at_the_first_response_handoff(conn):
    placed = events.T0 // 1000
    # This request began before the lookback window, but the first recorded card wasn't
    # served until after the window opened. The placed offer has a different bid.
    sample(conn, placed - 3600, 5, events.T0 - 1800 * 1000 + 1)
    e = events.partial_buy_cancelled()[0] | {"price": 800}
    ge_events.save(conn, events.batch([e]), events.NOW)
    assert conn.execute("SELECT status FROM event_offer_links").fetchone()[0] == "unknown"


def test_public_response_samples_only_the_visiting_account(tmp_path, set_params):
    from test_public_runtime import ONE, ORIGIN, device

    from ge_advisor import db
    from ge_advisor.accounts import Registry
    from ge_advisor.web.public import account_config, create_public_app, provision

    cfg = web.make_cfg(tmp_path / "market.db")
    registry = Registry(tmp_path / "registry.db", provision=lambda store: provision(cfg, store))
    clock = web.Clock(web.NOW)
    set_params(bid_experiment=False)
    with closing(db.market_connection(cfg)) as market:
        web.seed_market(market)
    app = create_public_app(
        cfg, registry=registry, origin=ORIGIN, clock=clock, render_policy=Policy(hot_s=0)
    )
    query = "SELECT json_extract(forecast_json, '$.recorded_at_ms') FROM recommendation_exposures"
    with TestClient(app, base_url=ORIGIN) as client:
        token, _ = registry.connect(ONE)
        guest = account_config(cfg, registry.device(token))
        with closing(db.account_connection(guest)) as account:
            full_slots(account, BONDS, cash=30_000)
            page = client.get("/flip", headers=device(token))
            assert web.row(page.text, "plan", web.WHIP)
            assert {row[0] for row in account.execute(query)} == {web.NOW * 1000}
        with closing(db.account_connection(cfg)) as owner:
            assert list(owner.execute(query)) == []


@pytest.mark.parametrize("same_second_reversed", [False, True])
def test_buy_links_to_selected_night_window_even_if_a_later_one_has_the_same_quote(
    conn, same_second_reversed
):
    placed = events.T0 // 1000
    displays = [(-1800, 9), (-1100, 22), (100, 9)]
    if same_second_reversed:
        displays[:2] = reversed(displays[:2])
    for offset_ms, hour in displays:
        sent_ms = placed * 1000 + offset_ms
        ts = sent_ms // 1000
        row = candidate(
            bid=976,
            shown={"panel": "night", "plan_sell_hour": hour},
            sell_start_at=placed + hour * 3600,
        )
        with conn:
            offer_ledger.persist_recommendations(
                conn,
                [row],
                now=ts,
                mode="overnight",
                window_end_ts=placed + 28800,
                computed_at=ts,
                recorded_at_ms=sent_ms,
            )
    assert conn.execute("SELECT count(*) FROM recommendation_exposures").fetchone()[0] == 3
    ge_events.save(conn, events.batch(events.partial_buy_cancelled()), events.NOW)
    link = conn.execute("SELECT forecast_json, shown_json FROM event_offer_links").fetchone()
    for field in ("forecast_json", "shown_json"):
        sample = json.loads(link[field])
        assert sample["plan_sell_hour"] == 22 and sample["sell_start_at"] == placed + 22 * 3600
