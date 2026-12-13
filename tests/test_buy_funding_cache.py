"""A new reservation can consume a displayed buy plan even if carried cash is unchanged."""

from contextlib import closing
from threading import Event

import pytest
import test_web_trade_log as web
from fastapi.testclient import TestClient
from store_fixture import seed_connection
from test_web_buy_now import BONDS, full_slots

from ge_advisor import ge_bridge, offer_ledger, screener
from ge_advisor.engine import overnight_signals
from ge_advisor.engine.verdict import Call
from ge_advisor.web import trade_log
from ge_advisor.web.app import create_app
from ge_advisor.web.render_cache import Policy


@pytest.mark.parametrize("change", ["raise", "spent", "unknown_cash", "occupied", "reserved"])
def test_pending_buy_refresh_withdraws_unfunded_tickets(tmp_path, monkeypatch, set_params, change):
    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    set_params(bid_experiment=False)
    original = trade_log.slot_call

    def slot_call(**values):
        if values["side"] == "buy" and values["price"] == 11:
            return Call("behind", "reprice", price=14, qty=10_000, unit_profit=1)
        return original(**values)

    monkeypatch.setattr(trade_log, "slot_call", slot_call)
    dip = {
        "item_id": web.TBOW,
        "name": "Twisted bow",
        "buy_limit": 1000,
        "limit_used": 0,
        "buy_limit_group": None,
        "dip": overnight_signals.Dip(960, 1039, -0.04, 11, 9, at_ask_units=5000),
    }
    monkeypatch.setattr(screener, "dip_rows", lambda *args, **kwargs: [dip])
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        full_slots(conn, BONDS, cash=30_000)
    app = create_app(
        cfg, run_ingest=False, clock=clock, render_policy=Policy(warm=True, wait_s=0.01)
    )
    with TestClient(app) as client, closing(seed_connection(cfg)) as conn:
        page = client.get("/flip")
        ticket = web.row(page.text, "plan", web.WHIP)
        assert web.copied(ticket)["Qty"] == 29
        assert 'data-next="buy"' in ticket
        assert web.copied(web.row(page.text, "daylow", web.TBOW))["Qty"] == 31
        assert 'data-required-gp="29760" data-required-slots="1"' in page.text

        ready, release = Event(), Event()

        def hold_worker():
            ready.set()
            assert release.wait(10)

        blocked = app.state.render_cache.run(hold_worker)
        try:
            assert ready.wait(10)
            # Enough time for a second real exposure to be written if a withdrawn ticket leaks.
            clock.now += offer_ledger.EXPOSURE_INTERVAL_S + 1
            slots = dict(enumerate(BONDS))
            if change == "raise":
                slots[0] = ("BUYING", web.DAGGER, 11, 10_000, 0, 0)
            if change == "occupied":
                slots[7] = BONDS[0]
            inventory = [(web.WHIP, 40)] if change == "reserved" else None
            payload = web.bridge_snapshot(clock.now, slots, inventory=inventory)
            payload["inventory_cash"] = 100 if change == "spent" else 30_000
            payload["inventory_loaded"] = change != "unknown_cash"
            ge_bridge.save(conn, payload, clock.now)

            fragment = client.get("/flip/section/buy", headers=web.HX)
            assert fragment.status_code == 200  # 204 would leave the old buttons live.
            dip_fragment = client.get("/flip/section/daylow", headers=web.HX)
            assert dip_fragment.status_code == 200
            assert web.row(dip_fragment.text, "daylow", web.TBOW) is None
            for response in (fragment, client.get("/flip")):
                assert 'data-buy-funding-pending="1"' in response.text
                assert web.row(response.text, "plan", web.WHIP) is None
                assert web.row(response.text, "daylow", web.TBOW) is None
                assert 'data-next="buy"' not in response.text
            assert (
                conn.execute(
                    "SELECT count(*) FROM recommendation_exposures WHERE shown_ts = ?", (clock.now,)
                ).fetchone()[0]
                == 0
            )
        finally:
            release.set()
            blocked.result(timeout=10)

        fresh = client.get("/flip/section/buy?wait=1")
        assert fresh.status_code == 200 and "data-buy-funding-pending" not in fresh.text
        assert web.row(client.get("/flip/section/daylow?wait=1").text, "daylow", web.TBOW) is None
        if change in ("occupied", "reserved"):
            assert "data-next-up" in fresh.text and 'data-next="buy"' not in fresh.text
            assert web.row(client.get("/flip/section/daylow?budget=30000").text, "daylow", web.TBOW)
            clock.now += 1
            payload.update(saved_at=clock.now, logged_in=False)
            ge_bridge.save(conn, payload, clock.now)
            assert web.row(client.get("/flip/section/daylow?wait=1").text, "daylow", web.TBOW)
        else:
            assert web.row(fresh.text, "plan", web.WHIP) is None
        if change == "raise":
            assert "30,000 gp of your carried coins is reserved" in fresh.text
            sell = client.get("/flip/section/sell?wait=1")
            assert "Raise to" in web.row(sell.text, "slot", 0)


def test_new_exact_placement_withdraws_the_old_buy_until_slots_and_coins_are_confirmed(
    tmp_path,
    set_params,
):
    from test_allowance_followup import offer, post

    cfg = web.make_cfg(tmp_path / "market.db")
    clock = web.Clock(web.NOW)
    set_params(bid_experiment=False)
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        full_slots(conn, BONDS, cash=30_000)
        post(conn, clock.now, [{"t": (clock.now - 20) * 1000, "type": "login"}])
    app = create_app(
        cfg, run_ingest=False, clock=clock, render_policy=Policy(warm=True, wait_s=0.01)
    )
    with TestClient(app) as client, closing(seed_connection(cfg)) as conn:

        def buy(path="/flip/section/buy", **kwargs):
            resp = client.get(path, **kwargs)
            assert resp.status_code == 200
            return resp.text

        assert web.copied(web.row(buy("/flip"), "plan", web.WHIP))["Qty"] == 29
        # Recording the first page can invalidate the strip. Follow the normal
        # refresh path before blocking the worker to exercise stale responses.
        assert "buy-snapshot-pending" not in buy("/flip/section/strip?wait=1")
        ready, release = Event(), Event()

        def pause():
            ready.set()
            assert release.wait(10)

        blocked = app.state.render_cache.run(pause)
        try:
            assert ready.wait(10)
            clock.now += 10
            at = clock.now - 2
            # 410 units at 73 gp consume 29,930 gp and occupy the last empty slot.
            # This is another item entirely; suppressing a duplicate family cannot fund the Whips.
            key = {"slot": 7, "item": web.DAGGER, "qty": 410}
            post(
                conn,
                clock.now,
                [
                    offer(at, "placed", **key),
                    offer(at + 1, "fill", done=1, gp=73, **key) | {"qty": 1},
                ],
            )
            for path in ("/flip", "/flip/section/buy", "/flip/section/buy?wait=1"):
                response = buy(path)
                assert 'data-buy-funding-pending="1"' in response
                assert web.row(response, "plan", web.WHIP) is None
            assert 'data-buy-snapshot-pending="1"' in buy("/flip/section/strip")
            assert 'data-buy-snapshot-pending="1"' in buy("/flip/section/sell")
        finally:
            release.set()
            blocked.result(timeout=10)
        assert 'data-buy-funding-pending="1"' in buy("/flip/section/buy?wait=1")
        # An entirely explicit what-if budget remains usable even while the live purse is unknown.
        manual = buy("/flip/section/buy?budget=30000&slots=1")
        assert web.row(manual, "plan", web.WHIP) is not None
        assert 'data-buy-funding-pending="1"' in buy("/flip/section/buy?budget=30000")
        # Cancel/clear can return unspent escrow, but one unit was already purchased. A later
        # board must confirm the cash and slot before publishing a new actual-size plan.
        clock.now += 2
        post(
            conn,
            clock.now,
            [
                offer(clock.now - 1, "cancelled", done=1, **key),
                offer(clock.now, "cleared", done=1, state="CANCELLED_BUY", **key),
            ],
        )
        assert 'data-buy-funding-pending="1"' in buy("/flip")
        clock.now += 2
        payload = web.bridge_snapshot(clock.now, dict(enumerate(BONDS)))
        payload["inventory_cash"] = 30_000 - 73
        ge_bridge.save(conn, payload, clock.now)
        resumed = buy("/flip/section/buy?wait=1")
        assert 'data-buy-funding-pending="1"' not in resumed
        assert web.row(resumed, "plan", web.WHIP) is not None


@pytest.mark.parametrize("ending", ["working", "cancelled", "completed"])
def test_new_fill_on_existing_buy_cannot_finance_a_plan_using_its_old_refund(tmp_path, ending):
    from test_allowance_followup import offer, post

    cfg = web.make_cfg(tmp_path / "market.db")
    now = web.NOW
    old = now - 7200
    qty, paid = 10_000, 73
    key = {"qty": qty, "slot": 7, "item": web.DAGGER}

    def snapshot(conn, at, filled=None, cash=0):
        slots = (
            {} if filled is None else {7: ("BUYING", web.DAGGER, paid, qty, filled, paid * filled)}
        )
        ge_bridge.save(conn, web.bridge_snapshot(at, slots) | {"inventory_cash": cash}, at)

    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        snapshot(conn, old - 1, cash=paid * qty)
        snapshot(conn, old + 5, 0)
        snapshot(conn, old + 20, 100)
        snapshot(conn, now - 30, 100)
        post(
            conn,
            now - 29,
            [
                offer(old, "placed", **key),
                offer(old + 10, "fill", done=100, gp=100 * paid, **key) | {"qty": 100},
            ],
        )
    with (
        TestClient(create_app(cfg, run_ingest=False, clock=lambda: now)) as client,
        closing(seed_connection(cfg)) as conn,
    ):
        page = client.get("/flip").text
        assert web.strip(page)["budget"] == str(9900 * paid)
        assert web.row(page, "plan", web.WHIP)
        done = qty if ending == "completed" else qty - 1
        events = [
            offer(now - 10, "fill", done=done, gp=(done - 100) * paid, **key) | {"qty": done - 100}
        ]
        if ending != "working":
            state = "BOUGHT" if ending == "completed" else "CANCELLED_BUY"
            events.extend(
                [
                    offer(now - 9, ending, done=done, state=state, **key),
                    offer(now - 8, "cleared", done=done, state=state, **key),
                ]
            )
        post(conn, now - 7, events)
        page = client.get("/flip").text
        assert web.strip(page)["budget"] == "0"
        assert web.row(page, "plan", web.WHIP) is None
        assert web.row(client.get("/flip/section/buy").text, "plan", web.WHIP) is None
        snapshot(
            conn,
            now - 3,
            done if ending == "working" else None,
            cash=paid if ending == "cancelled" else 0,
        )
        confirm = client.get("/flip").text
        # Recent activity keeps the still-working last unit in escrow.
        assert web.strip(confirm)["budget"] == (str(paid) if ending == "cancelled" else "0")
