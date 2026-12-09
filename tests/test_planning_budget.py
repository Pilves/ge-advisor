"""Planning mode: the flip pages keep planning from the last known account when GE Bridge goes
stale, accept what-if budgets, and never feed either into forward recording."""

from contextlib import closing

import pytest
import test_web_trade_log as t
from fastapi import HTTPException
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import ge_bridge, screener
from ge_advisor.engine.model import Params
from ge_advisor.web import trade_log
from ge_advisor.web.app import create_app


def observation(at, cash):
    slots = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    return dict(
        saved_at=at,
        logged_in=True,
        bank_seen=at,
        bank_loaded=True,
        inventory_loaded=True,
        ge_loaded=True,
        bank_cash=0,
        inventory_cash=cash,
        slots=slots,
    )


P = Params()


def bridge(conn, at, *, cash=1_000_000, bank=3_000_000, logged_in=True):
    data = observation(at, cash)
    data["bank_cash"] = bank
    data["logged_in"] = logged_in
    data["slots"][0].update(state="BUYING", item_id=t.WHIP, price=2_000, qty=500, filled=100)
    data["slots"][1].update(state="SELLING", item_id=t.TBOW, price=9_000, qty=10, filled=0)
    ge_bridge.save(conn, data, at)


@pytest.fixture
def conn(tmp_path):
    cfg = t.make_cfg(tmp_path / "plan.db")
    with closing(seed_connection(cfg)) as c:
        yield cfg, c


def context(cfg, conn, now, **kw):
    return trade_log.plan_context(conn, now, cfg, frozenset(), P, **kw)


def test_each_budget_source(conn):
    cfg, c = conn
    ctx, budget = context(cfg, c, t.NOW)
    assert budget == {
        "source": "example",
        "amount": 14_000_000,
        "as_of": None,
        "slots": 8,
        "reserved_slots": 0,
        "freed": 0,
        "cancels": 0,
    }
    bridge(c, t.NOW - 1)
    ctx, budget = context(cfg, c, t.NOW)
    # Fresh: carried coins only, and only the six slots the snapshot shows empty.
    assert (budget["source"], budget["amount"], budget["slots"]) == ("live", 1_000_000, 6)
    assert ctx.slots == 6 and ctx.liquid == ctx.bankroll == 1_000_000
    _, night = context(cfg, c, t.NOW, mode="overnight")
    assert (night["source"], night["amount"]) == ("live", 4_000_000)


def test_stale_bridge_plans_the_last_snapshot_as_if_it_were_live(conn):
    cfg, c = conn
    bridge(c, t.NOW - 1)
    later = t.NOW + ge_bridge.MAX_AGE + 1
    # 1M carried; the open buy's unfilled gp stays in its offer and the sell offer's items are
    # stock. The 3M banked funds Overnight only, as with a fresh snapshot. The two occupied slots
    # stay occupied: offers keep trading while logged out.
    for mode, amount in (("session", 1_000_000), ("overnight", 4_000_000)):
        ctx, budget = context(cfg, c, later, mode=mode)
        assert budget == {
            "source": "last_seen",
            "amount": amount,
            "as_of": t.NOW - 1,
            "slots": 6,
            "reserved_slots": 0,
            "freed": 0,
            "cancels": 0,
        }
        assert ctx.liquid == ctx.bankroll == amount and ctx.slots == 6
    # The recorder's own context still refuses to size from a stale snapshot.
    assert trade_log.screen_context(c, later, cfg).liquid == 0


def test_logged_out_snapshot_keeps_its_last_cash_and_never_seen_bank_counts_zero(conn):
    cfg, c = conn
    data = observation(t.NOW - 1, 250_000)
    data.update(logged_in=False, bank_loaded=False, bank_seen=0, bank_cash=0)
    ge_bridge.save(c, data, t.NOW - 1)
    _, budget = context(cfg, c, t.NOW)
    assert (budget["source"], budget["amount"]) == ("last_seen", 250_000)


def test_what_if_overrides_are_validated_and_marked_manual(conn):
    cfg, c = conn
    bridge(c, t.NOW - 1)
    ctx, budget = context(cfg, c, t.NOW, budget=20_000_000, slots=3)
    assert budget == {
        "source": "manual",
        "amount": 20_000_000,
        "as_of": t.NOW,
        "slots": 3,
        "reserved_slots": 0,
        "freed": 0,
        "cancels": 0,
    }
    assert ctx.liquid == ctx.bankroll == 20_000_000
    _, only_slots = context(cfg, c, t.NOW, slots=2)
    assert (only_slots["source"], only_slots["amount"], only_slots["slots"]) == (
        "manual",
        1_000_000,
        2,
    )
    assert trade_log.what_if("20,000,000", "8", P) == (20_000_000, 8)
    assert trade_log.what_if("", "", P) == (None, None)
    for bad in (("0", ""), ("lots", ""), ("", "9"), ("", "0"), ("", "two")):
        with pytest.raises(HTTPException) as err:
            trade_log.what_if(*bad, P)
        assert err.value.status_code == 400
    with pytest.raises(HTTPException):
        trade_log.what_if("", "4", Params(members=False))


def test_pages_render_planning_and_what_if_budgets_and_keep_the_query_on_refresh(conn, monkeypatch):
    cfg, c = conn
    seen = []

    def run_screen(conn, now, cfg, params, ctx, mode="session"):
        seen.append((mode, ctx.liquid, ctx.slots))
        return [t.cand()], t.meta()

    monkeypatch.setattr(screener, "run_screen", run_screen)
    t.seed_market(c)
    bridge(c, t.NOW - 1)
    clock = t.Clock(t.NOW + ge_bridge.MAX_AGE + 1)
    with TestClient(create_app(cfg, run_ingest=False, clock=clock)) as client:
        page = client.get("/flip").text
        assert t.strip(page) == {"budget-source": "last_seen", "budget": "1000000", "slots": "6"}
        assert '<span class="mode-chip">Planning</span>' in page
        assert '<button type="submit">Apply plan</button>' in page
        assert '<span class="k">Budget (gp)</span>' in page
        assert '<span class="k">Free slots</span>' in page
        assert 'hx-get="/flip/section/buy"' in page and seen[-1] == ("session", 1_000_000, 6)
        assert "From your account as last seen 3 m ago: its offers and items stay" in page
        assert client.get("/overnight?budget=20m").status_code == 200
        assert client.get("/overnight?budget=twenty").status_code == 400
        page = client.get("/overnight?budget=20,000,000&slots=4").text
        assert t.strip(page) == {"budget-source": "manual", "budget": "20000000", "slots": "4"}
        query = "?budget=20%2C000%2C000&amp;slots=4"
        assert f'hx-get="/flip/section/buy{query}"' in page
        assert f'hx-get="/flip/section/overnight{query}"' in page
        morning = client.get("/flip/section/strip?budget=20m&slots=4&mode=morning").text
        assert '<input type="hidden" name="mode" value="morning">' in morning
        assert 'href="/flip?mode=morning">Use account values' in morning
        client.get("/flip/section/overnight?budget=20,000,000&slots=4")
        assert seen[-1] == ("overnight", 20_000_000, 4)
        assert client.get("/flip?slots=9").status_code == 400
    # What-if rows are not saved as advice shown for the account; planning rows are.
    shown = c.execute("SELECT count(*) FROM screener_recommendations").fetchone()[0]
    assert shown >= 1
    with TestClient(create_app(cfg, run_ingest=False, clock=clock)) as client:
        client.get("/flip?budget=1,000,000")
    assert c.execute("SELECT count(*) FROM screener_recommendations").fetchone()[0] == shown


def test_stale_market_data_still_pauses_a_planning_page(conn):
    cfg, c = conn
    bridge(c, t.NOW - 1)
    with TestClient(create_app(cfg, run_ingest=False, clock=t.Clock(t.NOW + 1000))) as client:
        page = client.get("/flip?budget=20,000,000").text
    assert t.strip(page)["budget-source"] == "manual" and t.strip(page)["budget"] == "20000000"
    assert 'data-reason="stale"' in page


def test_the_cockpit_offers_no_hand_entry_with_or_without_ge_bridge(conn, monkeypatch):
    cfg, c = conn
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: ([], t.meta()))
    hooks = ("/offers", "/import", "data-import-review", "by hand")
    with TestClient(create_app(cfg, run_ingest=False, clock=t.Clock(t.NOW))) as client:
        page = client.get("/flip").text
        assert '<a href="/connect">GE Bridge is not linked</a></p>' in page
        assert not any(hook in page for hook in hooks)
        bridge(c, t.NOW - 1)
        page = client.get("/flip").text
    assert not any(hook in page for hook in hooks)
