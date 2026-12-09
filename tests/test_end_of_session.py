"""End of session ("Done for today"): leave or cancel open buys, the money and slots the overnight
bids may use, and the guard that the checklist never asks for more gp or offers than there will be
(across a grid of GE Bridge states)."""

from contextlib import closing
from dataclasses import replace

import pytest

from ge_advisor import db, ge_bridge, screener
from ge_advisor.engine import end_of_session, overnight_signals
from ge_advisor.engine.model import Candidate
from ge_advisor.web import cockpit, trade_log

# --- pure rules -------------------------------------------------------------------------------


def test_an_open_buy_stays_only_as_tonights_bid_or_a_dip_bid_at_no_higher_a_price():
    call = end_of_session.open_buy_call
    assert call(950, 100, 0, 950, None) == end_of_session.BuyCall("leave", "tonight's bid", 95_000)
    assert call(951, 100, 0, 950, None).action == "cancel"
    assert call(940, 100, 0, None, 940) == end_of_session.BuyCall("leave", "at a dip", 94_000)
    # A day bid: not one of tonight's, so its unspent gp goes to the overnight plan.
    day = call(1_000, 100, 30_000, None, None)
    assert day == end_of_session.BuyCall("cancel", "priced for the day", 70_000)
    assert end_of_session.freed_gp(1_000, 100, 120_000) == 0  # never negative


def test_budget_counts_coins_cancels_and_collects_never_listed_sells():
    money = end_of_session.budget(
        5_000_000, [1_000_000, -5], [700_000, 0], 8, staying=2, listing=3, leaving=1
    )
    assert (money.amount, money.freed, money.collect) == (6_700_000, 1_000_000, 700_000)
    assert money.slots == 8 - 2 - 3 - 1
    assert end_of_session.budget(-10, [], [], 8, staying=6, listing=4, leaving=0).slots == 0


def test_fit_keeps_rows_while_both_gp_and_slots_last():
    rows = [{"cost": 400}, {"cost": 700}, {"cost": 300}, {"cost": 100}]
    assert end_of_session.fit(rows, 1_000, 8) == [{"cost": 400}, {"cost": 300}, {"cost": 100}]
    assert end_of_session.fit(rows, 10_000, 2) == rows[:2]
    assert end_of_session.fit(rows, 0, 8) == [] and end_of_session.fit([{"cost": 0}], 5, 1) == []


def test_the_night_range_is_the_replay_per_slot_scaled_down_never_up():
    lo, hi = end_of_session.night_range([2_500_000, 5_000_000], [1_250_000])
    assert (lo, hi) == (2 * 45_600 + 12_400, 2 * 79_900 + 26_300)


# --- a grid of bridge states through the cockpit ------------------------------------------------

NOW = 1795035900  # Wed 2026-11-18 21:05Z, 23:05 in Tallinn: the end of a session
A, B, C, D, E, F, G, H = range(1001, 1009)  # items in GE slots
REAL_HOLDINGS_VIEW = trade_log.holdings_view
PICKS = range(2001, 2013)  # items the overnight screen passes


@pytest.fixture
def setup(tmp_path, monkeypatch):
    import test_web_trade_log as web

    cfg = web.make_cfg(tmp_path / "eos.db")
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((NOW - 400,), []))
    monkeypatch.setattr(screener, "rule_quotes", lambda *a, **kw: {})
    monkeypatch.setattr(screener, "hour_dip_bids", lambda *a, **kw: {})
    monkeypatch.setattr(screener, "recent_hours", lambda *a, **kw: ({}, frozenset()))
    held = []
    monkeypatch.setattr(
        trade_log, "holdings_view", lambda *a, **kw: {"rows": list(held), "leftovers": []}
    )
    dip = overnight_signals.Dip(1_000, 1_100, -0.05, 10, 10, at_ask_units=10**9)
    monkeypatch.setattr(
        screener,
        "dip_rows",
        lambda *a, **kw: [
            {
                "item_id": 3001 + k,
                "name": f"Dip {k}",
                "dip": dip,
                "buy_limit": 10**6,
                "limit_used": 0,
                "buy_limit_group": None,
            }
            for k in range(3)
        ],  # fmt: skip
    )

    def run_screen(conn, now, cfg_, params, ctx, mode="session"):
        # Sized like the real rule: one slot's share of the plan's cash; the first is oversized
        # on purpose, so only the final guard keeps the plan within the money.
        share = max(0, ctx.liquid) // max(1, ctx.slots or 1)
        cands = []
        for k, item_id in enumerate(PICKS):
            bid = 1_000
            qty = (share // bid) * (3 if k == 0 else 1)
            cands.append(
                Candidate(
                    item_id,
                    f"Pick {k}",
                    True,
                    (),
                    (),
                    bid=bid,
                    ask=1_200,
                    unit_profit=176,
                    qty=qty,
                    capital_tied=bid * qty,
                    ep=1_000.0 - k,
                )  # fmt: skip
            )
        return cands, {"plan_slots": ctx.slots}

    monkeypatch.setattr(screener, "run_screen", run_screen)
    return cfg, held


def save(
    cfg, slots, *, cash=1_000_000, bank=0, logged_in=True, at=NOW - 30, legacy=False, inventory=None
):
    rows = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    for i, (state, item, price, qty, filled, spent) in slots.items():
        rows[i].update(state=state, item_id=item, price=price, qty=qty, filled=filled, spent=spent)
        if not legacy:
            rows[i].update(collected_qty=0, collected_gp=0)
    payload = dict(saved_at=at, logged_in=logged_in, bank_seen=at, bank_loaded=True,
                   inventory_loaded=True, ge_loaded=True, bank_cash=bank, inventory_cash=cash,
                   slots=rows, inventory=inventory or [])  # fmt: skip
    with closing(db.account_connection(cfg)) as conn, conn:
        ge_bridge.save(conn, payload, at)


def checklist(cfg, query=None):
    with closing(db.account_connection(cfg)) as conn, conn:
        conn.execute("BEGIN")
        return cockpit.Cockpit(conn, NOW, cfg, query or {}).end_of_session


def expected_collect(slots):
    total = 0
    for state, _, price, qty, _filled, spent in slots.values():
        if state == "SOLD" or state == "CANCELLED_SELL":
            # These fixtures use uncapped sell limits divisible by 50; allocating all
            # improvement to one unit realizes the maximum possible total tax.
            assert price % 50 == 0
            total += spent - spent // 50
        elif state in ("BOUGHT", "CANCELLED_BUY"):
            total += max(0, price * qty - spent)
    return total


GRID = {
    "every slot a day buy": (
        {i: ("BUYING", A + i, 2_000, 1_000, 0, 0) for i in range(8)}, dict(cash=500_000), 0
    ),
    "buys and sells": (
        {0: ("BUYING", A, 2_000, 1_000, 100, 200_000), 1: ("BUYING", B, 5_000, 200, 0, 0),
         2: ("SELLING", C, 900, 1_000, 10, 9_000), 3: ("SELLING", D, 300, 500, 0, 0),
         4: ("SELLING", E, 70_000, 3, 1, 70_000)},
        dict(cash=3_000_000, bank=10_000_000), 0,
    ),
    "finished offers uncollected": (
        {0: ("SOLD", A, 1_500, 1_000, 1_000, 1_520_000), 1: ("BOUGHT", B, 800, 500, 500, 395_000),
         2: ("CANCELLED_BUY", C, 2_000, 300, 120, 240_000),
         3: ("CANCELLED_SELL", D, 4_000, 50, 20, 80_000)},
        dict(cash=200_000), 0,
    ),
    "no free cash": ({i: ("SELLING", A + i, 1_000, 10, 0, 0) for i in range(4)}, dict(cash=0), 0),
    "logged out": (
        {0: ("BUYING", A, 3_000, 2_000, 500, 1_500_000), 1: ("SELLING", B, 1_000, 100, 0, 0)},
        dict(cash=4_000_000, bank=6_000_000, logged_in=False), 0,
    ),
    "inventory full of unsold stock": ({}, dict(cash=8_000_000), 12),
}  # fmt: skip


@pytest.mark.parametrize("name", GRID)
def test_the_checklist_never_asks_for_more_gp_or_offers_than_there_will_be(setup, name):
    cfg, held = setup
    slots, kw, n_held = GRID[name]
    held[:] = [
        {"item_id": 4001 + k, "name": f"Held {k}", "qty": 100, "listed_qty": 0, "avg_cost": 900,
         "verdict": "list", "suggested_ask": 1_000, "market_ask": 1_000, "break_even": 919,
         "note": None, "cost_status": "full"}
        for k in range(n_held)
    ]  # fmt: skip
    save(cfg, slots, **kw)
    eos = checklist(cfg)
    m = eos["money"]
    sells = sum(s[0] == "SELLING" for s in slots.values())
    buys = {i: s for i, s in slots.items() if s[0] == "BUYING"}
    # Every day buy is cancelled (none is tonight's bid): its unspent gp comes back.
    assert all(b["call"].action == "cancel" for b in eos["open_buys"])
    freed = sum(price * qty - spent for _, _, price, qty, _, spent in buys.values())
    stale = not kw.get("logged_in", True)
    cash = kw["cash"] + kw.get("bank", 0)  # bank seen at the snapshot: counted live and stale
    assert m.amount == cash + freed + expected_collect(slots)
    listing = (
        n_held
        + sum(s[0] in ("BOUGHT", "CANCELLED_BUY") and s[4] > 0 for s in slots.values())
        + sum(s[4] > 0 for s in buys.values())
        # No market or stored ask for the returned sell stock in this grid.
    )
    assert m.slots == max(0, 8 - sells - listing)
    # The invariant: never more offers than slots, never more gp than there will be.
    assert len(eos["rows"]) <= m.slots
    assert sum(r["cost"] for r in eos["rows"]) <= m.amount
    assert eos["placed"] + eos["idle"] == m.amount
    assert eos["source"] == ("last_seen" if stale else "live")
    if m.slots == 0 or m.amount == 0:
        assert eos["rows"] == []
    else:
        assert eos["rows"], name
        low, high = eos["range"]
        assert 0 < low < high


def test_a_buy_that_already_is_tonights_bid_stays_and_keeps_its_seat(setup, monkeypatch):
    cfg, _ = setup
    tonight = Candidate(PICKS[0], "Pick 0", True, (), (), bid=1_000)
    monkeypatch.setattr(screener, "rule_quotes", lambda *a, **kw: {0: tonight})
    monkeypatch.setattr(screener, "hour_dip_bids", lambda *a, **kw: {B: 5_000})
    save(cfg, {0: ("BUYING", PICKS[0], 1_000, 500, 0, 0), 1: ("BUYING", B, 5_000, 20, 0, 0),
               2: ("BUYING", C, 3_000, 100, 0, 0)}, logged_in=False)  # fmt: skip
    eos = checklist(cfg)
    calls = {b["item_id"]: (b["call"].action, b["call"].why) for b in eos["open_buys"]}
    assert calls == {
        PICKS[0]: ("leave", "tonight's bid"),
        B: ("leave", "at a dip"),
        C: ("cancel", "priced for the day"),
    }
    # Two slots stay with the buys left; their items are not placed again, and the next best
    # pick takes the seat (the stale screen did not exclude them).
    assert eos["money"].slots == 6 and eos["money"].freed == 300_000
    placed = [r["item_id"] for r in eos["rows"]]
    assert PICKS[0] not in placed and B not in placed
    assert placed[:6] == list(PICKS[1:7])


def test_held_rows_take_the_views_list_price_and_list_dips_at_their_usual_price():
    row = {"item_id": 1, "name": "x", "qty": 50, "listed_qty": 10, "verdict": "list",
           "suggested_ask": 1_000, "market_ask": 990, "break_even": 950, "note": None}  # fmt: skip
    until = NOW + 2 * 86400
    plain = cockpit.night_hold_row(row, None, until)
    assert (plain["verb"], plain["price"], plain["qty"], plain["deadline"]) == (
        "List at",
        1_000,
        50,
        None,
    )
    dip = {"verdict": "hold", "ask": 1_080, "depth": -0.06}
    held = cockpit.night_hold_row(row, dip, until)
    assert (held["price"], held["deadline"], held["why"]) == (
        1_080,
        until,
        "6.0% under its 24 h price",
    )
    # Never under the view's price, even in a dip.
    assert cockpit.night_hold_row(row, dip | {"ask": 990}, until)["price"] == 1_000
    under = cockpit.night_hold_row(row | {"verdict": "hold", "suggested_ask": 950}, None, until)
    assert (under["price"], under["deadline"]) == (950, until)
    cut = cockpit.night_hold_row(row | {"verdict": "cut", "note": "held 50 h"}, dip, until)
    assert (cut["verb"], cut["price"], cut["why"]) == ("Cut", 1_000, "held 50 h")
    unknown = cockpit.night_hold_row(row | {"suggested_ask": None}, None, until)
    assert unknown["price"] == 990  # cost unknown: the market ask
    assert cockpit.night_hold_row(row | {"qty": 0}, None, until)["verb"] is None


def test_night_mode_page_keeps_its_mode_through_refreshes_and_offers_a_way_back(setup):
    import test_web_trade_log as web
    from fastapi.testclient import TestClient

    from ge_advisor.web.app import create_app

    cfg, _ = setup
    save(
        cfg, {0: ("SOLD", A, 1_500, 1_000, 1_000, 1_520_000), 1: ("BUYING", B, 2_000, 1_000, 0, 0)}
    )
    with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(NOW))) as client:
        normal = client.get("/flip").text
        page = client.get("/flip?mode=night").text
        section = client.get("/flip/section/night?mode=night").text
        strip = client.get("/flip/section/strip?mode=night").text
    assert 'href="/flip?mode=night">Plan overnight offers' in normal and 'id="night"' not in normal
    assert 'id="night"' in page and 'id="sell"' not in page and 'id="buy"' not in page
    assert f'hx-get="/flip/section/night?mode=night&amp;started={NOW}"' in section
    assert 'href="/flip">Back to trading' in section and "Plan overnight offers</a>" not in strip
    assert 'id="eos-collect-0"' in section and ">Cancel<" in section
    assert 'id="eos-place-2001"' in section


def test_an_item_to_list_takes_one_slot_however_many_sources_its_units_come_from(setup):
    cfg, held = setup
    # 386 carried darts that are also the filled part of a buy being cancelled: one listing.
    held[:] = [{"item_id": A, "name": "Darts", "qty": 386, "listed_qty": 0, "avg_cost": 201,
                "verdict": "list", "suggested_ask": 212, "market_ask": 212, "break_even": 206,
                "note": None, "cost_status": "full"}]  # fmt: skip
    save(cfg, {0: ("BUYING", A, 201, 9_616, 386, 77_586), 1: ("BOUGHT", B, 800, 50, 50, 40_000),
               2: ("CANCELLED_BUY", B, 800, 50, 10, 8_000)})  # fmt: skip
    assert checklist(cfg)["money"].listing == 2  # the darts, and item B from two finished buys


def test_a_left_buy_keeps_its_whole_buy_limit_family_out_of_the_plan(setup, monkeypatch):
    from ge_advisor import reference_data
    from ge_advisor.reference_data import BuyLimitGroup

    cfg, _ = setup
    family = BuyLimitGroup(77, "Family", (PICKS[0], PICKS[1]), "test", "2026-11-18")
    monkeypatch.setattr(reference_data, "load_buy_limit_groups", lambda: (family,))
    plain = screener.run_screen

    def grouped(*a, **kw):
        cands, meta = plain(*a, **kw)
        return [
            replace(c, buy_limit_group=77) if c.item_id in (PICKS[0], PICKS[1]) else c
            for c in cands
        ], meta

    monkeypatch.setattr(screener, "run_screen", grouped)
    tonight = Candidate(PICKS[0], "Pick 0", True, (), (), bid=1_000)
    monkeypatch.setattr(screener, "rule_quotes", lambda *a, **kw: {0: tonight})
    save(cfg, {0: ("BUYING", PICKS[0], 1_000, 500, 0, 0)}, logged_in=False)
    eos = checklist(cfg)
    assert [b["call"].action for b in eos["open_buys"]] == ["leave"]
    placed = [r["item_id"] for r in eos["rows"]]
    assert PICKS[0] not in placed and PICKS[1] not in placed and placed


def test_a_what_if_plans_exactly_the_budget_typed(setup):
    cfg, _ = setup
    save(
        cfg, {0: ("SOLD", A, 1_500, 1_000, 1_000, 1_520_000), 1: ("BUYING", B, 2_000, 1_000, 0, 0)}
    )
    m = checklist(cfg, {"budget": "5000000", "slots": "4"})["money"]
    assert (m.amount, m.freed, m.collect) == (5_000_000, 0, 0)


def test_eight_hour_plan_is_anchored_on_click_and_expires_on_refresh(setup, monkeypatch):
    from urllib.parse import parse_qs, urlsplit

    import test_web_trade_log as web
    from fastapi.testclient import TestClient

    from ge_advisor.web.app import create_app

    cfg, _ = setup
    clock = web.Clock(NOW)
    horizons = []
    old_screen = screener.run_screen

    def screen(conn, now, cfg_, params, ctx, mode="session"):
        if mode == "overnight":
            horizons.append(params.horizon_h)
        return old_screen(conn, now, cfg_, params, ctx, mode)

    monkeypatch.setattr(screener, "run_screen", screen)
    monkeypatch.setattr(
        screener, "recent_bucket_ts", lambda conn, now, *a, **kw: ((now - 400,), [])
    )
    with TestClient(create_app(cfg, run_ingest=False, clock=clock)) as client:
        # Click the public link, keeping the what-if budget and slot count for the whole plan.
        opened = client.get("/flip?budget=300000&slots=2&mode=night")
        assert opened.status_code == 200
        query = urlsplit(str(opened.url)).query
        assert parse_qs(query) == {
            "started": [str(NOW)],
            "mode": ["night"],
            "budget": ["300000"],
            "slots": ["2"],
        }
        assert 'data-buy-until="' + str(NOW + 28800) + '"' in opened.text
        assert "Wed 23:05 EET" in opened.text and "Thu 07:05 EET" in opened.text
        assert opened.text.index('id="night-orders"') < opened.text.index('class="night-checklist"')
        assert 8.0 in horizons
        clock.now += 4 * 3600
        refreshed = client.get("/flip/section/night?" + query)
        assert refreshed.status_code == 200 and "Thu 07:05 EET" in refreshed.text
        assert "Wed 23:05 EET" in client.get("/flip?" + query).text
        assert horizons[-1] == 4.0
        clock.now += 4 * 3600
        expired = client.get("/flip/section/night?" + query)
        assert expired.status_code == 200
        assert "buy window has ended" in expired.text and "Review my offers" in expired.text
        assert (
            'data-copy-label="Buy"' not in expired.text and 'id="night-orders"' not in expired.text
        )
        assert client.get(f"/flip?mode=night&started={clock.now + 1}").status_code == 422
        # Clicking the unanchored button again starts a genuinely new eight-hour window.
        assert parse_qs(urlsplit(str(client.get("/flip?mode=night").url)).query)["started"] == [
            str(clock.now)
        ]


def test_existing_bid_from_this_window_keeps_its_slot_near_the_deadline(setup, monkeypatch):
    cfg, _ = setup
    save(cfg, {0: ("BUYING", A, 950, 100, 50, 47_500)})
    end = NOW + 600
    link = {"status": "app", "mode": "overnight", "window_end_ts": end, "rec_bid": 950}
    monkeypatch.setattr(cockpit.Cockpit, "slot_offers", {(0, "buy", A, 950, 100): link})
    assert (
        checklist(cfg, {"mode": "night", "started": end - 28800})["open_buys"][0]["call"].action
        == "leave"
    )
    link["window_end_ts"] = NOW - 600
    assert (
        checklist(cfg, {"mode": "night", "started": end - 28800})["open_buys"][0]["call"].action
        == "cancel"
    )


def test_per_plan_sell_window_refresh_prices_and_samples(setup, monkeypatch):
    import json
    from urllib.parse import parse_qs, urlsplit

    import test_overnight_rule as rule
    import test_web_trade_log as web
    from fastapi.testclient import TestClient

    from ge_advisor.engine import overnight_rule
    from ge_advisor.web.app import create_app
    from ge_advisor.web.render_cache import Policy

    cfg, _ = setup
    clock = web.Clock(NOW + 0.1)
    save(cfg, {}, cash=20_000_000)
    # Keep overnight entry data fixed. Sell-side volume differs by hour, so the real
    # scorer must give different trailing profit for the same funded order.
    rows = [replace(b, high_vol=10) if 7 <= (b.ts // 3600) % 24 < 12 else b for b in rule.market()]
    item = rule.item(rows, item_id=web.WHIP, name="Abyssal whip")

    def screen(conn, now, cfg_, params, ctx, mode="session", **kw):
        candidates = [overnight_rule.evaluate(item, params, ctx)] if mode == "overnight" else []
        return candidates, {"plan_slots": ctx.slots}

    monkeypatch.setattr(screener, "run_screen", screen)
    with TestClient(
        create_app(cfg, run_ingest=False, clock=clock, render_policy=Policy())
    ) as client:
        base = client.get("/flip?mode=night")
        url = str(base.url)
        start = parse_qs(urlsplit(url).query)["started"][0]
        assert start == str(NOW)
        assert "Thu 18:00 EET – Thu 23:00 EET" in base.text
        assert '<option value="18" selected>' in base.text
        clock.now = NOW + 0.2
        morning = client.get(url + "&sell_hour=9")
        assert "Thu 09:00 EET – Thu 14:00 EET" in morning.text
        assert f'name="started" value="{NOW}"' in morning.text
        assert '<option value="9" selected>' in morning.text
        assert 'href="/flip">Back to trading' in morning.text
        assert f'data-buy-until="{NOW + 28800}"' in morning.text
        assert (
            "sell_hour=9" in morning.text.split('hx-get="/flip/section/night?', 1)[1].split('"')[0]
        )
        assert f'id="eos-place-{web.WHIP}"' in morning.text

        # A second choice spans midnight and leaves both existing plan URLs independent.
        clock.now = NOW + 0.3
        late = client.get(url + "&sell_hour=22")
        assert "Thu 22:00 EET – Fri 03:00 EET" in late.text
        clock.now = NOW + 0.4
        refreshed = client.get(
            "/flip/section/night",
            params={"mode": "night", "started": start, "sell_hour": 9, "wait": 1},
        )
        assert "Thu 09:00 EET – Thu 14:00 EET" in refreshed.text
        clock.now = NOW + 1
        assert "Thu 18:00 EET – Thu 23:00 EET" in client.get(url).text
        with closing(db.account_connection(cfg)) as conn:
            samples = [
                json.loads(r[0])
                for r in conn.execute(
                    """SELECT e.forecast_json FROM recommendation_exposures e
                       JOIN screener_recommendations r USING (rec_id)
                       WHERE r.item_id=? AND e.forecast_json ->> '$.panel'='night'
                       ORDER BY e.forecast_json ->> '$.recorded_at_ms'""",
                    (web.WHIP,),
                )
            ]
        assert [s.get("plan_sell_hour") for s in samples] == [None, 9, 22, 9, None]
        assert len({s["buy_end_at"] for s in samples}) == 1
        assert samples[0]["score"] > samples[1]["score"] == samples[3]["score"]
        assert samples[-1]["sell_start_at"] == samples[0]["sell_start_at"]
        assert samples[1]["sell_start_at"] - samples[0]["sell_start_at"] == -9 * 3600

        manual = client.get(url + "&budget=300000&slots=2&sell_hour=9")
        assert 'name="sell_hour" value="9"' in manual.text
        assert (
            'name="budget" value="300000"' in manual.text
            and 'name="slots" value="2"' in manual.text
        )
        assert 'href="/flip?budget=300000&amp;slots=2">Back to trading' in manual.text
        assert client.get(url + "&sell_hour=24").status_code == 422
        assert client.get(url + "&sell_hour=no").status_code == 422
        clock.now = NOW + 28800
        review = client.get(url + "&sell_hour=9")
        assert "buy window has ended" in review.text
        assert (
            '<select name="sell_hour"' not in review.text and 'id="night-orders"' not in review.text
        )
        assert (
            "sell_hour"
            not in review.text.split('class="btn night-review" href="', 1)[1].split('"')[0]
        )
        assert "sell_hour" not in str(client.get("/flip?mode=night").url)


@pytest.mark.parametrize(
    ("utc_start", "hour", "remaining"),
    [
        ((2026, 3, 28, 13), 0, 4),  # Tallinn jumps from 03:00 to 04:00 inside 00:00–05:00.
        ((2026, 10, 24, 12), 0, 6),  # The autumn window contains both occurrences of 03:00.
        ((2026, 11, 18, 21, 5), 3, 55 / 60),  # Review is at 07:05 with only 55 minutes left.
        ((2026, 11, 18, 13), 19, 1),  # A window ending at local midnight is valid.
    ],
)
def test_plan_sell_window_uses_real_local_hours_without_selling_before_review(
    setup, utc_start, hour, remaining
):
    from datetime import UTC, datetime

    cfg, _ = setup
    started = int(datetime(*utc_start, tzinfo=UTC).timestamp())
    with closing(db.account_connection(cfg)) as conn:
        c = cockpit.Cockpit(
            conn, started, cfg, {"mode": "night", "started": started, "sell_hour": hour}
        )
        s = c.night_schedule
        assert s.buy_end_at == started + 28800
        assert s.sell_start_at >= s.buy_end_at
        assert (s.sell_end_at - s.sell_start_at) / 3600 == pytest.approx(remaining)
        # The separate two-session deadline for pre-existing held/dip positions stays on
        # its usual schedule. Only this plan's regular sale window was declared.
        assert (
            c.until
            == cockpit.Cockpit(conn, started, cfg, {"mode": "night", "started": started}).until
        )


def test_expired_cached_checklist_hides_and_does_not_record_its_old_offers(setup, monkeypatch):
    from threading import Event

    import test_web_trade_log as web
    from fastapi.testclient import TestClient

    from ge_advisor import offer_ledger
    from ge_advisor.web.app import create_app
    from ge_advisor.web.render_cache import Policy

    cfg, _ = setup
    save(cfg, {})
    recorded = []
    monkeypatch.setattr(
        offer_ledger,
        "persist_recommendations",
        lambda conn, rows, **kw: recorded.extend(rows) or set(),
    )
    clock = web.Clock(NOW)
    app = create_app(cfg, run_ingest=False, clock=clock, render_policy=Policy(wait_s=0.01))
    # Even a bare section URI carries its plan, window and original start to the next refresh.
    args = {"started": NOW - 28800 + 120, "sell_hour": 9}
    with TestClient(app) as client:
        section = client.get("/flip/section/night", params=args)
        assert 'id="night-orders"' in section.text and "mode=night" in section.text
        assert recorded
        recorded.clear()
        release, ready = Event(), Event()

        def busy():
            ready.set()
            assert release.wait(10)

        worker = app.state.render_cache.run(busy)
        try:
            assert ready.wait(5)
            clock.now += 121
            expired = client.get("/flip/section/night", params=args)
            assert expired.status_code == 200 and "buy window has ended" in expired.text
            assert 'id="night-orders"' not in expired.text and not recorded
        finally:
            release.set()
            worker.result(timeout=10)


@pytest.mark.parametrize("mode", ["night", "morning"])
@pytest.mark.parametrize(
    ("query", "expected_slots", "expected_cash"),
    [
        ({"budget": "500000"}, 4, 500_000),
        ({"slots": "3"}, 3, 1_490_000),
        ({"slots": "8"}, 4, 1_490_000),
        ({"budget": "700000", "slots": "4"}, 4, 700_000),
    ],
)
def test_checklist_cash_and_free_slot_overrides_are_independent(
    setup, mode, query, expected_slots, expected_cash
):
    from fastapi.testclient import TestClient

    from ge_advisor.web.app import create_app, fmt_compact

    cfg, _ = setup
    # Four working sells keep four seats. An already completed sale returns 490k.
    slots = {i: ("SELLING", A + i, 1000, 100, 0, 0) for i in range(4)}
    slots[4] = ("SOLD", F, 5000, 100, 100, 500000)
    save(cfg, slots)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        response = client.get("/flip/section/" + mode, params=query | {"mode": mode, "wait": "1"})
        assert response.status_code == 200
        assert f"· {expected_slots} slots (4 selling)" in response.text
        assert fmt_compact(expected_cash) + " gp free" in response.text


@pytest.mark.parametrize("mode", ["night", "morning"])
def test_dead_sell_releases_its_slot_after_the_displayed_cancellation(setup, mode):
    cfg, _ = setup
    slots = {0: ("SELLING", A, 1000, 100, 0, 0)}
    save(cfg, slots, at=NOW - 3600)
    with closing(db.account_connection(cfg)) as conn:
        c = cockpit.Cockpit(conn, NOW, cfg, {"mode": mode})
        result = c.end_of_session if mode == "night" else c.start_of_day
        assert [(s["verdict"], s["action"]) for s in result["sells"]] == [("dead", "cancel")]
        assert (result["money"].staying, result["money"].slots) == (0, 8)
        assert result["money"].amount == 1_000_000


def test_funded_night_dips_select_only_one_per_shared_allowance(setup, monkeypatch):
    cfg, _ = setup
    save(cfg, {}, cash=100_000_000)
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: ([], {}))
    base = screener.dip_rows(None, None, None, None, None)
    # Known Prayer potion dose family, followed by an independent candidate.
    rows = [
        row | {"item_id": i, "name": n, "buy_limit": 2000, "buy_limit_group": g}
        for row, (i, n, g) in zip(
            base,
            [
                (139, "Prayer potion(3)", 139),
                (141, "Prayer potion(2)", 139),
                (3003, "Independent", None),
            ],
            strict=True,
        )
    ]
    monkeypatch.setattr(screener, "dip_rows", lambda *a, **kw: rows)
    eos = checklist(cfg)
    assert [r["item_id"] for r in eos["rows"]] == [139, 3003]
    assert eos["placed"] == sum(r["bid"] * r["qty"] for r in eos["rows"])


@pytest.mark.parametrize("mode", ["night", "morning"])
def test_checklist_explains_when_more_listings_are_due_than_physical_slots(setup, mode):
    from fastapi.testclient import TestClient

    from ge_advisor.web.app import create_app

    cfg, held = setup
    held[:] = [
        {
            "item_id": 4001 + i,
            "name": f"Held {i}",
            "qty": 10,
            "listed_qty": 0,
            "avg_cost": 900,
            "verdict": "list",
            "suggested_ask": 1000,
            "market_ask": 1000,
            "break_even": 919,
            "note": None,
            "cost_status": "full",
        }
        for i in range(2)
    ]
    save(cfg, {i: ("SELLING", A + i, 1000, 100, 0, 0) for i in range(7)})
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        section = client.get("/flip/section/" + mode, params={"mode": mode, "wait": 1})
        assert section.status_code == 200 and "1 of 2 items can be listed now" in section.text


@pytest.mark.parametrize("mode", ["night", "morning"])
def test_new_account_snapshot_withdraws_pending_checklist_before_duplicate_placement(
    setup, monkeypatch, mode
):
    from threading import Event

    import test_web_trade_log as web
    from fastapi.testclient import TestClient

    from ge_advisor.web.app import create_app
    from ge_advisor.web.render_cache import Policy

    cfg, _ = setup
    base = screener.run_screen

    def screens(*args, **kwargs):
        candidates, meta = base(*args, **kwargs)
        return [replace(c, selected=True) for c in candidates], meta

    monkeypatch.setattr(screener, "run_screen", screens)
    save(cfg, {})
    clock = web.Clock(NOW)
    app = create_app(cfg, run_ingest=False, clock=clock, render_policy=Policy(wait_s=0.01))
    query = {"mode": mode, "started": NOW} if mode == "night" else {"mode": mode}
    with TestClient(app) as client:
        route = "/flip/section/" + mode
        before = client.get(route, params=query)
        assert before.status_code == 200
        assert 'data-copy-label="Buy"' in before.text
        assert 'data-copy-label="Buy"' in client.get("/flip", params=query).text
        ready, release = Event(), Event()

        def busy():
            ready.set()
            assert release.wait(10)

        blocked = app.state.render_cache.run(busy)
        try:
            assert ready.wait(5)
            clock.now += 301
            # The player has used every physical slot. The cached ticket is no longer executable.
            save(cfg, {i: ("SELLING", A + i, 1000, 100, 0, 0) for i in range(8)}, at=clock.now)
            after = client.get(route, params=query)
            assert after.status_code == 200
            for answer in (after, client.get("/flip", params=query)):
                assert 'data-copy-label="Buy"' not in answer.text
                assert "Updating the checklist" in answer.text
            with closing(db.account_connection(cfg)) as conn:
                assert (
                    conn.execute(
                        "SELECT count(*) FROM recommendation_exposures WHERE shown_ts=?",
                        (clock.now,),
                    ).fetchone()[0]
                    == 0
                )
        finally:
            release.set()
            blocked.result(timeout=10)
        fresh = client.get(route, params=query | {"wait": 1})
        assert fresh.status_code == 200 and 'data-copy-label="Buy"' not in fresh.text


@pytest.mark.parametrize("mode", ["night", "morning"])
@pytest.mark.parametrize("filled", [0, 40])
def test_cancelled_sell_without_a_list_price_keeps_the_slot_released(setup, mode, filled):
    cfg, _ = setup
    start = {0: ("SELLING", A, 1_000, 100, filled, filled * 1_000)}
    save(cfg, start, at=NOW - 3600)
    save(cfg, start, at=NOW - 30)
    for state in ("SELLING", "CANCELLED_SELL"):
        if state == "CANCELLED_SELL":
            save(cfg, {0: (state, A, 1_000, 100, filled, filled * 1_000)}, at=NOW)
        with closing(db.account_connection(cfg)) as conn:
            ck = cockpit.Cockpit(conn, NOW, cfg, {"mode": mode})
            plan = ck.end_of_session if mode == "night" else ck.start_of_day
            assert plan["money"].slots == 8
            assert plan["money"].listing == 0
            if state == "CANCELLED_SELL":
                assert plan["collect"][0]["collect_qty"] == 100 - filled
                assert plan["money"].collect == filled * 980


@pytest.mark.parametrize("mode", ["night", "morning"])
def test_confirmed_cancelled_sell_still_reserves_one_slot_if_its_stock_can_list(tmp_path, mode):
    import test_web_trade_log as web
    from store_fixture import seed_connection

    cfg = web.make_cfg(tmp_path / "market.db")
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
    save(cfg, {0: ("CANCELLED_SELL", web.WHIP, 1000, 100, 40, 40_000)}, at=web.NOW)
    with closing(db.account_connection(cfg)) as conn:
        ck = cockpit.Cockpit(conn, web.NOW, cfg, {"mode": mode})
        plan = ck.end_of_session if mode == "night" else ck.start_of_day
        assert plan["collect"][0]["collect_qty"] == 60
        assert plan["money"].slots == 7 and plan["money"].listing == 1


@pytest.mark.parametrize("mode", ["night", "morning"])
@pytest.mark.parametrize(
    "reaches_sells", [True, False], ids=["working-sells", "unrelated-market-update"]
)
@pytest.mark.parametrize("source", ["working", "returned", "held"])
def test_pending_checklist_rechecks_market_dependent_sell_slots(
    setup, monkeypatch, mode, reaches_sells, source
):
    from threading import Event

    import test_web_trade_log as web
    from fastapi.testclient import TestClient

    from ge_advisor.web.app import create_app
    from ge_advisor.web.render_cache import Policy

    cfg, _ = setup
    clock = web.Clock(NOW)
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((NOW - 600, NOW - 300), []))
    original = screener.run_screen

    def screens(*args, **kwargs):
        candidates, meta = original(*args, **kwargs)
        return [replace(c, selected=True) for c in candidates], meta

    monkeypatch.setattr(screener, "run_screen", screens)
    monkeypatch.setattr(trade_log, "holdings_view", REAL_HOLDINGS_VIEW)
    state = "SELLING" if source == "working" else "CANCELLED_SELL"
    slots = {i: (state, A + i, 1000, 1000, 40, 40000) for i in range(8)} if source != "held" else {}
    inventory = [{"item_id": A + i, "qty": 960} for i in range(8)] if source == "held" else []
    with closing(db.market_connection(cfg)) as conn:
        db.upsert_items(
            conn,
            [(A + i, f"Stock {i}", True, 1000, None, None, 500) for i in range(8)],
            updated_at=NOW - 10000,
        )
        db.upsert_buckets(
            conn,
            "1h",
            NOW // 3600 * 3600 - 3600,
            [(A + i, 1100.0, 400, 1000.0, 400) for i in range(8)],
        )
    save(cfg, slots, at=NOW - 3600, inventory=inventory)
    save(cfg, slots, at=NOW - 5, inventory=inventory)
    app = create_app(cfg, run_ingest=False, clock=clock, render_policy=Policy(wait_s=0.01))
    query = {"mode": mode, "started": NOW} if mode == "night" else {"mode": mode}
    with TestClient(app) as client:
        assert 'data-copy-label="Buy"' in client.get("/flip", params=query).text
        ready, release = Event(), Event()

        def busy():
            ready.set()
            assert release.wait(10)

        worker = app.state.render_cache.run(busy)
        try:
            assert ready.wait(5)
            ids = range(A, A + 8) if reaches_sells else [4000]
            with closing(db.market_connection(cfg)) as conn:
                for ts in (NOW - 600, NOW - 300):
                    db.upsert_buckets(conn, "5m", ts, [(i, 1100.0, 400, 1000.0, 400) for i in ids])
                    db.record_fetch(conn, "5m", ts, NOW + 1, 200, 1500)
            clock.now += 2
            section = client.get("/flip/section/" + mode, params=query)
            page = client.get("/flip", params=query)
            if reaches_sells:
                assert section.status_code == 200
                for r in (section, page):
                    assert (
                        'data-copy-label="Buy"' not in r.text and "Updating the checklist" in r.text
                    )
            else:
                assert section.status_code == 204 and 'data-copy-label="Buy"' in page.text
        finally:
            release.set()
            worker.result(timeout=10)
        fresh = client.get("/flip/section/" + mode, params=query | {"wait": 1})
        assert fresh.status_code == 200 and ('data-copy-label="Buy"' in fresh.text) != reaches_sells


@pytest.mark.parametrize("logged_in", [True, False], ids=["live", "last-seen"])
@pytest.mark.parametrize(
    "original_qty,partial,minimum,expected_sibling,refund,same_price",
    [
        (100, 0, 1, "cancel", 9_900, False),
        (60, 0, 40, "leave", 0, False),
        (60, 0, 41, "cancel", 9_900, False),
        (60, 0, 41, "cancel", 10_000, True),
        (60, 10, 40, "leave", 0, False),
    ],
)
def test_competing_standing_family_uses_only_residual_after_exact_plan_order(
    setup,
    monkeypatch,
    logged_in,
    original_qty,
    partial,
    minimum,
    expected_sibling,
    refund,
    same_price,
):
    cfg, _ = setup
    # These four doses all share one verified catalog limit of 50 per four hours.
    with closing(db.market_connection(cfg)) as conn:
        db.upsert_items(
            conn,
            [(i, f"Dose {i}", True, 50, None, None, 1000) for i in (139, 141, 143, 2434)],
            updated_at=NOW - 3000,
        )
    sibling_item, price = (139, 100) if same_price else (141, 99)
    slots = {
        0: ("BUYING", sibling_item, price, 100, 0, 0),
        7: ("BUYING", 139, 100, original_qty, partial, partial * 100),
    }
    save(cfg, slots, cash=0, at=NOW - 31)
    save(cfg, slots, cash=0, logged_in=logged_in, at=NOW - 30)
    # Eight hours from plan creation. Already observed units release once before its deadline.
    started = NOW - 100
    p = {"mode": "night", "started": started}
    link = {
        "status": "app",
        "mode": "overnight",
        "window_end_ts": started + 8 * 3600,
        "rec_bid": 100,
        "rec_qty": original_qty,
    }
    monkeypatch.setattr(
        cockpit.Cockpit,
        "slot_offers",
        {(0, "buy", sibling_item, price, 100): link, (7, "buy", 139, 100, original_qty): link},
    )
    scored = []

    def quote(*a, standing_orders):
        scored.extend(standing_orders.items())
        return {
            slot: Candidate(i, "Dose", qty >= minimum, (), (), bid=100)
            for slot, (i, qty) in standing_orders.items()
        }

    monkeypatch.setattr(screener, "rule_quotes", quote)
    result = checklist(cfg, p)
    sibling, original = result["open_buys"]
    assert (sibling["slot"], sibling["call"].action) == (0, expected_sibling)
    assert (original["slot"], original["call"].action) == (7, "leave")
    assert result["money"].freed == refund
    assert result["money"].amount == refund
    assert result["money"].leaving == (1 if refund else 2)
    # A known fill consumes allowance and reduces what the original still needs.
    if original_qty == 60:
        assert sibling["shared_units"] == 40
        assert (0, (sibling_item, 40)) in scored
    else:
        assert sibling["shared_units"] == 0


def test_cancelling_one_standing_order_consumes_no_shared_allowance(setup, monkeypatch):
    cfg, _ = setup
    with closing(db.market_connection(cfg)) as conn:
        db.upsert_items(conn, [(A, "Same item", True, 50, None, None, 1000)], updated_at=NOW - 3000)
    save(cfg, {0: ("BUYING", A, 101, 100, 0, 0), 6: ("BUYING", A, 99, 100, 0, 0)}, cash=0)
    monkeypatch.setattr(
        screener,
        "rule_quotes",
        lambda *a, standing_orders: {
            slot: Candidate(item, "Same", True, (), (), bid=100)
            for slot, (item, qty) in standing_orders.items()
        },
    )
    result = checklist(cfg, {"mode": "night", "started": NOW})
    assert [r["call"].action for r in result["open_buys"]] == ["cancel", "leave"]
    assert result["open_buys"][1]["shared_units"] is None
    assert (result["money"].freed, result["money"].leaving) == (10_100, 1)
