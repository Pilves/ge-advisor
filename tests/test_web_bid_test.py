"""The bid placement test on the pages: Buy now rows at their arm's bid with a chip, what is
recorded as shown, the picks it must not change, the live call on a test buy, Settings,
Calibration and Profit."""

from contextlib import closing
from dataclasses import replace

import pytest
import test_ge_events as ev
import test_web_trade_log as t
from fastapi.testclient import TestClient
from store_fixture import seed_connection
from test_web_buy_now import BONDS, buy_section, full_slots

from ge_advisor import bid_test, db, ge_bridge, ge_events, screener
from ge_advisor.engine import placement
from ge_advisor.web.app import create_app

# seed_market's whip: instant-sells at 1,000.0 (P), 4,800 units an hour each side, ask 1,099.
BIDS = {"plus1": 1_001, "join": 1_000, "deep": 997}  # deep: floor(1,000 x 0.9975)
CHIPS = {"plus1": None, "join": "join", "deep": "deep"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(screener, "_cached", None)
    cfg = t.make_cfg(tmp_path / "bid-test.db")
    with (
        closing(seed_connection(cfg)) as conn,
        TestClient(create_app(cfg, run_ingest=False, clock=lambda: t.NOW)) as client,
    ):
        t.seed_market(conn)
        yield client, conn, monkeypatch


def draw(monkeypatch, arm):
    monkeypatch.setattr(placement, "arm_for", lambda item_id, now: arm)


def recorded(conn):
    return [
        tuple(r)
        for r in conn.execute(
            "SELECT item_id, rec_buy_price, rec_qty, bid_arm, bid_ref "
            "FROM screener_recommendations ORDER BY rec_id"
        )
    ]


def chip(fragment):
    """The test arm a row names (its Why line, or the chip on a row without one), or None."""
    if "data-bid-arm" not in fragment:
        return None
    return fragment.split('data-bid-arm="', 1)[1].split('"', 1)[0]


@pytest.mark.parametrize("arm", ["plus1", "join", "deep"])
def test_a_liquid_row_bids_at_its_arm_says_so_and_is_recorded_with_it(env, arm):
    client, conn, monkeypatch = env
    draw(monkeypatch, arm)
    full_slots(conn, [*BONDS, ("EMPTY", 0, 0, 0, 0, 0)], cash=30_000)
    buy = buy_section(client.get("/flip").text)
    row = t.row(buy, "plan", t.WHIP)
    # 29 whips: the control's cash-bound size (30,000 // 1,001), whatever the arm's bid.
    assert t.copied(row) == {"Buy": BIDS[arm], "Sell": 1_099, "Qty": 29}
    assert chip(row) == CHIPS[arm]
    # The same item-hour in Volume flips has the same bid: identical to the Buy now row (item, buy,
    # sell and quantity), so it is not repeated there.
    assert t.row(buy, "vol", t.WHIP) is None and "already in Buy now" in buy
    if arm != "plus1":
        assert "Bid placement test: this hour the bid is" in row  # the Why line
        assert 'href="/calibration#bid-test"' in buy  # the help line
    assert recorded(conn) == [(t.WHIP, BIDS[arm], 29, arm, 1_000.0)]
    assert bid_test.started(conn) == t.NOW


def test_unit_profit_cost_and_break_even_follow_the_arms_bid(env):
    client, conn, monkeypatch = env
    draw(monkeypatch, "deep")
    full_slots(conn, [*BONDS, ("EMPTY", 0, 0, 0, 0, 0)], cash=30_000)
    row = t.row(buy_section(client.get("/flip").text), "plan", t.WHIP)
    # 1,099 - 21 tax - 997 = 81 (the +1 gp bid made 77).
    assert '1,099 − 21 tax − 997 = <b class="pos">+81</b>' in row
    assert 'title="28,913 gp"' in row  # cost 29 x 997


def test_with_the_test_off_or_stopped_every_row_bids_plus1_without_an_arm(env, set_params):
    client, conn, monkeypatch = env
    draw(monkeypatch, "join")
    full_slots(conn, [*BONDS, ("EMPTY", 0, 0, 0, 0, 0)], cash=30_000)
    set_params(bid_experiment=False)
    buy = buy_section(client.get("/flip").text)
    assert t.copied(t.row(buy, "plan", t.WHIP))["Buy"] == 1_001 and "data-bid-arm" not in buy
    assert recorded(conn) == [(t.WHIP, 1_001, 29, None, None)]
    assert bid_test.started(conn) is None
    # On again, but 14 days after it started: stopped, waiting for the owner.
    set_params(bid_experiment=True)
    with conn:
        bid_test.mark_started(conn, t.NOW - 14 * 86_400)
    buy = buy_section(client.get("/flip").text)
    assert t.copied(t.row(buy, "plan", t.WHIP))["Buy"] == 1_001 and "data-bid-arm" not in buy
    assert 'href="/calibration#bid-test"' not in buy


def test_next_up_picks_in_the_test_are_recorded_with_their_arm(env):
    client, conn, monkeypatch = env
    draw(monkeypatch, "join")
    full_slots(conn, [*BONDS, ("BUYING", t.BOND, 7, 5_720, 0, 0)], cash=30_000)
    buy = buy_section(client.get("/flip").text)
    assert "<b>Slots full</b>" in buy
    # Sized as before at the smallest open offer: 40,040 // 1,001 = 40.
    assert t.copied(t.row(buy, "plan", t.WHIP)) == {"Buy": 1_000, "Sell": 1_099, "Qty": 40}
    assert recorded(conn) == [(t.WHIP, 1_000, 40, "join", 1_000.0)]


def liquid_cand(item_id, name, *, ref, ep, bid=None, ask, sold, selected=True, qty=100):
    bid = round(ref) + 1 if bid is None else bid
    c = t.cand(item_id, name, bid=bid, ask=ask, qty=qty, newest_low=ref, hourly_buy_vol=5_000.0,
               hourly_sell_vol=5_000.0, expected_sold_units=sold, liquidity_tier=2,
               buy_limit=10_000, limit_remaining=10_000, E_buy=500.0, E_sell=500.0,
               touch_rate_buy=250.0, touch_rate_sell=250.0, capture=0.5)  # fmt: skip
    return replace(c, ep=float(c.unit_profit * sold), selected=selected)


def test_arms_never_change_which_rows_show_their_order_or_their_sizes(env, set_params):
    client, conn, monkeypatch = env
    # A: +1 gp leads 97 x 50; B, a 100 gp item: 3 gp x 1,000 = 3,000 at +1 gp, but 6 gp at a
    # deep bid of 98 would put it first if the page sorted by the arm's lead.
    a = liquid_cand(t.WHIP, "Abyssal whip", ref=999.6, ask=1_120, sold=50, ep=0)
    b = liquid_cand(t.TBOW, "Twisted bow", ref=100.0, ask=106, sold=1_000, ep=0)
    monkeypatch.setattr(screener, "run_screen", lambda *a_, **kw: ([a, b], t.meta()))

    def shown(arm):
        set_params(bid_experiment=arm is not None)
        if arm is not None:
            draw(monkeypatch, arm)
        buy = buy_section(client.get("/flip").text)
        order = [i for i in (t.WHIP, t.TBOW) if t.row(buy, "plan", i)]
        order.sort(key=lambda i: buy.index(f'id="plan-{i}"'))
        return order, {i: t.copied(t.row(buy, "plan", i))["Qty"] for i in order}

    off = shown(None)
    assert off == ([t.WHIP, t.TBOW], {t.WHIP: 100, t.TBOW: 100})
    for arm in ("plus1", "join", "deep"):
        assert shown(arm) == off


def test_a_volume_flip_outside_the_plan_is_recorded_at_its_own_size_while_in_the_test(env):
    client, conn, monkeypatch = env
    draw(monkeypatch, "deep")
    c = liquid_cand(t.WHIP, "Abyssal whip", ref=999.6, ask=1_120, sold=50, ep=0, selected=False)
    flip = {"item_id": t.WHIP, "name": "Abyssal whip", "bid": 1_001, "ask": 1_120,
            "unit_profit": c.unit_profit, "max_buy": 5_000, "quantity_bound": "buy limit",
            "cost": 5_005_000, "quick_profit": 5_000 * c.unit_profit, "session_profit": 4_850,
            "sold": 50, "ep": 4_850, "roi": 0.09, "buy_time_h": 0.5, "sell_time_h": 0.5,
            "cycle_h": 1.1, "hourly_buy_vol": 5_000.0, "hourly_sell_vol": 5_000.0,
            "buy_limit": 10_000, "limit_remaining": 10_000, "flags": (),
            "in_plan": False}  # fmt: skip
    monkeypatch.setattr(
        screener, "run_screen", lambda *a, **kw: ([c], t.meta() | {"volume_flips": [flip]})
    )
    buy = buy_section(client.get("/flip").text)
    assert t.copied(t.row(buy, "vol", t.WHIP))["Buy"] == 997 and chip(t.row(buy, "vol", t.WHIP))
    # The idea row (no arm) as before, and the flip at its own size with its arm.
    assert (t.WHIP, 997, 5_000, "deep", 999.6) in recorded(conn)
    assert (t.WHIP, 1_001, 100, None, None) in recorded(conn)


def test_a_live_test_buy_is_kept_at_its_bid_for_15_minutes(tmp_path):
    with closing(db.connect(tmp_path / "events.db")) as conn:
        db.migrate(conn)
        db.upsert_items(conn, [(ev.ITEM, "Abyssal whip", True, 70, None, None, None)], ev.NOW)
        placed = ev.T0 // 1000
        ev.recommend(conn, 1, placed - 120)
        with conn:
            conn.execute("UPDATE screener_recommendations SET bid_arm = 'join', bid_ref = 976.0")
        ev.recommend(conn, 2, placed - 3_600, bid=500)
        buying = [ev.offer_event("placed", 0, 3, "buy", ev.ITEM, 976, 40, 0, 0)]
        payload = ev.snapshot(ev.NOW - 550)
        payload["slots"][3] |= dict(state="BUYING", item_id=ev.ITEM, price=976, qty=40)
        ge_bridge.save(conn, payload, ev.NOW - 550)
        ge_events.save(conn, ev.batch(buying, read_at=(ev.NOW - 545) * 1000), ev.NOW - 540)
        ev.market(conn, ev.NOW - 540, 1_100)  # sellers at 1,000: well past the 976 bid
        trade_log, snap, ge = ev.view(conn, tmp_path, ev.NOW - 540)
        (slot,) = trade_log.slot_board(snap, ge)
        assert (slot["verdict"], slot["action"]) == ("hold", None)
        assert slot["note"] == "the placement test has 14 min left"  # placed a minute before
        ev.market(conn, placed + 900, 1_100)
        trade_log, snap, ge = ev.view(conn, tmp_path, placed + 900)
        (slot,) = trade_log.slot_board(snap, ge)
        assert (slot["verdict"], slot["action"], slot["action_price"]) == (
            "behind",
            "reprice",
            1_001,
        )


def test_calibration_shows_the_test_and_profit_links_to_it(tmp_path):
    cfg = t.make_cfg(tmp_path / "cal.db")
    with closing(seed_connection(cfg)) as conn:
        db.upsert_items(conn, [(ev.ITEM, "Abyssal whip", True, 70, None, None, None)], ev.NOW)
        placed = ev.T0 // 1000
        ev.recommend(conn, 1, placed - 120)
        with conn:
            conn.execute("UPDATE screener_recommendations SET bid_arm = 'plus1', bid_ref = 975.4")
            bid_test.mark_started(conn, placed - 3_600)
        ev.recommend(conn, 2, placed - 3_600, bid=500)
        ge_events.save(conn, ev.batch(ev.partial_buy_cancelled()), ev.NOW)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: ev.NOW)) as client:
        page = client.get("/calibration").text
        panel = page.split('id="bid-test"', 1)[1].split("</section>", 1)[0]
        assert "<b>Running</b> since" in panel and "<b>1</b> of 900 test buys" in panel
        assert '1<span class="muted"> / 150</span>' in panel
        assert "1 of the 150 test buys needed" not in panel  # the fewest arm has 0
        assert "0 of the 150 test buys needed in the arm with the fewest" in panel
        assert "First fill ≤ 15 min" in panel and "Outcomes by arm" in panel
        profit = client.get("/pnl").text
        assert "Bid placement test: 1 of 900 test buys" in profit
        assert 'href="/calibration#bid-test"' in profit
