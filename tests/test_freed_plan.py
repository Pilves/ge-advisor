"""Buy now counts the bids the slot board calls to cancel: their unspent gp joins the carried coins
and, when they bought nothing, their slot is free. The plan never uses more gp or slots than that
(across a grid of GE Bridge states, as test_end_of_session does for Done for today)."""

from contextlib import closing
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from test_end_of_session import NOW, A, B, save, setup  # noqa: F401 (setup: a fixture)

from ge_advisor import db, screener
from ge_advisor.engine import end_of_session, max_order
from ge_advisor.engine.model import Candidate
from ge_advisor.engine.verdict import Call
from ge_advisor.web import cockpit, trade_log
from ge_advisor.web.app import create_app

# --- the pure rule ----------------------------------------------------------------------------


def test_the_plan_takes_carried_coins_plus_what_each_cancel_returns_and_its_empty_slot():
    money = end_of_session.session_budget(7_400_000, 1, [(A, 5_000_000, 0)])
    assert money == end_of_session.SessionBudget(7_400_000, 5_000_000, 1, 12_400_000, 2)
    # A bid that bought 100 for 200K returns the rest; its slot goes to listing what it bought.
    part = end_of_session.session_budget(0, 0, [(A, 1_800_000, 100)])
    assert (part.freed, part.amount, part.slots, part.bids) == (1_800_000, 1_800_000, 0, 1)
    # Nothing to cancel: exactly the coins and the empty slots.
    assert end_of_session.session_budget(352_000, 3, []) == end_of_session.SessionBudget(
        352_000, 0, 0, 352_000, 3
    )
    # Never negative.
    odd = end_of_session.session_budget(-5, -1, [(A, -10_000, 0)])
    assert (odd.amount, odd.slots) == (0, 1)


# --- the cockpit, across bridge states ----------------------------------------------------------

DEAD = Call("dead", "cancel", reasons=("No fill in 20 min.",))
NO_MARGIN = Call("no_margin", "cancel", 2_011, 900, -5, reasons=("cancel rather than chase",))
WINDOW_OVER = Call("window_over", "cancel", reasons=("This overnight pick's buy window ended.",))
LIFE_OVER = Call(
    "life_over", "cancel", collect_gp=5_000_000, idle_s=600, reasons=("Placed 10 min ago.",)
)
TEST_HOLD = Call("hold", note="the placement test has 9 min left")
RAISE = Call("behind", "reprice", 5_001, 1_000, 40)

# name: (slots {i: (state, item, price, qty, filled, spent)}, carried, calls by bid price)
GRID = {
    "one dead bid, little cash": (
        {0: ("BUYING", A, 5_000, 1_000, 0, 0)}, 352_000, {5_000: DEAD},
    ),
    "a part-filled no-margin bid and a sell": (
        {0: ("BUYING", A, 2_000, 1_000, 100, 200_000), 1: ("SELLING", B, 900, 1_000, 0, 0)},
        1_000_000, {2_000: NO_MARGIN},
    ),
    "every slot taken, one dead": (
        {i: ("BUYING", A + i, 1_000 + i, 1_000, 0, 0) for i in range(8)}, 50_000,
        {1_003: DEAD},
    ),
    "overnight picks whose window is over": (
        {i: ("BUYING", A + i, 3_000 + i, 2_000, 10 if i == 0 else 0, 30_000 if i == 0 else 0)
         for i in range(8)}, 352_000, {3_000 + i: WINDOW_OVER for i in range(8)},
    ),
    "a timed-out bid and a sell": (
        {0: ("BUYING", A, 5_000, 1_000, 0, 0), 1: ("SELLING", B, 900, 1_000, 0, 0)}, 352_000,
        {5_000: LIFE_OVER},
    ),
    "a test bid held and a raise": (
        {0: ("BUYING", A, 4_000, 500, 0, 0), 1: ("BUYING", B, 5_000, 1_000, 0, 0)}, 2_000_000,
        {4_000: TEST_HOLD, 5_000: RAISE},
    ),
    "healthy buys": (
        {0: ("BUYING", A, 4_000, 500, 50, 200_000), 1: ("BUYING", B, 6_000, 300, 0, 0)},
        9_000_000, {},
    ),
}  # fmt: skip


@pytest.fixture
def calls(setup, monkeypatch):  # noqa: F811 (the imported fixture)
    """The board's calls by bid price (else the real rule), and a screen whose plan is the real
    max_order.plan over enough passing items."""
    cfg, held = setup
    chosen = {}
    real = trade_log.slot_call

    def slot_call(**kw):
        call = chosen.get(kw["price"])
        if call is None or kw["state"] != "BUYING":
            return real(**kw)
        return replace(call, qty=kw["qty"] - kw["filled"] if call.qty is not None else None)

    monkeypatch.setattr(trade_log, "slot_call", slot_call)
    seen = []

    def run_screen(conn, now, cfg_, params, ctx, mode="session"):
        seen.append(ctx)
        cash = max(0, ctx.liquid) // max(1, ctx.slots or 1)
        cands = [
            Candidate(
                item_id, f"Pick {k}", True, (), (), bid=1_000, ask=1_200, unit_profit=176,
                qty=cash // 1_000, capital_tied=1_000 * (cash // 1_000), ep=1_000.0 - k,
                numbers={"limit_remaining": 10**9, "cash_qty_cap": cash // 1_000,
                         "E_buy": 1e9, "E_sell": 1e9,
                         "touch_rate_buy": 1e6, "touch_rate_sell": 1e6},
            )
            for k, item_id in enumerate(range(2001, 2013))
        ]  # fmt: skip
        ranked, meta = max_order.plan(cands, params, ctx, ctx.slots or 0)
        return ranked, meta | {"newest_ts": NOW - 400}

    monkeypatch.setattr(screener, "run_screen", run_screen)
    return cfg, held, chosen, seen


def cockpit_at(cfg, query=None):
    conn = db.account_connection(cfg)
    conn.execute("BEGIN")
    return conn, cockpit.Cockpit(conn, NOW, cfg, query or {})


@pytest.mark.parametrize("name", GRID)
def test_buy_now_never_plans_more_gp_or_slots_than_coins_and_cancels_give(calls, name):
    cfg, held, chosen, seen = calls
    slots, cash, by_price = GRID[name]
    chosen.update(by_price)
    save(cfg, slots, cash=cash)
    conn, c = cockpit_at(cfg)
    with closing(conn):
        board = {e["price"]: e for e in c.board}
        cancels = [
            s
            for s in slots.values()
            if by_price.get(s[2]) in (DEAD, NO_MARGIN, WINDOW_OVER, LIFE_OVER)
        ]
        # The board makes exactly the calls the plan counts.
        assert all(board[s[2]]["action"] == "cancel" for s in cancels)
        freed = sum(price * qty - spent for _, _, price, qty, _, spent in cancels)
        raises = sum(
            max(0, (RAISE.price - s[2]) * (s[3] - s[4]))
            for s in slots.values()
            if by_price.get(s[2]) == RAISE
        )
        empty = 8 - len(slots)
        free = empty + sum(s[4] == 0 for s in cancels)
        b = c.budget
        assert (b["source"], b["amount"], b["freed"], b["cancels"]) == (
            "live",
            cash + freed - raises,
            freed,
            len(cancels),
        )
        assert b["slots"] == free and c.ctx.liquid == cash + freed - raises
        rows = c.plan_rows
        assert len(rows) <= b["slots"]
        assert sum(r.capital_tied for r in rows) <= b["amount"]
        # With a slot freed, the plan's own rows show rather than next-up picks.
        assert (c.next_up is None) == (free > 0)
        if free == 0:
            assert c.next_up_rows and not rows


def test_two_live_raises_share_carried_coins_before_the_new_buys_are_sized(calls):
    cfg, _, chosen, _ = calls
    chosen.update({5_000: RAISE, 4_000: replace(RAISE, price=4_002)})
    save(
        cfg,
        {
            0: ("BUYING", A, 5_000, 1_000, 0, 0),
            1: ("BUYING", B, 4_000, 1_000, 0, 0),
        },
        cash=1_500,
    )
    conn, c = cockpit_at(cfg)
    with closing(conn):
        first, second = c.board
        assert (first["action_qty"], first["raise_cash"]) == (1_000, 1_000)
        assert (second["action_qty"], second["total_gp"], second["raise_cash"]) == (999, 39_960, 0)
        assert (c.budget["amount"], c.budget["raise_cash"]) == (500, 1_000)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        sell = client.get("/flip/section/sell").text
        assert 'data-copy="999"' in sell
        assert "1,000 gp of your carried coins is reserved" in client.get("/flip/section/buy").text
        assert 'title="1,500 gp in your inventory"' in client.get("/flip/section/strip").text


def test_raise_uses_only_uncollected_coins_and_keeps_a_bid_when_one_unit_will_not_fit():
    call = replace(RAISE, qty=2, price=1_001, unit_profit=7)
    # Three units originally at 1,000, with one already bought for 990.
    for collected, expected in ((0, (2, 0)), (8, (2, 0)), (9, (1, 0)), (None, (1, 0))):
        escrow = end_of_session.cancel_cash(1_000, 3, 1, 990, collected)
        fitted, cash = trade_log.fund_bid_raise(call, 1_000, escrow, 0)
        assert (fitted.qty, cash) == expected
    call = replace(call, qty=1)
    kept, cash = trade_log.fund_bid_raise(call, 1_000, 1_000, 0)
    assert (kept.verdict, kept.action, kept.qty, kept.price, cash) == ("hold", None, None, None, 0)
    assert kept.unit_profit == 8 and kept.total_gp is None
    fitted, cash = trade_log.fund_bid_raise(call, 1_000, 1_000, 1)
    assert fitted == call and cash == 1


@pytest.mark.parametrize("already_carried, free", [(0, 1), (10, 2)])
def test_partial_rebid_keeps_one_sell_slot_both_before_and_after_collection(
    tmp_path, already_carried, free
):
    import test_web_trade_log as web
    from store_fixture import seed_connection

    from ge_advisor import ge_bridge

    cfg = web.make_cfg(tmp_path / "market.db")
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        for table in ("bucket_5m", "bucket_1h"):
            conn.execute(
                f"INSERT INTO {table} SELECT ts,?,avg_high,high_vol,avg_low,low_vol FROM {table} "
                "WHERE item_id=?",
                (web.TBOW, web.WHIP),
            )
        conn.commit()
        slots = {0: ("BUYING", web.WHIP, 990, 100, 40, 39_600)}
        slots.update({i: ("SELLING", web.BOND, 50_000_000, 1, 0, 0) for i in range(1, 8 - free)})
        for delta, collected in [(0, 0), (1, 40)]:
            carried = already_carried + collected
            now = web.NOW + delta
            payload = web.bridge_snapshot(
                now, slots, inventory=[(web.WHIP, carried)] if carried else []
            )
            payload["slots"][0]["collected_qty"] = collected
            ge_bridge.save(conn, payload, now)
            view = cockpit.Cockpit(conn, now, cfg, {})
            assert view.board[0]["action"] == "reprice"
            assert (view.budget["slots"], view.budget["reserved_slots"]) == (free - 1, 1)
            assert len(view.plan_rows) == free - 1


def test_a_stale_snapshot_or_a_what_if_plans_without_the_cancels(calls):
    cfg, _, chosen, _ = calls
    chosen[5_000] = DEAD
    save(cfg, {0: ("BUYING", A, 5_000, 1_000, 0, 0)}, cash=352_000, logged_in=False)
    conn, c = cockpit_at(cfg)
    with closing(conn):
        assert (c.budget["source"], c.budget["amount"], c.budget["freed"]) == (
            "last_seen",
            352_000,
            0,
        )
    save(cfg, {0: ("BUYING", A, 5_000, 1_000, 0, 0)}, cash=352_000, at=NOW - 20)
    conn, c = cockpit_at(cfg, {"budget": "1000000", "slots": "2"})
    with closing(conn):
        assert (c.budget["source"], c.budget["amount"], c.budget["slots"]) == (
            "manual",
            1_000_000,
            2,
        )
        assert c.budget["freed"] == 0


def test_the_page_says_where_the_plans_money_comes_from_and_the_strip_shows_coins(calls):
    cfg, _, chosen, _ = calls
    chosen[5_000] = DEAD
    save(cfg, {0: ("BUYING", A, 5_000, 1_000, 0, 0)}, cash=7_400_000)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        buy = client.get("/flip/section/buy").text
        assert "12.4M</span> (<span" in buy
        assert "7.40M</span> carried + <span" in buy and "5.00M</span> from 1 bid to cancel)" in buy
        strip = client.get("/flip/section/strip").text
        assert 'title="7,400,000 gp in your inventory">7.40M<' in strip
        sell = client.get("/flip/section/sell").text
        assert "Free this slot" in sell  # the cancel step stays in Sell & offers
    # Nothing to cancel: the line is as before.
    chosen.clear()
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        assert "to cancel" not in client.get("/flip/section/buy").text


def test_a_timed_out_bid_shows_its_cancel_and_its_slot_goes_to_the_next_pick(calls):
    cfg, _, chosen, _ = calls
    chosen[5_000] = LIFE_OVER
    save(cfg, {0: ("BUYING", A, 5_000, 1_000, 0, 0)}, cash=7_400_000)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        sell = client.get("/flip/section/sell").text
        assert "Timed out</span>" in sell
        assert (
            '<span class="act-t">Cancel</span><span class="act-m">no fill in 10 m · frees' in sell
        )
        assert "5.00M</span> for the next pick" in sell
        buy = client.get("/flip/section/buy").text
        assert "5.00M</span> from 1 bid to cancel)" in buy


def test_the_next_up_line_says_when_its_figure_includes_a_bid_to_cancel(calls):
    cfg, _, chosen, _ = calls
    # Every slot taken; the bid to cancel bought 100, so it keeps its slot for listing them and
    # only its 1.80M joins the 50K carried: next-up picks, sized at both.
    slots = {i: ("BUYING", A + i, 1_000 + i, 1_000, 0, 0) for i in range(8)}
    slots[3] = ("BUYING", A + 3, 2_000, 1_000, 100, 200_000)
    chosen[2_000] = NO_MARGIN
    save(cfg, slots, cash=50_000)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        buy = client.get("/flip/section/buy").text
        assert "<b>Slots full</b>: next up when one frees" in buy
        assert (
            '<b title="1,850,000 gp">1.85M</b> each (<span title="50,000 gp">50.0K</span> carried'
            ' + <span title="1,800,000 gp">1.80M</span> from 1 bid to cancel)'
        ) in buy
        assert "your free cash" not in buy
    # Nothing to cancel: the same figure is the free cash.
    chosen.clear()
    save(cfg, slots, cash=1_850_000, at=NOW - 20)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        buy = client.get("/flip/section/buy").text
        assert '<b title="1,850,000 gp">1.85M</b> each (your free cash)' in buy
        assert "to cancel" not in buy


def test_item_offer_quantity_uses_the_cash_left_after_a_live_raise(calls):
    cfg, _, chosen, _ = calls
    chosen[5_000] = RAISE
    with closing(db.market_connection(cfg)) as conn:
        db.upsert_items(conn, [(2001, "Pick 0", True, 70, None, None, None)], NOW)
    save(cfg, {0: ("BUYING", A, 5_000, 1_000, 0, 0)}, cash=21_000)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        page = client.get("/items/2001")
    assert page.status_code == 200
    # The raise uses 1,000 GP. The 20,000 left over seven slots affords two per slot.
    assert "Offer quantity</dt><dd>2 units" in page.text
