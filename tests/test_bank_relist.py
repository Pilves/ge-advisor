"""Bank and relist (research r35, bank-relist-protocol): Params.bank_relist, off by default.

Off, every call is today's: test_hold_clock's identity fixture already pins the resting-sell and
held-stock calls of the default parameters, and the first test here pins the new argument. On, a
resting sell of known cost no buyer has paid for two hours is cancelled and kept off the GE, and
the units list at that ask again once buyers pay it."""

# ruff: noqa: F811 (the imported fixtures are test arguments)
from dataclasses import replace

from test_hold_clock import CLOCK, NEWEST, NOW, H, P, sell
from test_web_trade_log import (  # noqa: F401 (fixtures)
    WHIP,
    T,
    _empty_screen_cache,
    bridge,
    cfg,
    client,
    clock,
    conn,
    screen,
    seed_market,
)

from ge_advisor import db, ge_bridge
from ge_advisor.engine import verdict
from ge_advisor.engine.model import Bucket
from ge_advisor.engine.tax import break_even_ask, net_proceeds
from ge_advisor.web import cockpit, trade_log

ON = replace(P, bank_relist=True)
OLD = NOW - 3 * H  # a placement past the two-hour patience


# --- the resting sell ------------------------------------------------------------------------


def test_off_by_default_and_then_the_relist_argument_changes_nothing():
    assert P.bank_relist is False
    for kw in ({}, {"placed_at": OLD}, {"placed_at": OLD, "market": "down"}):
        assert sell(None, params=P, relist=True, **kw) == sell(None, params=P, **kw), kw


def test_a_sell_inside_its_two_hours_is_kept_and_says_when_it_comes_off():
    c = sell(None, params=ON)  # placed 10 min ago at 1,300; buyers pay 1,051
    assert (c.verdict, c.action, c.qty) == ("hold", None, 100)
    assert c.note == "off the GE in 1 h 50 min if it hasn't traded"


def test_past_two_hours_without_a_buyer_the_sell_is_cancelled_not_lowered():
    assert sell(None, params=P, placed_at=OLD).action == "reprice"  # today: lowered to market
    c = sell(None, params=ON, placed_at=OLD)
    assert (c.verdict, c.action, c.price, c.qty) == ("bank", "cancel", None, 100)
    assert c.note == "relist at 1,300 when buyers pay it"
    # Under break-even too, where today's call holds at break-even.
    assert sell(None, params=P, placed_at=OLD, market="down").verdict == "hold"
    assert sell(None, params=ON, placed_at=OLD, market="down").verdict == "bank"
    # Exactly two hours is past it; a second less is not.
    assert sell(None, params=ON, placed_at=NOW - 2 * H).verdict == "bank"
    assert sell(None, params=ON, placed_at=NOW - 2 * H + 1).verdict == "hold"


def test_a_trade_at_the_ask_restarts_the_two_hours():
    paid = [Bucket(NEWEST - 1_200, 1_300.0, 5, None, 0)]  # a buyer paid 1,300 some 25 min ago
    c = sell(None, params=ON, placed_at=OLD, history=paid)
    assert (c.verdict, c.action) == ("hold", None)


def test_a_relist_gets_thirty_minutes():
    assert sell(None, params=ON, relist=True).verdict == "hold"  # placed 10 min ago
    assert sell(None, params=ON, relist=True).note == "off the GE in 20 min if it hasn't traded"
    assert sell(None, params=ON, relist=True, placed_at=NOW - 1_800).verdict == "bank"
    assert sell(None, params=ON, placed_at=NOW - 1_800).verdict == "hold"  # a first listing


def test_cuts_the_hold_clock_and_sells_that_need_nothing_keep_their_calls():
    # The 48 h cut, with and without the switch.
    cut = sell(50, params=P, placed_at=OLD, market="down")
    assert cut.verdict == "cut" and sell(50, params=ON, placed_at=OLD, market="down") == cut
    # The hold clock's own steps come first.
    both = replace(CLOCK, bank_relist=True)
    assert sell(25, market="down", params=both) == sell(25, market="down")
    # Filling, at market and cost unknown: as before.
    for kw in (
        {"filled": 10, "last_fill_at": NOW - 300},
        {"price": 1_051},
        {"unit_cost": None, "placed_at": OLD},
    ):
        assert sell(None, params=ON, **kw) == sell(None, params=P, **kw), kw


# --- units off the GE ------------------------------------------------------------------------


def bars(highs, vol=40, low=1_000.0):
    """Closed five-minute buckets, newest first, with instant-buys at each of `highs`."""
    return [Bucket(NEWEST - 300 * i, high, vol, low, vol) for i, high in enumerate(highs)][::-1]


def relist(**kw):
    base = dict(
        qty=100, ask=1_100, unit_cost=1_000, banked_at=NOW - 1_800, now=NOW,
        buckets=bars([1_100.0] * 6), stale=False, exempt=False,
    )  # fmt: skip
    return verdict.relist_call(**(base | kw))


def test_buyers_paying_the_ask_list_it_again_scored_by_units_in_reach_times_the_gain():
    call, score = relist()
    # Half of 6 x 40 is 120, capped at the 100 held; the mark is the instant-sell price after
    # tax (980), under the 1,000 cost; 1,100 keeps 1,078.
    assert score == 100 * (net_proceeds(1_100) - 980) == 9_800
    assert (call.verdict, call.action, call.price, call.qty) == ("list", "list", 1_100, 100)
    assert (call.unit_profit, call.total_gp, call.basis) == (78, 7_800, "relist")
    assert call.break_even == break_even_ask(1_000)
    # Two buckets reach the ask: 40 units. Odd volumes round down per bucket.
    assert relist(buckets=bars([1_100.0, 1_150.0, 1_099.0, 1_099.0]))[1] == 40 * 98
    assert relist(buckets=bars([1_100.0] * 6, vol=5))[1] == 12 * 98
    # A cost under the instant-sell price is the mark; exempt items pay no tax.
    assert relist(unit_cost=900)[1] == 100 * (1_078 - 900)
    assert relist(exempt=True)[1] == 100 * (1_100 - 1_000)


def test_units_stay_off_until_rested_and_without_buyers_or_gain():
    def stays(**kw):
        call, score = relist(**kw)
        assert (call.verdict, call.action, call.price, score) == ("banked", None, None, 0), kw
        return call.reasons[0]

    assert "1 min to go" in stays(banked_at=NOW - 1_799 + 60)
    assert "No buyer paid 1,100" in stays(buckets=bars([1_099.0] * 6))
    assert "stale" in stays(stale=True)
    assert "no relist is judged" in stays(buckets=[])
    # 1,000 keeps 980 after tax, no more than the mark.
    assert "no more than" in stays(ask=1_000, unit_cost=990, buckets=bars([1_000.0] * 6))
    # Only closed buckets of the last 30 minutes count: not the seventh back, not the open one.
    old = [Bucket(NEWEST - 1_800, 1_100.0, 400, 1_000.0, 400), *bars([1_099.0] * 6)]
    assert "No buyer paid" in stays(buckets=old)
    forming = [*bars([1_099.0] * 6), Bucket(NEWEST + 300, 1_100.0, 400, 1_000.0, 400)]
    assert "No buyer paid" in stays(buckets=forming)


# --- the ledger and the page -----------------------------------------------------------------

N = T + 13  # test_web_trade_log's NOW
TBOW = 20997
SOLD_AT = 1_200  # the whip's ask; seed_market has buyers at 1,100


def banked(conn, *lots):
    """Each lot (slot, item, cost, ask): five units bought four hours ago, listed at `ask` for
    nearly three, cancelled an hour ago and carried since. Default: whips at SOLD_AT."""
    lots = lots or ((0, WHIP, 1_000, SOLD_AT),)

    def slots(state, filled=0):
        return {
            slot: (state, item, cost if filled else ask, 5, filled, cost * filled)
            for slot, item, cost, ask in lots
        }

    bridge(
        conn,
        (N - 4 * H - 100, {}),
        (N - 4 * H, slots("BOUGHT", 5)),
        (N - 4 * H + 60, slots("SELLING")),
        (N - H - 60, slots("SELLING")),
        (N - H, slots("CANCELLED_SELL")),
    )


def buyers_pay(conn, item, price, minutes=30, low=None):
    """Instant-buys at `price` in every closed bucket of the last `minutes`."""
    low = float(price - 100) if low is None else low
    for ts in range(N - 13 - minutes * 60, N - 13, 300):
        db.upsert_buckets(conn, "5m", ts, [(item, float(price), 400, low, 400)])


def view(conn, cfg, params, inventory, slots=None, bankroll=None):
    bridge(conn, (N - 1, slots or {}, inventory))
    snap = trade_log.Snapshot(conn, N, cfg, params, frozenset())
    ge = ge_bridge.load(conn, N)
    held = trade_log.holdings_view(snap, ge, bankroll)
    return held, trade_log.slot_board(snap, ge), (snap, ge)


def test_units_off_a_cancelled_sell_wait_off_the_list_and_keep_no_slot(conn, cfg):
    seed_market(conn)
    banked(conn)
    off, _, (snap, ge) = view(conn, cfg, P, [(WHIP, 5)])
    assert "banked" not in off and "banked" not in off["rows"][0]
    assert off["rows"][0]["verdict"] == "list"
    assert trade_log.reserved_sell_slots(snap, ge, None) == 1
    on, _, (snap, ge) = view(conn, cfg, ON, [(WHIP, 5)])
    (row,) = on["rows"]
    assert on["banked"] == [row]
    assert (row["banked"]["ask"], row["banked"]["relist"]) == (SOLD_AT, False)
    assert "No buyer paid 1,200" in row["banked"]["reasons"][0]
    assert trade_log.reserved_sell_slots(snap, ge, None) == 0
    assert cockpit.action_rows([], on, False) == []
    assert [r["item_id"] for r in cockpit.action_rows([], off, False)] == [WHIP]


def test_once_buyers_pay_the_ask_the_units_list_at_it_again(conn, cfg):
    seed_market(conn)
    banked(conn)
    buyers_pay(conn, WHIP, SOLD_AT)
    on, _, (snap, ge) = view(conn, cfg, ON, [(WHIP, 5)])
    (row,) = on["rows"]
    assert on["banked"] == [] and row["banked"]["relist"] is True
    assert (row["verdict"], row["suggested_ask"], row["basis"]) == ("list", SOLD_AT, "relist")
    assert row["expected_profit_gp"] == 5 * (net_proceeds(SOLD_AT) - 1_000)
    (action,) = cockpit.action_rows([], on, False)
    assert (action["needs"], action["to_list"]) == (True, 5)
    assert trade_log.reserved_sell_slots(snap, ge, None) == 1


def cancelled_after(conn, listed_s, ask=SOLD_AT):
    """Five whips bought, listed at `ask` and cancelled `listed_s` later, an hour ago."""
    offer = (WHIP, ask, 5, 0, 0)
    bridge(
        conn,
        (N - 5 * H - 100, {}),
        (N - 5 * H, {0: ("BOUGHT", WHIP, 1_000, 5, 5, 5_000)}),
        (N - H - listed_s, {0: ("SELLING", *offer)}),
        (N - H - 60, {0: ("SELLING", *offer)}),
        (N - H, {0: ("CANCELLED_SELL", *offer)}),
    )


def test_a_first_listing_cancelled_inside_its_two_hours_is_not_banked(conn, cfg):
    seed_market(conn)
    cancelled_after(conn, 2 * H - 60)  # a change of price or of mind, not the Take off call
    held, _, _ = view(conn, cfg, ON, [(WHIP, 5)])
    assert held["banked"] == [] and "banked" not in held["rows"][0]
    assert held["rows"][0]["verdict"] == "list"


def test_one_cancelled_at_two_hours_is(conn, cfg):
    seed_market(conn)
    cancelled_after(conn, 2 * H)
    held, _, _ = view(conn, cfg, ON, [(WHIP, 5)])
    assert held["banked"] == held["rows"] and held["rows"][0]["banked"]["ask"] == SOLD_AT


def test_a_small_leftover_is_folded_away_as_before_and_takes_no_relist_turn(conn, cfg):
    seed_market(conn)
    banked(conn)
    buyers_pay(conn, WHIP, SOLD_AT)
    held, _, _ = view(conn, cfg, ON, [(WHIP, 5)], bankroll=10**9)
    assert held["rows"] == [] and held["banked"] == []
    assert [r["item_id"] for r in held["leftovers"]] == [WHIP]
    assert "banked" not in held["leftovers"][0]


def test_the_hold_clock_keeps_its_units(conn, cfg):
    seed_market(conn)
    banked(conn)  # bought four hours ago
    held, _, _ = view(conn, cfg, replace(ON, hold_market_h=3.0), [(WHIP, 5)])
    assert held["banked"] == [] and "banked" not in held["rows"][0]
    held, _, _ = view(conn, cfg, replace(ON, hold_market_h=5.0), [(WHIP, 5)])
    assert held["banked"] == held["rows"]


def test_the_same_units_at_another_price_are_a_new_listing_with_two_hours(conn, cfg):
    two_banked(conn)
    lower = {1: ("SELLING", TBOW, 2_250, 5, 0, 0)}  # not the 2,300 it came off at
    bridge(conn, (N - 1_900, lower, [(WHIP, 5)]))
    buyers_pay(conn, TBOW, 2_000, minutes=120)  # no buyer at it
    held, (slot,), _ = view(conn, cfg, ON, [(WHIP, 5)], lower)
    assert (slot["verdict"], slot["action"]) == ("hold", None)
    # And it is no relist in progress: the whip takes its turn.
    assert held["rows"][0]["banked"]["relist"] is True


def test_a_relist_taken_off_after_thirty_minutes_is_banked_again(conn, cfg):
    seed_market(conn)
    banked(conn)
    again = (WHIP, SOLD_AT, 5, 0, 0)
    bridge(
        conn,
        (N - 50 * 60, {0: ("SELLING", *again)}, []),
        (N - 16 * 60, {0: ("SELLING", *again)}, []),
        (N - 15 * 60, {0: ("CANCELLED_SELL", *again)}, []),  # 35 minutes listed
    )
    held, _, _ = view(conn, cfg, ON, [(WHIP, 5)])
    (row,) = held["banked"]
    assert row["banked"]["at"] == N - 15 * 60 and "15 min to go" in row["banked"]["reasons"][0]


def test_a_later_buy_of_the_item_ends_the_banked_state(conn, cfg):
    seed_market(conn)
    banked(conn)
    bridge(
        conn,
        (N - 600, {1: ("BUYING", WHIP, 1_000, 3, 0, 0)}, [(WHIP, 5)]),
        (N - 300, {1: ("BOUGHT", WHIP, 1_000, 3, 3, 3_000)}, [(WHIP, 5)]),
    )
    held, _, _ = view(conn, cfg, ON, [(WHIP, 8)])
    assert held["banked"] == [] and "banked" not in held["rows"][0]


def two_banked(conn):
    seed_market(conn)
    # An hourly two-sided bucket makes the bow a held row (bridge_views._tradeable).
    db.upsert_buckets(conn, "1h", N - 13 - H, [(TBOW, 2_000.0, 4_800, 1_900.0, 4_800)])
    buyers_pay(conn, TBOW, 2_000, minutes=120)
    banked(conn, (0, WHIP, 1_000, SOLD_AT), (1, TBOW, 2_000, 2_300))
    buyers_pay(conn, WHIP, SOLD_AT)
    buyers_pay(conn, TBOW, 2_300)


def test_one_lot_relists_at_a_time_the_best_score_first(conn, cfg):
    two_banked(conn)
    held, _, _ = view(conn, cfg, ON, [(WHIP, 5), (TBOW, 5)])
    rows = {r["item_id"]: r for r in held["rows"]}
    # Per unit the bow keeps 2,254 - 2,000 = 254 over its mark, the whip 1,176 - 1,000 = 176.
    assert rows[TBOW]["banked"]["relist"] is True and rows[WHIP]["banked"]["relist"] is False
    assert held["banked"] == [rows[WHIP]]
    assert "another relist goes first" in rows[WHIP]["banked"]["reasons"][0]


def test_a_resting_relist_blocks_the_next_and_comes_off_after_thirty_minutes(conn, cfg):
    two_banked(conn)
    relisted = {1: ("SELLING", TBOW, 2_300, 5, 0, 0)}
    bridge(conn, (N - 1_900, relisted, [(WHIP, 5)]))
    held, board, _ = view(conn, cfg, ON, [(WHIP, 5)], relisted)
    (row,) = held["rows"]
    assert row["banked"]["relist"] is False and held["banked"] == [row]
    (slot,) = board
    # Buyers paid 2,300 in the last half hour, so the relist is still inside its window.
    assert (slot["item_id"], slot["verdict"]) == (TBOW, "at_market")
    # The same listing with no buyer at it comes off at 30 minutes, where a first listing waits.
    buyers_pay(conn, TBOW, 2_000, minutes=120)
    _, (slot,), _ = view(conn, cfg, ON, [(WHIP, 5)], relisted)
    assert (slot["verdict"], slot["action"]) == ("bank", "cancel")
    _, (slot,), _ = view(conn, cfg, P, [(WHIP, 5)], relisted)
    assert slot["verdict"] != "bank"


def test_the_page_shows_the_take_off_step_and_the_waiting_units(client, conn, screen, set_params):
    seed_market(conn)
    banked(conn)
    bridge(conn, (N - 1, {}, [(WHIP, 5)]))
    page = client.get("/flip/section/sell").text
    assert 'id="banked-lots"' not in page and 'id="held-4151"' in page
    set_params(bank_relist=True)
    page = client.get("/flip/section/sell").text
    assert "1 item off the GE, waiting for buyers" in page and "relists at 1,200" in page
    assert 'id="held-4151"' not in page


def test_the_page_words_a_sell_past_its_two_hours_as_take_off(client, conn, screen, set_params):
    seed_market(conn)
    listed = {0: ("SELLING", WHIP, 1_150, 5, 0, 0)}
    bridge(
        conn,
        (N - 3 * H - 100, {}),
        (N - 3 * H, {0: ("BOUGHT", WHIP, 1_000, 5, 5, 5_000)}),
        (N - 2 * H - 100, listed),
        (N - 100, listed),
    )
    set_params(bank_relist=True)
    row = client.get("/flip/section/sell").text.split('id="slot-0"', 1)[1].split("</tbody>")[0]
    assert 'data-verdict="bank"' in row and ">Take off<" in row
    assert "Cancel, keep the rest" in row and "relist at 1,150 when buyers pay it" in row
    board = client.get("/positions").text.split('<section id="slot-board"', 1)[1]
    assert "Take off: cancel and keep the rest (relist at 1,150 when buyers pay it)" in board
