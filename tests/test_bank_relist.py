"""Bank and relist (research r35, bank-relist-protocol): Params.bank_relist, off by default.

Off, every call is today's: test_hold_clock's identity fixture already pins the resting-sell and
held-stock calls of the default parameters, and the first test here pins the new argument. On, a
resting sell of known cost no buyer has paid for two hours is cancelled and kept off the GE, and
the units list at that ask again once buyers pay it."""

# ruff: noqa: F811 (the imported fixtures are test arguments)
from dataclasses import replace

from test_hold_clock import CLOCK, NEWEST, NOW, H, P, sell
from trade_fixture import (  # noqa: F401 (fixtures)
    WHIP,
    T,
    _empty_screen_cache,
    bridge,
    cfg,
    clock,
    conn,
    screen,
    seed_market,
)

from ge_advisor import db
from ge_advisor.engine import verdict
from ge_advisor.engine.model import Bucket
from ge_advisor.engine.tax import break_even_ask, net_proceeds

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

N = T + 13  # trade_fixture's NOW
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


def two_banked(conn):
    seed_market(conn)
    # An hourly two-sided bucket makes the bow a held row (bridge_views._tradeable).
    db.upsert_buckets(conn, "1h", N - 13 - H, [(TBOW, 2_000.0, 4_800, 1_900.0, 4_800)])
    buyers_pay(conn, TBOW, 2_000, minutes=120)
    banked(conn, (0, WHIP, 1_000, SOLD_AT), (1, TBOW, 2_000, 2_300))
    buyers_pay(conn, WHIP, SOLD_AT)
    buyers_pay(conn, TBOW, 2_300)
