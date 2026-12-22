import time
from datetime import UTC, datetime

import pytest

from ge_advisor.engine.model import Bucket, Params
from ge_advisor.engine.positions import COMEBACK, advise_position
from ge_advisor.engine.tax import break_even_ask, net_proceeds
from ge_advisor.engine.verdict import SELL_PATIENCE_S, held_call, list_price, slot_call, trades

NOW = int(datetime(2026, 11, 18, 12, 0, 13, tzinfo=UTC).timestamp())
NEWEST = NOW - 13 - 300  # start of the newest closed 5m bucket (11:55)
# The loss cut on at 5%, to test it (off by default since research r12); max_hold_h 48.
P = Params(cut_loss_fraction=0.05)
H = 3600
W = SELL_PATIENCE_S


def b(minutes_ago, high=None, low=None, high_vol=100, low_vol=100):
    """The 5m bucket starting `minutes_ago` minutes before the newest one."""
    return Bucket(
        NEWEST - 60 * minutes_ago,
        high,
        high_vol if high is not None else 0,
        low,
        low_vol if low is not None else 0,
    )


def two(high):
    """Two buckets ending in the last 15 min with buyers at `high`: a 15-min price of high - 1."""
    return [b(5, high=high), b(0, high=high)]


def offer(**kw):
    base = dict(
        side="buy",
        state="BUYING",
        price=1_000,
        qty=100,
        filled=0,
        spent=0,
        placed_at=NOW - 120,
        last_fill_at=None,
        now=NOW,
        buckets=[],
        latest=None,
        stale=False,
        unit_cost=None,
        held_since=None,
        exempt=False,
        params=P,
    )
    return slot_call(**(base | kw))


def sell(**kw):
    """A sell listed W ago, so patience is over unless a test says otherwise."""
    return offer(
        **({"side": "sell", "state": "SELLING", "price": 1_100, "placed_at": NOW - W} | kw)
    )


# --- the market evidence ---------------------------------------------------------------------


def test_trades_take_the_offers_side_from_closed_buckets_and_fresh_prints():
    buckets = [
        b(0, high=1_100, low=1_000),
        b(25, high=1_090, low=990),  # ended 25 min 13 s ago: kept
        b(30, high=1_080, low=980),  # ended 30 min 13 s ago: too old
        Bucket(NEWEST + 300, 1_200, 5, 1_150, 5),  # still open
        b(5, high=None, low=999, low_vol=0),  # no volume
    ]
    sells = trades(buckets, (1_105, NOW - 5, 1_001, NOW + 60), fills="sell", now=NOW)
    assert [t.price for t in sells] == [1_090, 1_100, 1_105]  # oldest first: buckets by their end
    buys = trades(buckets, (1_105, NOW - 5, 1_001, NOW + 60), fills="buy", now=NOW)
    assert [t.price for t in buys] == [990, 1_000]  # a future print is ignored
    with pytest.raises(ValueError):
        trades(buckets, None, fills="BUY", now=NOW)


def test_list_price_is_one_gp_under_the_freshest_instant_buy():
    assert list_price([b(5, high=1_100), b(0, high=1_090.4)], None, NOW).price == 1_089
    assert list_price([b(0, high=1_090)], (1_120, NOW - 5, None, None), NOW).price == 1_119
    # A print inside the newest bucket is no fresher than the bucket's end.
    assert list_price([b(0, high=1_090)], (1_120, NOW - 30, None, None), NOW).price == 1_089
    assert list_price([b(0, high=1.2)], None, NOW).price == 1
    assert list_price([b(0, low=1_000)], None, NOW) is None


# --- active offers ---------------------------------------------------------------------------


def test_a_trade_at_or_through_the_price_puts_the_offer_at_market_even_before_placement():
    c = offer(buckets=[b(10, low=1_000.4, high=1_100), b(0, low=1_004, high=1_100)])
    assert (c.verdict, c.action, c.price) == ("at_market", None, None)
    assert c.market == 1_004 and c.exit_price == 1_099
    assert c.unit_profit == net_proceeds(1_099) - 1_000 == 78  # tax 21
    s = sell(buckets=[b(0, high=1_100)])
    assert (s.verdict, s.unit_profit) == ("at_market", None)  # cost unknown: no profit claimed
    assert sell(buckets=[b(0, high=1_100)], unit_cost=1_000).unit_profit == 1_078 - 1_000


def test_a_recent_fill_wins_over_the_market():
    c = offer(buckets=[b(0, low=1_050)], filled=40, last_fill_at=NOW - 590)
    assert (c.verdict, c.idle_s) == ("filling", 590)
    old = offer(buckets=[b(0, low=1_050, high=1_100)], filled=40, last_fill_at=NOW - 610)
    assert old.verdict == "behind"


def test_behind_buy_moves_one_gp_past_the_freshest_trade_for_what_is_left():
    buckets = [b(15, low=990, high=1_100), b(0, low=1_010.4, high=1_100)]  # 990 ended 15m13s ago
    c = offer(buckets=buckets, filled=30)
    assert (c.verdict, c.action, c.price, c.qty) == ("behind", "reprice", 1_011, 70)
    assert c.unit_profit == net_proceeds(1_099) - 1_011 == 67
    assert c.total_gp == 67 * 70
    # A fresher /latest print sets the level.
    c = offer(buckets=buckets, latest=(None, None, 1_020, NOW - 5))
    assert (c.verdict, c.price, c.market, c.market_age_s) == ("behind", 1_021, 1_020, 5)


def test_a_print_at_the_price_counts_as_a_trade_there():
    c = offer(buckets=[b(0, low=1_010)], latest=(None, None, 1_000, NOW - 60))
    assert c.verdict == "at_market"


def test_at_market_warns_when_the_newest_trade_has_moved_past_the_price():
    c = offer(buckets=[b(0, low=1_000)], latest=(None, None, 1_004, NOW - 5))
    assert c.verdict == "at_market" and c.market == 1_004
    assert any("newest trade, 1,004 just now" in r for r in c.reasons)
    assert not any("newest" in r for r in offer(buckets=[b(0, low=1_000)]).reasons)


def test_behind_buy_without_exit_evidence_holds_and_says_why():
    c = offer(buckets=[b(0, low=1_010)])
    assert (c.verdict, c.action, c.price, c.exit_price) == ("hold", None, None, None)
    assert any("can't be judged" in r for r in c.reasons)


def test_chasing_a_bid_that_leaves_too_little_says_cancel():
    # Sellers fill bids at 1,076; selling at 1,099 keeps 1,078, so 1,077 would earn 1 gp.
    c = offer(buckets=[b(0, low=1_076, high=1_100)])
    assert (c.verdict, c.action, c.price, c.unit_profit) == ("no_margin", "cancel", 1_077, 1)
    assert any("it keeps 78 each if it ever fills" in r for r in c.reasons)  # the bid itself pays
    # Exactly the buy list's floor is enough: 1,067 keeps 11, 1% of it rounded up.
    assert offer(buckets=[b(0, low=1_066, high=1_100)]).verdict == "behind"


# --- buys: the exit price every margin is checked at -----------------------------------------


def test_a_buys_exit_is_the_higher_of_the_planned_ask_and_the_15_min_price_else_a_print():
    from ge_advisor.engine.verdict import Exit, buy_exit

    fresh_low = (1_000, NOW - 5, None, None)  # a newer, lower instant-buy print
    assert buy_exit(two(1_100), fresh_low, None, NOW) == Exit(1_099, "market")
    assert buy_exit(two(1_100), None, 1_150, NOW) == Exit(1_150, "planned")
    assert buy_exit(two(1_100), None, 1_050, NOW) == Exit(1_099, "market")
    assert buy_exit(two(1_100), None, 1_099, NOW) == Exit(1_099, "planned")  # as held_call
    # No 15-min price: the planned ask, else the newest print with its time, else nothing.
    one = [b(0, high=1_100)]
    assert buy_exit(one, None, 1_150, NOW) == Exit(1_150, "planned")
    assert buy_exit(one, None, None, NOW) == Exit(1_099, "print", NEWEST + 300)
    assert buy_exit(one, fresh_low, None, NOW) == Exit(999, "print", NOW - 5)
    assert buy_exit([b(0, low=1_000)], None, None, NOW) is None


def test_one_low_print_no_longer_cancels_a_raise_the_15_min_price_pays_for():
    # Buyers at 1,100 in both recent buckets, then one instant-buy at 1,020 just now. Sellers
    # fill bids at 1,010: the raise to 1,011 keeps 67 at the 15-min price of 1,099.
    buckets = [b(5, high=1_100), b(0, low=1_010, high=1_100)]
    c = offer(buckets=buckets, latest=(1_020, NOW - 5, None, None))
    assert (c.verdict, c.action, c.price, c.exit_price, c.unit_profit) == (
        "behind", "reprice", 1_011, 1_099, net_proceeds(1_099) - 1_011,
    )  # fmt: skip
    assert any("Selling at 1,099 (the 15-min price) leaves 67 gp" in r for r in c.reasons)


def test_one_high_print_no_longer_blesses_a_raise_the_15_min_price_refuses():
    # Buyers at 1,030 in the recent buckets and one at 1,200 just now: at the 15-min price of
    # 1,029 the raise to 1,011 loses 2 gp a unit.
    buckets = [b(5, high=1_030), b(0, low=1_010, high=1_030)]
    c = offer(buckets=buckets, latest=(1_200, NOW - 5, None, None))
    assert (c.verdict, c.action, c.price, c.exit_price, c.unit_profit) == (
        "no_margin", "cancel", 1_011, 1_029, -2,
    )  # fmt: skip


def test_a_raise_must_keep_the_buy_lists_floor_at_the_exit_price():
    # The 15-min price 1,099 nets 1,078. A raise to 1,067 keeps 11, exactly 1% of it rounded up
    # to the gp; 1,068 keeps 10 under its 11.
    ok = offer(buckets=[b(5, high=1_100), b(0, low=1_066, high=1_100)])
    assert (ok.verdict, ok.price, ok.unit_profit) == ("behind", 1_067, 11)
    c = offer(buckets=[b(5, high=1_100), b(0, low=1_067, high=1_100)], filled=40, spent=40_000)
    assert (c.verdict, c.action, c.price, c.qty, c.unit_profit) == (
        "no_margin", "cancel", 1_068, 60, 10,
    )  # fmt: skip
    assert c.note == "Buy now's floor 11"
    assert any("Buy now needs 11 (1% of the bid, at least 3 gp)" in r for r in c.reasons)
    assert any("At 1,068, selling at 1,099 (the 15-min price) keeps 10" in r for r in c.reasons)
    assert "The 60 left would keep 600 gp, 60 under that floor." in c.reasons
    assert "List the 40 bought so far at 1,099." in c.reasons  # held_call's price for them
    # A raise that loses says how much the rest would lose.
    loss = offer(buckets=[b(5, high=1_100), b(0, low=1_090, high=1_100)])
    assert "The 100 left would lose 1,300 gp." in loss.reasons  # 1,091 keeps -13
    # Under 300 gp the minimum unit profit is the larger floor: 202 keeps 3 at 209, 203 keeps 2.
    cheap = dict(price=150, buckets=[b(5, high=210), b(0, low=201, high=210)])
    assert offer(**cheap).verdict == "behind"
    cheap["buckets"] = [b(5, high=210), b(0, low=202, high=210)]
    assert (offer(**cheap).verdict, offer(**cheap).note) == ("no_margin", "Buy now's floor 3")
    # The floor follows the setting: at 2%, 1,067 needs 22.
    strict = Params(min_margin_fraction=0.02)
    assert offer(buckets=[b(5, high=1_100), b(0, low=1_066, high=1_100)], params=strict).note == (
        "Buy now's floor 22"
    )


def test_a_linked_pick_is_judged_at_the_ask_it_was_planned_at():
    # The 15-min price 1,030 nets 1,010: a raise to 1,011 would lose. Planned to sell at 1,100,
    # where the bought units will be listed, it keeps 67.
    buckets = [b(5, high=1_031), b(0, low=1_010, high=1_031)]
    assert offer(buckets=buckets).verdict == "no_margin"
    c = offer(buckets=buckets, quoted_ask=1_100)
    assert (c.verdict, c.price, c.exit_price, c.unit_profit) == ("behind", 1_011, 1_100, 67)
    assert any("(the ask this buy was planned at)" in r for r in c.reasons)
    keep = offer(buckets=[b(5, high=1_031), b(0, low=1_000, high=1_031)], quoted_ask=1_100)
    assert (keep.verdict, keep.unit_profit) == ("at_market", net_proceeds(1_100) - 1_000)


def test_filling_and_at_market_bids_stay_keep_with_the_margin_at_the_exit_price():
    # Research r23: cancelling such bids when their own price keeps under a floor at the exit
    # price cost money on the owner's offers, so the call stays Keep and states the margin.
    buckets = [b(5, high=1_000), b(0, low=1_000, high=1_000)]
    high_print = (1_200, NOW - 5, None, None)
    at = offer(buckets=buckets, latest=high_print)
    assert (at.verdict, at.action, at.exit_price, at.unit_profit) == ("at_market", None, 999, -20)
    fill = offer(buckets=buckets, latest=high_print, filled=10, last_fill_at=NOW - 60)
    assert (fill.verdict, fill.action, fill.unit_profit) == ("filling", None, -20)
    assert any("Selling at 999 (the 15-min price) leaves -20 gp" in r for r in fill.reasons)


def test_without_a_15_min_price_the_margin_is_checked_at_the_newest_print_and_says_so():
    c = offer(buckets=[b(0, low=1_000, high=1_100)])
    assert (c.verdict, c.exit_price) == ("at_market", 1_099)
    assert any("(no 15-min price yet: 1 gp under the instant-buy just now)" in r for r in c.reasons)


def test_a_placement_test_bid_is_held_on_the_15_min_price_not_one_print():
    # A test bid of 1,070 behind sellers at 1,080. One instant-buy at 1,090 just now would leave
    # it -2 gp; the 15-min price 1,099 leaves it 8, over the 3 gp minimum: hold it.
    buckets = [b(5, high=1_100), b(0, low=1_080, high=1_100)]
    c = offer(buckets=buckets, latest=(1_090, NOW - 5, None, None), price=1_070,
              test_until=NOW + 600)  # fmt: skip
    assert (c.verdict, c.action, c.unit_profit) == ("hold", None, 8)


# --- buys: overnight picks (start_of_day.open_bid_call) ---------------------------------------


def test_an_overnight_pick_is_kept_at_its_bid_while_its_buy_window_runs():
    behind = [b(5, high=1_100), b(0, low=1_010, high=1_100)]  # the day rule raises to 1,011
    end = NOW + 2 * H
    c = offer(buckets=behind, window_end=end)
    assert (c.verdict, c.action, c.price, c.qty) == ("hold", None, None, 100)
    assert c.note == "overnight pick, buy window 2 h more"
    assert any("An overnight pick, bid low on purpose: keep it at 1,000" in r for r in c.reasons)
    # Hours without a trade on its side: kept, not called dead.
    quiet = offer(placed_at=NOW - 6 * H, buckets=[], window_end=end)
    assert (quiet.verdict, quiet.action, quiet.note) == ("hold", None, c.note)
    # Trades at its price: the usual Keep.
    assert offer(buckets=[b(0, low=1_000)], window_end=end).verdict == "at_market"
    # A day bid left overnight (no window) keeps the day calls.
    assert offer(buckets=behind).verdict == "behind"
    assert offer(placed_at=NOW - 6 * H, buckets=[]).verdict == "dead"


def test_an_overnight_pick_is_cancelled_once_its_buy_window_has_ended_whatever_its_fills():
    from ge_advisor.engine import start_of_day

    two_sided = [b(5, high=1_100), b(0, low=1_000, high=1_100)]
    c = offer(buckets=two_sided, filled=10, spent=9_900, last_fill_at=NOW - 60, window_end=NOW)
    assert (c.verdict, c.action, c.qty) == ("window_over", "cancel", 90)
    assert c.collect_gp == start_of_day.open_bid_call(1_000, 100, 9_900, NOW, NOW).frees == 90_100
    assert any("returns 90,100 gp for today's picks" in r for r in c.reasons)
    assert "List the 10 bought so far at 1,099." in c.reasons
    # One second before the end it is still kept.
    early = offer(buckets=two_sided, filled=10, spent=9_900, last_fill_at=NOW - 60,
                  window_end=NOW + 1)  # fmt: skip
    assert early.verdict == "filling"
    # The window is a clock rule: stale prices do not hold back the cancel, only the kept bid.
    stale = offer(stale=True, window_end=NOW)
    assert (stale.verdict, stale.action, stale.collect_gp) == ("window_over", "cancel", 100_000)
    assert offer(stale=True, window_end=NOW + 1).verdict == "stale"


def test_a_placement_test_bid_is_kept_for_the_tests_horizon_then_called_as_usual():
    # A join bid of 1,000 placed 2 min ago; sellers now fill bids at 1,010.
    buckets = [b(0, low=1_010.4, high=1_100)]
    until = NOW - 120 + 900
    c = offer(buckets=buckets, filled=30, test_until=until)
    assert (c.verdict, c.action, c.price, c.qty) == ("hold", None, None, 70)
    assert c.note == "the placement test has 13 min left" and c.market == 1_010
    assert c.unit_profit == net_proceeds(1_099) - 1_000  # at its own price
    assert any("placement test: keep it at 1,000 for 13 min" in r for r in c.reasons)
    # From the end of the horizon on, the usual raise.
    late = offer(buckets=buckets, filled=30, test_until=until, now=until)
    assert (late.verdict, late.action, late.price) == ("behind", "reprice", 1_011)
    # Not a test buy: the usual raise at once.
    assert offer(buckets=buckets, filled=30).verdict == "behind"


def test_a_placement_test_bid_that_no_longer_keeps_the_minimum_is_still_cancelled():
    # Selling at 1,099 keeps 1,078: at the test bid of 1,076 that is 2 gp, under the 3 gp minimum.
    c = offer(buckets=[b(0, low=1_080, high=1_100)], price=1_076, test_until=NOW + 600)
    assert (c.verdict, c.action) == ("no_margin", "cancel")
    # With its own price still paying the minimum, the test holds it rather than chase.
    held = offer(buckets=[b(0, low=1_080, high=1_100)], price=1_075, test_until=NOW + 600)
    assert held.verdict == "hold" and held.unit_profit == 3
    # Filling or at market are unaffected: the test only replaces the call to raise.
    assert offer(buckets=[b(0, low=1_000)], test_until=NOW + 600).verdict == "at_market"


def test_behind_sell_with_known_cost_shows_profit_at_the_new_price():
    c = sell(buckets=[b(0, high=1_080)], unit_cost=1_000, filled=4)
    assert (c.verdict, c.price, c.qty) == ("behind", 1_079, 96)
    assert c.break_even == break_even_ask(1_000) == 1_020
    assert c.unit_profit == net_proceeds(1_079) - 1_000 == 58  # tax 21
    assert c.total_gp == 58 * 96


def test_a_behind_sell_is_lowered_off_a_multiple_of_50():
    # Listed at 1,150; buyers paid 1,101: 1,100 is 1 gp past, and 1,099 nets the same.
    c = sell(price=1_150, buckets=[b(0, high=1_101)], unit_cost=1_000)
    assert (c.verdict, c.action, c.price, c.unit_profit) == ("behind", "reprice", 1_099, 78)
    assert "1,100 is 1 gp past that, and 1,099 nets the same." in c.reasons[0]
    untaxed = sell(price=1_150, buckets=[b(0, high=1_101)], unit_cost=1_000, exempt=True)
    assert untaxed.price == 1_100 and untaxed.reasons[0].endswith("1,100 is 1 gp past that.")


def test_behind_sell_with_unknown_cost_claims_no_profit():
    c = sell(buckets=[b(0, high=1_080)])
    assert (c.verdict, c.price, c.unit_profit, c.total_gp) == ("behind", 1_079, None, None)
    assert any("Cost unknown" in r for r in c.reasons)


def test_a_behind_sell_is_lowered_to_the_market_down_to_exactly_break_even():
    # Cost 1,000 breaks even at 1,020 (1,020 less 20 tax). Buyers paid 1,021: 1,020 is the move.
    c = sell(buckets=[b(0, high=1_021)], unit_cost=1_000)
    assert (c.verdict, c.action, c.price, c.unit_profit) == ("behind", "reprice", 1_020, 0)


def test_a_sell_never_moves_under_break_even_it_holds_there_instead():
    # Buyers paid 1,001, so the market move would be 1,000: under break-even by 20 gp a unit,
    # 2.0% of cost, under the 5% cut. The ask comes down to break-even and no further.
    c = sell(buckets=[b(0, high=1_001)], unit_cost=1_000, filled=10, qty=110)
    assert (c.verdict, c.action, c.price, c.qty) == ("hold", "reprice", 1_020, 100)
    assert (c.unit_profit, c.total_gp, c.break_even, c.market) == (0, 0, 1_020, 1_001)
    assert c.note == COMEBACK
    assert any("76%" in r and "within 2 h" in r for r in c.reasons)
    assert any("2.0% of cost (under the 5.0% cut threshold)" in r for r in c.reasons)
    # One more gp of market keeps it a plain lower.
    assert sell(buckets=[b(0, high=1_021)], unit_cost=1_000).verdict == "behind"


def test_an_ask_already_at_or_under_break_even_is_kept_not_lowered_or_raised():
    at = sell(price=1_020, buckets=[b(0, high=1_001)], unit_cost=1_000)
    assert (at.verdict, at.action, at.price, at.unit_profit, at.qty) == ("hold", None, None, 0, 100)
    under = sell(price=1_010, buckets=[b(0, high=1_001)], unit_cost=1_000, qty=10)
    assert (under.verdict, under.action, under.unit_profit, under.total_gp) == (
        "hold",
        None,
        net_proceeds(1_010) - 1_000,  # -10: the loss already accepted, not deepened
        -100,
    )


def test_a_sell_is_cut_at_exactly_the_loss_threshold():
    # Market move 969 nets 950: loses 50 a unit, exactly 5.0% of 1,000.
    c = sell(buckets=[b(0, high=970)], unit_cost=1_000, qty=10)
    assert (c.verdict, c.action, c.price, c.unit_profit, c.total_gp) == (
        "cut",
        "reprice",
        969,
        -50,
        -500,
    )
    assert c.note == "cut at 5.0% of cost"
    assert any("loses 500 gp" in r for r in c.reasons)
    assert any("at least the 5.0% cut threshold" in r for r in c.reasons)
    # 970 nets 951: 4.9%, so hold at break-even.
    assert sell(buckets=[b(0, high=971)], unit_cost=1_000).verdict == "hold"


def test_a_sell_is_cut_at_exactly_the_hold_limit_and_unknown_age_never_cuts_on_age():
    market = [b(0, high=1_001)]  # a 2% loss: under the cut threshold
    old = sell(buckets=market, unit_cost=1_000, held_since=NOW - 48 * H)
    # 1 gp under the market's 1,000: 999 nets the same (tax.off_round_ask).
    assert (old.verdict, old.action, old.price) == ("cut", "reprice", 999)
    assert old.note == "cut after 48 h held"
    assert any("held 48.0 h, at least the 48 h limit" in r for r in old.reasons)
    younger = sell(buckets=market, unit_cost=1_000, held_since=NOW - 48 * H + 1)
    assert (younger.verdict, younger.price) == ("hold", 1_020)
    unknown = sell(buckets=market, unit_cost=1_000, held_since=None)
    assert unknown.verdict == "hold"
    assert any("the buy time is unknown" in r for r in unknown.reasons)
    # A configured limit is honoured.
    short = sell(
        buckets=market, unit_cost=1_000, held_since=NOW - 2 * H, params=Params(max_hold_h=2)
    )
    assert short.verdict == "cut"


def test_a_behind_sell_holds_its_ask_for_two_hours_without_a_trade_then_lowers():
    market = [b(0, high=1_080)]  # buyers at 1,080 under a 1,100 ask, cost 1,000: N 1,079 clears it
    wait = sell(placed_at=NOW - W + 1, buckets=market, unit_cost=1_000)
    assert (wait.verdict, wait.action, wait.price, wait.qty) == ("hold", None, None, 100)
    assert wait.note == f"{COMEBACK}; lower in 1 min if it hasn't traded"
    assert wait.unit_profit == net_proceeds(1_100) - 1_000  # at the ask it keeps
    assert any("2 h without a trade before lowering" in r for r in wait.reasons)
    assert sell(placed_at=NOW - 3_600, buckets=market).note.endswith(
        "lower in 1 h if it hasn't traded"
    )
    done = sell(placed_at=NOW - W, buckets=market, unit_cost=1_000)
    assert (done.verdict, done.action, done.price) == ("behind", "reprice", 1_079)


def test_a_fill_or_a_trade_at_the_ask_restarts_the_patience_clock():
    market = [b(0, high=1_080)]
    old = NOW - 3 * W
    assert (
        sell(placed_at=old, buckets=market, last_fill_at=NOW - W + 60, filled=1).verdict == "hold"
    )
    assert sell(placed_at=old, buckets=market, last_fill_at=NOW - W, filled=1).verdict == "behind"
    # A bucket whose buyers reached 1,100 ended 45 min 13 s ago: 74 min 47 s to go.
    reached = sell(placed_at=old, buckets=market, history=[b(45, high=1_100.4)])
    assert reached.verdict == "hold" and reached.note.endswith(
        "lower in 1 h 15 min if it hasn't traded"
    )
    assert sell(placed_at=old, buckets=market, history=[b(45, high=1_099)]).verdict == "behind"
    # Before the ask was placed, a trade there says nothing about it.
    placed = NOW - W
    early = Bucket(placed - 600, 1_150.0, 5, None, 0)  # ended 5 min before placement
    assert sell(placed_at=placed, buckets=market, history=[early]).verdict == "behind"
    # Nor does a bucket that straddles placement: it may average trades from before it.
    straddle = Bucket(placed - 120, 1_150.0, 5, None, 0)
    assert sell(placed_at=placed, buckets=market, history=[straddle]).verdict == "behind"
    started = Bucket(placed, 1_150.0, 5, None, 0)
    assert sell(placed_at=placed, buckets=market, history=[started]).verdict == "hold"
    # A /latest print at the ask counts too (20 min ago: older than at-market's 15 min).
    assert (
        sell(placed_at=old, buckets=market, latest=(1_100, NOW - 1_200, None, None)).verdict
        == "hold"
    )


def test_patience_comes_before_the_break_even_floor_and_the_cut_overrides_it():
    under = [b(0, high=1_001)]  # N 1,000 under break-even 1,020, a 2% loss
    early = sell(placed_at=NOW - 600, buckets=under, unit_cost=1_000)
    assert (early.verdict, early.action) == ("hold", None) and "lower in" in early.note
    later = sell(buckets=under, unit_cost=1_000)
    assert (later.verdict, later.action, later.price) == ("hold", "reprice", 1_020)
    # An ask at break-even is never lowered, so there is no countdown.
    at = sell(price=1_020, placed_at=NOW - 600, buckets=under, unit_cost=1_000)
    assert (at.verdict, at.action, at.note) == ("hold", None, COMEBACK)
    # Held 48 h: cut to the market at once, listed a minute ago or not.
    cut = sell(placed_at=NOW - 60, buckets=under, unit_cost=1_000, held_since=NOW - 48 * H)
    assert (cut.verdict, cut.action, cut.price) == ("cut", "reprice", 999)  # off the round 1,000


def test_without_a_known_placement_time_patience_is_skipped():
    # The slot was only seen just now (no lifecycle): the clock can't be timed, so lower at once.
    c = sell(placed_at=NOW - 30, buckets=[b(0, high=1_080)], placed_known=False)
    assert (c.verdict, c.action, c.price) == ("behind", "reprice", 1_079)


def test_patience_applies_when_the_cost_is_unknown():
    market = [b(0, high=1_080)]
    assert sell(placed_at=NOW - 600, buckets=market).verdict == "hold"
    assert (sell(buckets=market).verdict, sell(buckets=market).price) == ("behind", 1_079)


def test_the_loss_cut_is_off_by_default_and_only_the_hold_limit_cuts():
    deep = two(700)  # N 699 loses 31% of a 1,000 cost
    off = sell(buckets=deep, unit_cost=1_000, params=Params())
    assert (off.verdict, off.action, off.price) == ("hold", "reprice", 1_020)
    assert any("(the loss cut is off)" in r for r in off.reasons)
    aged = sell(buckets=deep, unit_cost=1_000, params=Params(), held_since=NOW - 48 * H)
    assert (aged.verdict, aged.price) == ("cut", 699)
    assert held(buckets=deep, params=Params()).verdict == "hold"
    pos = advise_position(
        qty=5,
        avg_cost=1_000,
        held_since=NOW - H,
        now=NOW,
        buckets=[b(5, high=700), b(0, high=700)],
        params=Params(),
        exempt=False,
    )
    assert (pos.verdict, pos.suggested_ask) == ("hold", 1_020)


def test_break_even_without_tax_tax_exempt_and_under_50_gp():
    # Exempt: break-even is the cost itself, so 1,000 is a plain lower and 999 is a hold.
    assert sell(buckets=[b(0, high=1_001)], unit_cost=1_000, exempt=True).verdict == "behind"
    h = sell(buckets=[b(0, high=1_000)], unit_cost=1_000, exempt=True)
    assert (h.verdict, h.price, h.break_even) == ("hold", 1_000, 1_000)
    # Under 50 gp the 2% tax floors to 0: cost 40 breaks even at 40.
    cheap = sell(price=45, buckets=[b(0, high=40)], unit_cost=40)
    assert (cheap.verdict, cheap.price, cheap.break_even) == ("hold", 40, 40)  # 39: 2.5% loss
    cut = sell(price=45, buckets=[b(0, high=39)], unit_cost=40)
    assert (cut.verdict, cut.price, cut.unit_profit) == ("cut", 38, -2)  # 2 of 40 is 5.0%


def test_no_trades_then_a_bid_is_dead_after_15_min_and_a_sell_after_30_without_a_fill():
    quiet = offer(buckets=[b(30, high=1_100)])  # instant-buys only: nothing fills a bid
    assert (quiet.verdict, quiet.action) == ("no_trades", None)
    assert quiet.reasons == ("No instant-sells for this item in 30 min.",)
    dead = offer(placed_at=NOW - 900, buckets=[])
    assert (dead.verdict, dead.action, dead.idle_s) == ("dead", "cancel", 900)
    assert "No fill in 15 min." in dead.reasons[0]
    assert offer(placed_at=NOW - 899).verdict == "no_trades"
    # A fill restarts the clock.
    assert offer(placed_at=NOW - 7_200, last_fill_at=NOW - 899, filled=5).verdict == "no_trades"
    assert offer(placed_at=NOW - 7_200, last_fill_at=NOW - 900, filled=5).verdict == "dead"
    # Sells keep 30 min.
    assert sell(placed_at=NOW - 1_799).verdict == "no_trades"
    assert sell(placed_at=NOW - 7_200, last_fill_at=NOW - 1_799, filled=1).verdict == "no_trades"
    assert sell(placed_at=NOW - 1_800).verdict == "dead"
    # Trades at the price 20 min ago and none since: quiet, not behind.
    stale_hit = offer(buckets=[b(20, low=1_000)])
    assert stale_hit.verdict == "no_trades" and "15 min" in stale_hit.reasons[0]


def test_a_stalled_bid_with_something_better_to_do_is_not_called_dead():
    # Behind with a profitable raise: raise, however long it has gone unfilled.
    c = offer(placed_at=NOW - 7_200, buckets=[b(0, low=1_020, high=1_200)])
    assert (c.verdict, c.price) == ("behind", 1_021)
    # Reached by sellers in the last 15 min: in the queue, keep.
    assert offer(placed_at=NOW - 3_600, buckets=[b(0, low=1_000)]).verdict == "at_market"
    # A raise that leaves no margin stays the no-margin cancel, with its reason.
    assert offer(placed_at=NOW - 3_600, buckets=[b(0, low=1_076, high=1_100)]).verdict == (
        "no_margin"
    )


def test_stale_prices_and_missing_prices_give_no_advice():
    stale = offer(stale=True, buckets=[b(0, low=1_020)])
    assert (stale.verdict, stale.action, stale.price) == ("stale", None, None)
    zero = offer(price=0, buckets=[b(0, low=1_020)])
    assert (zero.verdict, zero.action) == ("no_price", None)


# --- finished slots --------------------------------------------------------------------------


def test_finished_buy_collects_and_lists_at_the_market():
    c = offer(state="BOUGHT", qty=10, filled=10, spent=9_900, unit_cost=990, buckets=two(1_100))
    assert (c.verdict, c.action, c.price, c.qty) == ("buy_complete", "list", 1_099, 10)
    assert (c.collect_qty, c.collect_gp) == (10, 100)  # reserved 10,000, spent 9,900
    assert c.unit_profit == 1_078 - 990 and c.total_gp == 880 and c.break_even == 1_010
    cancelled = offer(state="CANCELLED_BUY", qty=10, filled=0, spent=0)
    assert (cancelled.verdict, cancelled.action, cancelled.collect_gp) == (
        "buy_complete",
        "collect",
        10_000,
    )
    unpriced = offer(state="BOUGHT", qty=10, filled=10, spent=9_900, unit_cost=990)
    assert (unpriced.action, unpriced.price) == ("collect", None)
    stale = offer(
        state="BOUGHT",
        qty=10,
        filled=10,
        spent=9_900,
        unit_cost=990,
        stale=True,
        buckets=two(1_100),
    )
    assert (stale.action, stale.collect_qty) == ("collect", 10)


def test_finished_sell_collects_proceeds_after_tax():
    c = sell(state="SOLD", qty=10, filled=10, spent=12_050)  # avg 1,205: 24 gp tax each
    assert (c.verdict, c.action, c.collect_gp, c.collect_qty) == (
        "sell_complete",
        "collect",
        11_809,  # prices above the sell limit can cross one extra tax step
        0,
    )
    part = sell(state="CANCELLED_SELL", qty=10, filled=4, spent=4_800)
    assert (part.collect_gp, part.collect_qty) == (4_800 - 96, 6)


def test_an_offer_filled_to_its_total_is_finished_whatever_state_bridge_still_reports():
    # Seen live: "132 / 132 ... Filling, Keep" on a slot GE Bridge still called SELLING.
    s = sell(qty=132, filled=132, spent=145_200, last_fill_at=NOW - 60, buckets=[b(0, high=1_100)])
    assert (s.verdict, s.action, s.collect_qty) == ("sell_complete", "collect", 0)
    assert s.collect_gp == 145_200 - 22 * 132  # avg 1,100: 22 gp tax each
    c = offer(qty=10, filled=10, spent=9_900, unit_cost=990, buckets=two(1_100))
    assert (c.verdict, c.action, c.price, c.collect_qty) == ("buy_complete", "list", 1_099, 10)
    # One unit short is still an active offer.
    assert sell(qty=132, filled=131, last_fill_at=NOW - 60).verdict == "filling"
    assert offer(qty=10, filled=9, last_fill_at=NOW - 60).verdict == "filling"


# --- held items ------------------------------------------------------------------------------


def held(**kw):
    base = dict(
        qty=50,
        unit_cost=1_000,
        now=NOW,
        buckets=two(1_100),
        stale=False,
        exempt=False,
        held_since=None,
        params=P,
    )
    return held_call(**(base | kw))


def test_held_items_list_at_the_market_down_to_break_even_then_hold_there():
    c = held()
    assert (c.verdict, c.action, c.price, c.qty) == ("list", "list", 1_099, 50)
    assert (c.unit_profit, c.total_gp, c.break_even) == (78, 3_900, 1_020)
    exact = held(buckets=two(1_021))
    assert (exact.verdict, exact.price, exact.unit_profit) == ("list", 1_020, 0)
    hold = held(buckets=two(1_001))  # the market's 1,000 would lose 2%
    assert (hold.verdict, hold.action, hold.price, hold.qty) == ("hold", "list", 1_020, 50)
    assert (hold.unit_profit, hold.total_gp, hold.note) == (0, 0, COMEBACK)
    assert any("The 15-min price is 1,000" in r for r in hold.reasons)
    assert (c.basis, hold.basis) == ("market", "break_even")
    unknown = held(unit_cost=None, buckets=two(1_001))
    assert (unknown.verdict, unknown.price, unknown.unit_profit, unknown.break_even) == (
        "list",
        999,  # the 15-min price 1,000, off the multiple of 50
        None,
        None,
    )


def test_held_items_are_cut_at_the_loss_threshold_or_the_hold_limit():
    cut = held(buckets=two(970))  # 969 nets 950: exactly 5.0% of 1,000
    assert (cut.verdict, cut.action, cut.price, cut.unit_profit, cut.total_gp) == (
        "cut",
        "list",
        969,
        -50,
        -2_500,
    )
    assert any("listing at 969 loses 2,500 gp" in r for r in cut.reasons) and cut.basis == "market"
    assert held(buckets=two(971)).verdict == "hold"
    old = held(buckets=two(1_001), held_since=NOW - 48 * H)
    assert (old.verdict, old.price, old.total_gp) == ("cut", 999, -1_000)  # 999 nets as 1,000
    assert held(buckets=two(1_001), held_since=NOW - 48 * H + 1).verdict == "hold"


def test_held_stock_lists_at_the_higher_of_the_planned_ask_and_the_15_min_price():
    # Planned to sell at 1,150; buyers at 1,100 now: hold out for the plan.
    planned = held(quoted_ask=1_150)
    # A plan recorded on a multiple of 50 lists 1 gp under it, for the same net.
    assert (planned.verdict, planned.price, planned.basis) == ("list", 1_149, "planned")
    assert planned.unit_profit == net_proceeds(1_150) - 1_000
    assert any("planned to sell at 1,150" in r for r in planned.reasons)
    assert planned.reasons[-1] == "1,149 nets the same as 1,150."
    # The market has moved above the plan: take the 15-min price.
    above = held(quoted_ask=1_050)
    assert (above.price, above.basis) == (1_099, "market")
    tie = held(quoted_ask=1_099)
    assert (tie.price, tie.basis) == (1_099, "planned")  # the plan's own number on a tie
    # A plan under break-even (bought above the planned bid) still lists at break-even at least.
    floor = held(quoted_ask=1_010, buckets=two(1_001))
    assert (floor.verdict, floor.price, floor.basis) == ("hold", 1_020, "break_even")
    # No 15-min price: the plan alone sets it; neither: no list price.
    thin = held(quoted_ask=1_150, buckets=[b(0, high=1_100)])
    assert (thin.verdict, thin.price, thin.basis) == ("list", 1_149, "planned")
    assert held(buckets=[b(0, high=1_100)]).verdict == "no_trades"
    # The cut still sells at the market, plan or not.
    cut = held(quoted_ask=1_150, buckets=two(970))
    assert (cut.verdict, cut.price, cut.basis) == ("cut", 969, "market")


def test_the_15_min_price_is_the_median_of_the_buckets_not_the_newest_print():
    # Buyers 1,200 then 1,000 then 1,100 in the last 15 min: the median 1,100 sets 1,099.
    c = held(buckets=[b(10, high=1_200), b(5, high=1_000), b(0, high=1_100)], unit_cost=None)
    assert (c.price, c.basis) == (1_099, "market")
    # One bucket in 15 min is not enough, however fresh.
    assert held(buckets=[b(20, high=1_200), b(0, high=1_100)]).verdict == "no_trades"


def test_a_finished_buy_lists_at_the_ask_it_was_planned_at():
    c = offer(
        state="BOUGHT", qty=10, filled=10, spent=9_900, unit_cost=990, buckets=two(1_100),
        quoted_ask=1_150,
    )  # fmt: skip
    assert (c.verdict, c.action, c.price, c.basis) == ("buy_complete", "list", 1_149, "planned")
    plain = offer(state="BOUGHT", qty=10, filled=10, spent=9_900, unit_cost=990, buckets=two(1_100))
    assert (plain.price, plain.basis) == (1_099, "market")


def test_held_rule_matches_the_positions_page_on_the_same_market():
    """Your items (advise_position) and the slot board use one cut definition: with both anchors
    on the same price, they agree on sell / hold / cut and on the price."""
    for high, age_h in [(1_100, 1), (1_021, 1), (1_001, 1), (971, 1), (970, 1), (1_001, 48)]:
        buckets = [b(5, high=high), b(0, high=high)]
        mine = held(buckets=buckets, held_since=NOW - age_h * H, qty=5)
        theirs = advise_position(
            qty=5,
            avg_cost=1_000,
            held_since=NOW - age_h * H,
            now=NOW,
            buckets=buckets,
            params=P,
            exempt=False,
        )
        assert ({"sell": "list"}.get(theirs.verdict, theirs.verdict), theirs.suggested_ask) == (
            mine.verdict,
            mine.price,
        )


def test_a_finished_buy_under_break_even_holds_or_is_cut_on_the_loss_alone():
    hold = offer(
        state="BOUGHT", qty=10, filled=10, spent=10_000, unit_cost=1_000, buckets=two(1_001)
    )
    assert (hold.verdict, hold.action, hold.price, hold.note) == (
        "buy_complete",
        "list",
        1_020,
        COMEBACK,
    )
    cut = offer(state="BOUGHT", qty=10, filled=10, spent=10_000, unit_cost=1_000, buckets=two(950))
    assert (cut.action, cut.price, cut.total_gp) == ("list", 949, (net_proceeds(949) - 1_000) * 10)
    assert cut.note.startswith("cut at")


def test_held_items_without_trades_or_with_stale_prices_keep_break_even():
    assert (held(buckets=[]).verdict, held(buckets=[]).break_even) == ("no_trades", 1_020)
    stale = held(stale=True)
    assert (stale.verdict, stale.price, stale.break_even) == ("stale", None, 1_020)


def test_tax_cap_region():
    cost = 300_000_000
    c = held(unit_cost=cost, qty=1, buckets=two(306_000_000))
    assert c.price == 305_999_999 and c.unit_profit == 305_999_999 - 5_000_000 - cost
    assert c.break_even == cost + 5_000_000


def test_the_engine_never_reads_the_clock(monkeypatch):
    def boom():
        raise AssertionError("engine read the clock")

    monkeypatch.setattr(time, "time", boom)
    offer(buckets=[b(0, low=1_010, high=1_100)])
    sell(buckets=[b(0, high=1_001)], unit_cost=1_000, held_since=NOW - 60 * H)
    held(buckets=two(1_001), held_since=NOW - H)


def test_collected_cash_from_two_sells_straddling_the_tax_step():
    sale = sell(state="SOLD", price=48, qty=2, filled=2, spent=98, collected_gp=48)
    assert sale.collect_gp == 49  # 48 + (50 - 1 tax) - 48 already collected
    assert sale.collect_minimum
    exact = sell(state="SOLD", price=49, qty=2, filled=2, spent=98)
    assert exact.collect_gp == 98 and not exact.collect_minimum


def test_aggregate_sell_tax_bounds_match_exhaustive_three_unit_splits():
    from collections import defaultdict
    from itertools import combinations_with_replacement

    from ge_advisor.engine.tax import TAX_CAP, tax
    from ge_advisor.engine.verdict import _sale_tax_bounds

    for limit in (1, 48, 49, 50, TAX_CAP * 50 - 3, TAX_CAP * 50):
        # All feasible splits of this surplus across three prices at or above their limit.
        taxes = defaultdict(set)
        for extra in combinations_with_replacement(range(13), 3):
            if sum(extra) <= 12:
                taxes[sum(extra)].add(sum(tax(limit + x) for x in extra))
        for extra, outcomes in taxes.items():
            assert _sale_tax_bounds(limit, 3, 3 * limit + extra, False) == (
                min(outcomes),
                max(outcomes),
            )
