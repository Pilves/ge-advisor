"""Start of day's pure rules (engine/start_of_day.py): the night in the login/logout record, when
the morning is due, leave or cancel a bid left from last night, and what the night did."""

from ge_advisor.engine import start_of_day as sod
from ge_advisor.engine.tax import tax

H = 3600


def test_the_night_is_the_latest_logged_out_stretch_of_at_least_four_hours():
    gap = sod.NIGHT_GAP_S
    breaks = [(1_000, "logout"), (1_000 + 1_800, "login"), (9_000, "logout"), (9_600, "login")]
    assert sod.last_night(breaks, 20_000) is None  # breaks within a day are not a night
    night = [(10_000, "logout"), (10_000 + gap, "login")]
    assert sod.last_night(breaks + night, 50_000) == sod.Night(10_000, 10_000 + gap)
    assert sod.last_night([(10_000, "logout"), (10_000 + gap - 1, "login")], 50_000) is None
    # Still logged out: a night once long enough; the first of repeated logouts starts it.
    out = [(30_000, "logout"), (31_000, "logout")]
    assert sod.last_night(night + out, 30_000 + gap - 1) == sod.Night(10_000, 10_000 + gap)
    assert sod.last_night(night + out, 30_000 + gap) == sod.Night(30_000, None)
    # A later short break does not replace the night; events after `now` are not seen.
    later = night + [(40_000, "logout"), (40_100, "login")]
    assert sod.last_night(later, 50_000) == sod.Night(10_000, 10_000 + gap)
    assert sod.last_night(night, 10_000 + gap - 1) is None
    assert sod.last_night([(5, "login")], 50_000) is None


def test_the_morning_is_due_while_the_night_left_something_to_act_on():
    night = sod.Night(0, 5 * H)
    assert sod.due(night, left=2, picks_shown=False, placed_since=True)
    assert sod.due(night, left=0, picks_shown=True, placed_since=False)  # picks not placed: once
    assert not sod.due(night, left=0, picks_shown=True, placed_since=True)
    assert not sod.due(night, left=0, picks_shown=False, placed_since=False)
    assert not sod.due(None, left=3, picks_shown=True, placed_since=False)


def test_a_pick_is_left_while_its_buy_window_runs_then_cancelled_and_a_day_bid_is_cancelled():
    keep = sod.open_bid_call(1_000, 100, 30_000, window_end=500, now=499)
    assert keep == sod.BidCall("leave", "buy window open", 70_000, 500)
    assert sod.open_bid_call(1_000, 100, 30_000, 500, 500) == sod.BidCall(
        "cancel", "window over", 70_000, None
    )
    assert sod.open_bid_call(1_000, 100, 0, None, 0) == sod.BidCall(
        "cancel", "day bid", 100_000, None
    )


def test_what_the_night_did_marks_bought_stock_after_tax_and_counts_idle_gp_and_day_bids():
    bid = dict(pick=True, list_price=None, exempt=0)
    bids = [
        bid | dict(price=1_000, qty=100, done=40, spent=39_000, unspent=61_000, list_price=1_100),
        bid | dict(price=500, qty=10, done=10, spent=5_000, unspent=0),
        # A day bid that filled 20 before the logout and nothing since: not the night's fills.
        bid | dict(price=2_000, qty=50, done=0, spent=0, unspent=60_000, pick=False),
    ]
    r = sod.night_result(bids, picks_shown=True)
    assert (r.bids, r.picks, r.filled, r.units, r.paid) == (3, 2, 2, 50, 44_000)
    assert r.worth == 40 * (1_100 - tax(1_100)) and r.priced_paid == 39_000
    assert r.unpriced == 10
    assert r.idle == 61_000 + 0 + 60_000
    assert (r.day_bids, r.day_gp) == (1, 100_000)
    assert sod.night_result([], picks_shown=False).bids == 0
