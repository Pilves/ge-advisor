"""The status strip's empty-slot line (R18 §9 C): slots left empty 10+ minutes while logged in."""

import trade_fixture as web
from test_ge_events import offer_event

from ge_advisor.engine import idle_slots

NOW = web.NOW
MIN = 60


def test_a_slot_is_empty_from_its_clear_and_only_while_logged_in():
    events = [
        (NOW - 3600, "start", None),
        (NOW - 3599, "baseline", 0),  # slot 0 had an offer at start; slot 1 was empty
        (NOW - 1800, "cleared", 0),
        (NOW - 1700, "placed", 2),
        (NOW - 1200, "logout", None),
        (NOW - 900, "login", None),
    ]
    got = idle_slots.empty_for(events, [0, 1, 3], NOW)
    # Emptied before the logout: the clock restarts at the login, 15 min ago.
    assert got == {0: 900, 1: 900, 3: 900}
    # A slot the log shows occupied (the log lags the snapshot) has no known empty time.
    assert idle_slots.empty_for(events, [2], NOW) == {}
    # Logged out: nothing counts.
    assert idle_slots.empty_for(events + [(NOW - 60, "logout", None)], [0], NOW) == {}
    # Cleared after the login: empty since the clear.
    assert idle_slots.empty_for(events + [(NOW - 700, "cleared", 2)], [2], NOW) == {2: 700}
    # A plugin start counts as a login; without one or a login there is no clock.
    assert idle_slots.empty_for([(NOW - 650, "start", None)], [5], NOW) == {5: 650}
    assert idle_slots.empty_for([(NOW - 650, "cleared", 5)], [5], NOW) == {}


def test_the_line_needs_ten_minutes_a_buy_slot_and_coins_for_a_pick():
    empty = {0: 900, 1: 600, 2: 599, 3: 3000}
    line = idle_slots.idle_line(empty, buy_slots=8, cash=21_000_000, cheapest=5_000_000)
    # Three slots at 10+ min; the most recently emptied of them has been empty 10 min.
    assert line == idle_slots.IdleLine(slots=3, empty_s=600, cash=21_000_000)
    # Only as many as Buy now plans for: the others are kept for listing held stock.
    assert idle_slots.idle_line(empty, 1, 21_000_000, 5_000_000) == idle_slots.IdleLine(
        1, 3000, 21_000_000
    )
    assert idle_slots.idle_line(empty, 0, 21_000_000, 5_000_000) is None
    assert idle_slots.idle_line({0: 599}, 8, 21_000_000, 5_000_000) is None
    # The coins must cover the cheapest pick, and there must be a pick.
    assert idle_slots.idle_line(empty, 8, 5_000_000, 5_000_000) is not None
    assert idle_slots.idle_line(empty, 8, 4_999_999, 5_000_000) is None
    assert idle_slots.idle_line(empty, 8, 21_000_000, None) is None


def _offer(kind, t, slot):
    return offer_event(kind, 0, slot, "buy", web.WHIP, 1_000, 10, 0, 0, t=t * 1000)
