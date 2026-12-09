"""The status strip's empty-slot line (R18 §9 C): slots left empty 10+ minutes while logged in."""

from contextlib import closing

import pytest
import test_web_trade_log as web
from fastapi.testclient import TestClient
from test_ge_events import batch, offer_event

from ge_advisor import db, ge_bridge, ge_events, screener
from ge_advisor.engine import idle_slots
from ge_advisor.web.app import create_app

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


@pytest.fixture
def page(tmp_path_factory, monkeypatch):
    """The strip with 6 offers open, slots 6 and 7 cleared `minutes` ago, logged in for an hour,
    one Buy now pick at 4M and fresh prices; `kw` overrides the snapshot."""
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((NOW - 400,), []))
    pick = web.cand(bid=1_000_000, qty=4)
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: ([pick], web.meta()))

    def get(minutes=12, logged_in=True, slots=6, at=NOW - 30, cash=21_000_000, path="/flip"):
        cfg = web.make_cfg(tmp_path_factory.mktemp("idle") / "idle.db")
        events = [{"t": (NOW - 3600) * 1000, "type": "login"}]
        events.extend(_offer("placed", NOW - 3500 + s, s) for s in range(8))
        for s in range(slots, 8):
            events.append(_offer("cancelled", NOW - minutes * MIN - 1, s))
            events.append(_offer("cleared", NOW - minutes * MIN, s))
        with closing(db.account_connection(cfg)) as conn:
            assert ge_events.save(conn, batch(events, read_at=NOW * 1000), NOW)["dropped"] == 0
            snap = web.bridge_snapshot(
                at,
                {s: ("BUYING", web.WHIP, 1_000, 10, 0, 0) for s in range(slots)},
                inventory=[],
                logged_in=logged_in,
            )
            snap["inventory_cash"] = cash
            ge_bridge.save(conn, snap, at)
        with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(NOW))) as client:
            return client.get(path).text

    return get


def test_the_strip_says_when_slots_sit_empty_with_coins_on_hand(page):
    text = page()
    assert 'id="idle-slots"' in text and "2 slots empty 12 m" in text and "21.0M" in text
    assert 'href="#buy"' in text.split('id="idle-slots"', 1)[1].split(">", 1)[0]
    one = page(slots=7)
    assert "1 slot empty 12 m" in one
    # The strip refreshes alone too.
    assert "2 slots empty" in page(path="/flip/section/strip")


@pytest.mark.parametrize(
    "state",
    [
        {"minutes": 9},  # a short pause, as most of his are
        {"logged_in": False},
        {"at": NOW - 600},  # stale snapshot
        {"slots": 8},  # nothing empty
        {"cash": 3_999_999},  # the 4M pick is not covered
        {"path": "/flip?mode=night"},  # the checklist plans the slots itself
        {"path": "/flip?budget=30000000"},  # what-if budget: not the account
    ],
)
def test_no_empty_slot_line(page, state):
    assert 'id="idle-slots"' not in page(**state)


def test_no_line_on_stale_prices(page, monkeypatch):
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((NOW - 4000,), []))
    assert 'id="idle-slots"' not in page()
