"""The silent-log warning (r68 U4): stretches GE Bridge's log may have missed trades in, from a
login while a session was open (a missed logout) and from offers whose slot moved on unseen."""

from contextlib import closing
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient
from test_end_of_session import NOW as PAGE_NOW
from test_end_of_session import save, setup  # noqa: F401 (setup: a fixture)
from test_ge_events import ITEM, NOW, OTHER, T0, batch, offer_event
from test_ge_events import conn as events_conn  # noqa: F401 (a fixture)

from ge_advisor import bridge_views, db, ge_events
from ge_advisor.web.app import create_app


def mark(kind, s):
    return {"t": T0 + s * 1000, "type": kind}


def test_a_missed_logout_quiet_five_minutes_or_more_is_a_gap(events_conn):  # noqa: F811
    events = [
        mark("login", 0),
        offer_event("placed", 10, 2, "buy", ITEM, 976, 100, 0, 0),
        mark("login", 10 + 299),  # quiet 4 min 59 s: a restart, not a gap
        offer_event("fill", 400, 2, "buy", ITEM, 976, 100, 10, 9_760, qty=10, gp=9_760),
        mark("login", 400 + 300),  # quiet 5 min after a session that never logged out
        mark("logout", 720),
        mark("login", 900),  # after a logout: an ordinary login
    ]
    ge_events.save(events_conn, batch(events), NOW + 900)
    gaps = bridge_views.log_gaps(events_conn, NOW + 900)
    start = (T0 + 400_000) // 1000
    assert gaps == [{"start": start, "end": start + 300, "missed": False}]
    # Gaps ending over a day ago are not reported; neither are those after the clock.
    assert bridge_views.log_gaps(events_conn, NOW + 900 + bridge_views.GAP_WINDOW_S + 400) == []
    assert bridge_views.log_gaps(events_conn, start + 299) == []


def test_a_slot_that_moved_on_unseen_is_a_gap_of_missed_trades(events_conn):  # noqa: F811
    events = [
        mark("login", 0),
        offer_event("placed", 10, 2, "buy", ITEM, 976, 100, 0, 0),
        offer_event("fill", 20, 2, "buy", ITEM, 976, 100, 10, 9_760, qty=10, gp=9_760),
        # The same slot holds another offer, its leaving never logged.
        offer_event("placed", 500, 2, "sell", OTHER, 2_000, 5, 0, 0),
        mark("login", 800),  # then a missed logout, quiet 5 min: the stretches merge
    ]
    ge_events.save(events_conn, batch(events), NOW + 900)
    first = (T0 + 20_000) // 1000
    assert tuple(
        events_conn.execute(
            "SELECT unobserved, cleared_ts FROM event_offers WHERE item_id = ?", (ITEM,)
        ).fetchone()
    ) == (1, (T0 + 500_000) // 1000)
    assert bridge_views.log_gaps(events_conn, NOW + 900) == [
        {"start": first, "end": (T0 + 800_000) // 1000, "missed": True}
    ]


def test_a_change_seen_at_the_next_login_dates_from_the_log_going_quiet(events_conn):  # noqa: F811
    events = [
        mark("login", 0),
        offer_event("placed", 10, 2, "buy", ITEM, 976, 100, 0, 0),
        mark("logout", 100),
        mark("login", 5_000),
        # At login the slot holds an offer the log never saw placed.
        offer_event("baseline", 5_000, 2, "sell", OTHER, 2_000, 5, 0, 0),
    ]
    ge_events.save(events_conn, batch(events), NOW + 5_000)
    at = (T0 + 5_000_000) // 1000
    assert bridge_views.log_gaps(events_conn, NOW + 5_000) == [
        {"start": (T0 + 100_000) // 1000, "end": at, "missed": True}
    ]


def test_the_window_is_the_last_day_exactly(events_conn):  # noqa: F811
    events = [mark("login", 0), mark("login", 600)]
    ge_events.save(events_conn, batch(events), NOW + 600)
    end = (T0 + 600_000) // 1000
    gap = [{"start": end - 600, "end": end, "missed": False}]
    assert bridge_views.log_gaps(events_conn, end + bridge_views.GAP_WINDOW_S) == gap
    assert bridge_views.log_gaps(events_conn, end + bridge_views.GAP_WINDOW_S + 1) == []


def test_sell_and_offers_says_so_from_the_stored_log(setup):  # noqa: F811
    cfg, _ = setup
    save(cfg, {})
    first = (PAGE_NOW - 3_600) * 1000
    events = [{"t": first, "type": "login"}, {"t": first + 900_000, "type": "login"}]
    with closing(db.account_connection(cfg)) as conn:
        ge_events.save(conn, batch(events), PAGE_NOW)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: PAGE_NOW)) as client:
        page = client.get("/flip/section/sell").text
    zone = ZoneInfo(cfg.display_tz)
    start, end = (datetime.fromtimestamp(t / 1000, zone).strftime("%a %H:%M")
                  for t in (first, first + 900_000))  # fmt: skip
    assert (
        f'<p class="empty small" id="log-gaps">GE Bridge stopped without a logout between {start} '
        f"and {end}: trades then may be missing.</p>"
    ) in page


def test_sell_and_offers_says_so_plainly(setup, monkeypatch):  # noqa: F811
    cfg, _ = setup
    save(cfg, {})
    gaps = [
        {"start": PAGE_NOW - 7_200, "end": PAGE_NOW - 3_600, "missed": True},
        {"start": PAGE_NOW - 20_000, "end": PAGE_NOW - 19_000, "missed": False},
    ]
    monkeypatch.setattr(bridge_views, "log_gaps", lambda conn, now: gaps)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: PAGE_NOW)) as client:
        page = client.get("/flip/section/sell").text
    assert '<p class="empty small" id="log-gaps">GE Bridge missed some trades between ' in page
    assert "(1 more in the last day)." in page
    gaps[:] = gaps[1:]
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: PAGE_NOW)) as client:
        page = client.get("/flip/section/sell").text
    assert "GE Bridge stopped without a logout between " in page
    assert ": trades then may be missing." in page
    gaps.clear()
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: PAGE_NOW)) as client:
        assert 'id="log-gaps"' not in client.get("/flip/section/sell").text
