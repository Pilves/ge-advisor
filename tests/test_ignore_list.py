"""The ignore list: stored per account in its settings, left out of every buy screen before
ranking (so the next candidate takes the slot and cash), and never touching what is already held
or open. With an empty list the screens are called exactly as before."""

from contextlib import closing

import pytest
import test_web_trade_log as web
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import conversion_alerts, db, ge_bridge, ignore_list, screener, settings
from ge_advisor.engine import overnight_signals
from ge_advisor.engine.conversions import Leg
from ge_advisor.engine.model import Context
from ge_advisor.web.app import create_app

WHIP, TBOW, BOND = web.WHIP, web.TBOW, web.BOND


@pytest.fixture
def cfg(tmp_path):
    return web.make_cfg(tmp_path / "ge.db")


@pytest.fixture
def conn(cfg):
    with closing(seed_connection(cfg)) as c:
        yield c


def seed_item(conn, item_id, low, high, vol=400):
    """A steady two-sided item, as web.seed_market seeds the whip."""
    for ts in range(web.T - 2 * 3600, web.T, web.M5):
        db.upsert_buckets(conn, "5m", ts, [(item_id, high, vol, low, vol)])
        db.record_fetch(conn, "5m", ts, ts + 20, 200, 1500)
    for ts in range(web.T - 7 * 86400, web.T, 3600):
        db.upsert_buckets(conn, "1h", ts, [(item_id, high, vol * 12, low, vol * 12)])
        db.record_fetch(conn, "1h", ts, ts + 40, 200, 3000)
    db.upsert_latest(conn, [(item_id, int(high), web.T - 30, int(low), web.T - 20)], web.T)


@pytest.fixture
def two(tmp_path):
    """Two items the real screen passes; with one slot it plans the whip and not the bow."""
    cfg = web.make_cfg(tmp_path / "market.db")
    conn = seed_connection(cfg)
    seed_item(conn, WHIP, 1000.0, 1100.0)
    seed_item(conn, TBOW, 2000.0, 2150.0)
    yield cfg, conn
    conn.close()


def test_the_screen_gives_an_ignored_items_slot_to_the_next_candidate(two):
    cfg, conn = two
    params = settings.load_params()
    ctx = Context(now=web.NOW, bankroll=1_000_000, liquid=1_000_000, display_tz="UTC", slots=1)

    def screen(ignored=frozenset()):
        cands, meta = screener.run_screen(conn, web.NOW, cfg, params, ctx, ignored=ignored)
        return (
            {c.item_id: c.selected for c in cands},
            {f["item_id"] for f in meta["volume_flips"]},
            meta["considered"],
        )

    assert screen() == ({WHIP: True, TBOW: False}, {WHIP, TBOW}, 2)
    # Same inputs but a different list must not reuse the cached screen.
    assert screen(frozenset({WHIP})) == ({TBOW: True}, {TBOW}, 1)
    assert screen(frozenset({TBOW})) == ({WHIP: True}, {WHIP}, 1)
    assert screen() == ({WHIP: True, TBOW: False}, {WHIP, TBOW}, 2)


def test_an_ignored_item_already_held_is_still_tracked_and_sold(two):
    cfg, conn = two
    ignore_list.add(conn, WHIP, web.NOW)
    ge_bridge.save(
        conn,
        web.bridge_snapshot(
            web.NOW - 30, {0: ("SELLING", WHIP, 1_099, 10, 0, 0)}, inventory=[(WHIP, 25)]
        ),
        web.NOW - 30,
    )
    with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(web.NOW))) as client:
        sell = client.get("/flip/section/sell").text
        buy = client.get("/flip/section/buy").text
    # Held and listed: both rows stay, with their calls, as without the list.
    assert "Abyssal whip" in web.row(sell, "held", WHIP)
    assert "Abyssal whip" in web.row(sell, "slot", 0)
    assert web.row(buy, "plan", TBOW)


def test_overnight_and_the_eight_hour_plan_screen_without_ignored_items(tmp_path, monkeypatch):
    cfg = web.make_cfg(tmp_path / "market.db")
    calls = []

    def run_screen(conn, now, cfg_, params, ctx, mode="session", **kw):
        calls.append((mode, kw))
        return [], web.meta() | {"plan_slots": 8}

    monkeypatch.setattr(screener, "run_screen", run_screen)
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((web.NOW - 300,), []))
    with closing(seed_connection(cfg)) as conn:
        web.bridge(conn, (web.NOW - 30, {}))
        ignore_list.add(conn, TBOW, web.NOW)
    with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(web.NOW))) as client:
        for url in (
            "/flip/section/buy",
            "/flip/section/overnight",
            f"/flip/section/night?mode=night&started={web.NOW}",
            "/flip/section/morning?mode=morning",
        ):
            assert client.get(url).status_code == 200, url
    assert {mode for mode, _ in calls} == {"session", "overnight"}
    assert all(kw == {"ignored": frozenset({TBOW})} for _, kw in calls)


def test_day_lows_and_overnight_dips_leave_out_ignored_items(tmp_path, monkeypatch):
    cfg = web.make_cfg(tmp_path / "market.db")
    dip = overnight_signals.Dip(960, 1039, -0.04, 11, 9, at_ask_units=5000)
    found = [
        {"item_id": i, "name": f"Item {i}", "dip": dip, "buy_limit": 1000, "limit_used": 0,
         "buy_limit_group": None}
        for i in (7, 11)
    ]  # fmt: skip
    monkeypatch.setattr(screener, "dip_rows", lambda *a, **kw: found)
    monkeypatch.setattr(
        screener, "run_screen", lambda *a, **kw: ([], web.meta() | {"plan_slots": 8})
    )
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((web.NOW - 300,), []))
    with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(web.NOW))) as client:
        daylow = client.get("/flip/section/daylow?budget=30000000").text
        assert web.row(daylow, "daylow", 7) and web.row(daylow, "daylow", 11)
        with closing(seed_connection(cfg)) as conn:
            ignore_list.add(conn, 7, web.NOW)
        daylow = client.get("/flip/section/daylow?budget=30000000").text
        night = client.get("/flip/section/overnight?budget=30000000").text
    assert web.row(daylow, "daylow", 7) is None and web.row(daylow, "daylow", 11)
    assert "<b>1</b> item" in daylow
    assert "Item 7" not in night and "Item 11" in night


def test_a_conversion_that_buys_an_ignored_item_is_not_shown(tmp_path, monkeypatch):
    cfg = web.make_cfg(tmp_path / "market.db")
    rows = [
        {"key": key, "name": key, "action": "Make", "requirements": "", "source": "",
         "buys": [(Leg(item, f"Input {item}", 1), 100, 10)], "sells": [], "coins_out": 5,
         "per_action": 4, "normal_action": 1, "per_hour": 4000, "normal_hour": 1000,
         "actions": 10, "bound": "coins", "profit": 40, "ts": web.T}
        for key, item in (("a", 501), ("b", 502))
    ]  # fmt: skip
    monkeypatch.setattr(conversion_alerts, "rows", lambda *a: rows)
    monkeypatch.setattr(
        screener, "run_screen", lambda *a, **kw: ([], web.meta() | {"plan_slots": 8})
    )
    monkeypatch.setattr(screener, "dip_rows", lambda *a, **kw: [])
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((web.NOW - 300,), []))
    with closing(seed_connection(cfg)) as conn:
        web.bridge(conn, (web.NOW - 30, {}))
        ignore_list.add(conn, 501, web.NOW)
    with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(web.NOW))) as client:
        buy = client.get("/flip/section/buy").text
    assert "Input 502" in buy and "Input 501" not in buy


def offer(conn, offer_id, item_id, placed_ts, *, done=0, side="buy", unobserved=0, opening=0):
    conn.execute(
        "INSERT INTO event_offers (offer_id, slot, side, item_id, price, total, placed_ts, "
        "first_ts, done, spent, done_before, spent_before, unobserved, opening) "
        "VALUES (?, 0, ?, ?, 100, 10, ?, ?, ?, ?, 0, 0, ?, ?)",
        (offer_id, side, item_id, placed_ts, placed_ts, done, done * 100, unobserved, opening),
    )


def test_store_and_the_facts_about_buy_offers_that_never_filled(cfg, conn):
    with closing(db.market_connection(cfg)) as market:
        db.upsert_items(market, [(7, "Seven", True, 10, None, None, 1)], web.H0)
    day = 86400
    old = web.NOW - 15 * day
    rows = [
        (WHIP, web.NOW - day, {}), (WHIP, web.NOW - 2 * day, {}), (WHIP, web.NOW - 3, {}),
        (TBOW, web.NOW - day, {}), (TBOW, web.NOW - day, {}), (TBOW, web.NOW - day, {"done": 1}),
        (BOND, web.NOW - day, {}), (BOND, web.NOW - day, {}), (BOND, old, {}),
        (7, web.NOW - day, {}), (7, web.NOW - day, {}), (7, web.NOW - day, {"unobserved": 1}),
    ]  # fmt: skip
    for n, (item, ts, kw) in enumerate(rows, 1):
        offer(conn, n, item, ts, **kw)
    offer(conn, 99, BOND, web.NOW - day, side="sell")
    conn.commit()
    # Three unfilled whip bids; the bow filled once; one bond bid is too old; one of item 7's
    # slots changed unseen, so its fills are not known.
    assert ignore_list.never_filled(conn, web.NOW) == [
        {"item_id": WHIP, "name": "Abyssal whip", "offers": 3}
    ]
    assert ignore_list.view(conn, web.NOW) == {
        "rows": [],
        "never_filled": [{"item_id": WHIP, "name": "Abyssal whip", "offers": 3}],
    }
    assert ignore_list.add(conn, TBOW, web.NOW - 10) and ignore_list.add(conn, WHIP, web.NOW)
    assert not ignore_list.add(conn, WHIP, web.NOW + 5)  # already ignored: keeps its time
    assert ignore_list.ids(conn) == {WHIP, TBOW}
    view = ignore_list.view(conn, web.NOW)
    assert [r["name"] for r in view["rows"]] == ["Abyssal whip", "Twisted bow"]  # newest first
    assert view["never_filled"] == []  # already ignored
    assert ignore_list.remove(conn, WHIP) and not ignore_list.remove(conn, WHIP)
    assert ignore_list.ids(conn) == {TBOW}


def test_an_empty_list_calls_the_screens_exactly_as_before(cfg, conn, monkeypatch):
    calls = []

    def run_screen(*args, **kw):
        calls.append(kw)
        return [], web.meta()

    monkeypatch.setattr(screener, "run_screen", run_screen)
    with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(web.NOW))) as client:
        client.get("/flip/section/buy")
    assert calls == [{}]
