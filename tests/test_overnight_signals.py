"""Overnight dips and held-stock calls (R8): the last closed hour against the item's prior day."""

import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier

import pytest
from store_fixture import seed_connection

from ge_advisor import db, screener
from ge_advisor.config import Config
from ge_advisor.engine import overnight_signals
from ge_advisor.engine.model import OVERNIGHT_DEFAULTS, Bucket
from ge_advisor.engine.tax import break_even_ask, net_proceeds
from ge_advisor.web import cockpit

H = 3600
DAY = 86400
NOW = 1795035900  # Wednesday 2026-11-18 21:05Z, 23:05 in Tallinn
T0 = NOW // H * H
LAST = T0 - H  # the last closed hour
KNOWN = frozenset(range(T0 - 15 * DAY, T0, H))
CFG = Config(db_path="unused")


def hours(low=1000.0, high=1040.0, vol=5000, days=15, at=None):
    """Steady hourly buckets; `at` maps an hour to (avg_low, avg_high)."""
    at = at or {}
    out = {}
    for ts in range(T0 - days * DAY, T0, H):
        lo, hi = at.get(ts, (low, high))
        out[ts] = Bucket(ts, hi, vol, lo, vol)
    return out


def with_dips(back_days, recovered=(), **kw):
    """Earlier dips at 950 (5% under) at 21Z on the given days back; the price comes back to
    1040 only after the ones in `recovered`, and otherwise stays at 1000 for the next day."""
    at = {LAST: (960.0, 1040.0)}  # now: 4% under the 1000 median
    for d in back_days:
        g = LAST - d * DAY
        at[g] = (950.0, 1040.0)
        if d not in recovered:
            for i in range(1, 25):
                at[g + i * H] = (1000.0, 1000.0)
    return hours(at=at, **kw)


def test_a_dip_with_a_record_of_coming_back_bids_at_the_low_and_sells_at_the_usual_ask():
    d = overnight_signals.dip(with_dips((3, 6, 9), recovered=(3, 6, 9)), KNOWN, T0)
    # Every hour of the last day had instant-buys at 1040, over the 1039 ask: 24 x 5000 units.
    # Last week's instant-sells sat at 1000: 4% over the low, nowhere near a slide.
    assert d == overnight_signals.Dip(
        bid=960, ask=1039, depth=pytest.approx(-0.04), dips=3, recovered=3, at_ask_units=120_000,
        depth_wk=pytest.approx(math.log(1000 / 960)), day_low=960, day_high=1040,
    )  # fmt: skip
    assert not d.far_under_week
    under = with_dips((3, 6, 9), recovered=(3, 6, 9))
    for ts in range(LAST - 5 * H, LAST + H, H):  # the last six hours' buyers paid under the ask
        under[ts] = Bucket(ts, 1030.0, 5000, under[ts].avg_low, 5000)
    assert overnight_signals.dip(under, KNOWN, T0).at_ask_units == 18 * 5000


def slid(week_low, prints=144):
    """A dip with its record 9-11 days back, after a week whose instant-sells sat at `week_low`
    in the lagged week [LAST - 168 h, LAST - 24 h), with sells in only `prints` of its hours. The
    hour after that week is still at `week_low`: the slide came 23 h ago, so it is not itself an
    earlier dip on the record (whose last day ends a day before the last closed hour)."""
    rows = with_dips((9, 10, 11), recovered=(9, 10, 11))
    for i, ts in enumerate(range(LAST - 168 * H, LAST - 24 * H, H)):
        low = week_low if i < prints else None
        rows[ts] = Bucket(ts, week_low + 60.0, 5000, low, 5000 if low else 0)
    g = LAST - 24 * H
    rows[g] = Bucket(g, week_low + 60.0, 5000, week_low, 5000)
    return rows


def test_a_dip_35_percent_or_more_under_last_weeks_level_is_flagged():
    # The last instant-sell is 960; 960 / 1477 is 35.0% under, 960 / 1476 is 34.96%.
    flagged = overnight_signals.dip(slid(1477.0), KNOWN, T0)
    assert flagged.far_under_week and flagged.under_week == pytest.approx(1 - 960 / 1477)
    assert (flagged.bid, flagged.ask, flagged.dips) == (960, 1039, 3)  # the dip is unchanged
    assert not overnight_signals.dip(slid(1476.0), KNOWN, T0).far_under_week
    # 48 hours with instant-sells are enough; 47 give no reading and no flag.
    assert overnight_signals.dip(slid(1477.0, prints=48), KNOWN, T0).far_under_week
    thin = overnight_signals.dip(slid(1477.0, prints=47), KNOWN, T0)
    assert thin.depth_wk is None and thin.under_week is None and not thin.far_under_week


def test_an_earlier_dip_counts_once_its_whole_next_day_has_closed():
    # A dip exactly a day before the last closed hour: its next 24 hours run to that hour, all
    # closed by the decision, so it is on the record (3 dips, all came back).
    d = overnight_signals.dip(with_dips((1, 3, 6), recovered=(1, 3, 6)), KNOWN, T0)
    assert d is not None and (d.dips, d.recovered) == (3, 3)
    # 23 hours back, its next day ends an hour after the decision: not yet on the record, so
    # only 2 dips and no row.
    rows = with_dips((3, 6), recovered=(3, 6))
    g = LAST - 23 * H
    rows[g] = Bucket(g, 1040.0, 5000, 950.0, 5000)
    assert overnight_signals.dip(rows, KNOWN, T0) is None


def test_last_weeks_window_runs_from_a_week_to_a_day_before_the_last_hour():
    # 48 prints from LAST - 168 h up. The hours just outside, LAST - 169 h (the steady 1000) and
    # LAST - 24 h (the slide's level), have instant-sells too, so a window one hour too wide or
    # shifted would still find 48 once the oldest print goes.
    rows = slid(1477.0, prints=48)
    assert overnight_signals.dip(rows, KNOWN, T0).far_under_week
    first = LAST - 168 * H
    assert rows[LAST - 169 * H].avg_low and rows[LAST - 24 * H].avg_low
    rows[first] = Bucket(first, rows[first].avg_high, 5000, None, 0)
    assert overnight_signals.dip(rows, KNOWN, T0).depth_wk is None


def test_a_dips_day_range_is_the_last_24_closed_hours():
    rows = with_dips((3, 6, 9), recovered=(3, 6, 9))
    rows[LAST - 23 * H] = Bucket(LAST - 23 * H, 1090.6, 5000, 955.4, 5000)  # oldest hour counted
    rows[LAST - 24 * H] = Bucket(LAST - 24 * H, 1200.0, 5000, 900.0, 5000)  # a day ago: not
    d = overnight_signals.dip(rows, KNOWN, T0)
    assert (d.day_low, d.day_high) == (955, 1091)  # floored like the bid, rounded like the ask
    # Unknown (unfetched or suspect) hours are not part of the range.
    assert overnight_signals.dip(rows, KNOWN - {LAST - 23 * H}, T0).day_high == 1040


def test_a_dip_position_is_shown_only_if_worth_a_slot_and_sellable():
    # 0.1% of a 40M bankroll is 40,000 gp at the sell target.
    assert overnight_signals.worth_showing(1000, 40, 5000, 40_000_000)
    assert not overnight_signals.worth_showing(1000, 39, 5000, 40_000_000)  # 39,000 gp: dust
    # A fifth of the last day's instant-buys at the ask must cover 80% of the quantity.
    assert overnight_signals.worth_showing(1000, 100, 4000, 40_000_000)
    assert not overnight_signals.worth_showing(1000, 100, 3999, 40_000_000)


def test_no_dip_under_three_percent_and_no_dip_without_enough_history():
    assert overnight_signals.dip(hours(at={LAST: (975.0, 1040.0)}), KNOWN, T0) is None
    two = with_dips((3, 6), recovered=(3, 6))
    assert overnight_signals.dip(two, KNOWN, T0) is None
    # A dip inside the last day has no complete next day yet, so it does not count.
    recent = with_dips((3, 6), recovered=(3, 6))
    recent[LAST - 10 * H] = Bucket(LAST - 10 * H, 1040.0, 5000, 950.0, 5000)
    assert overnight_signals.dip(recent, KNOWN, T0) is None


def test_falling_knives_are_excluded_by_the_record_at_eighty_percent():
    # 3 of 4 earlier dips came back: 75% is under the bar.
    assert overnight_signals.dip(with_dips((2, 4, 6, 8), recovered=(2, 4, 6)), KNOWN, T0) is None
    # 4 of 5: exactly 80% passes.
    d = overnight_signals.dip(with_dips((2, 4, 6, 8, 10), recovered=(2, 4, 6, 8)), KNOWN, T0)
    assert (d.dips, d.recovered) == (5, 4)


def test_missing_or_suspect_hours_give_no_dip():
    rows = with_dips((3, 6, 9), recovered=(3, 6, 9))
    assert overnight_signals.dip(rows, KNOWN - {LAST}, T0) is None  # unfetched or suspect
    no_sells = dict(rows) | {LAST: Bucket(LAST, 1040.0, 5000, None, 0)}
    assert overnight_signals.dip(no_sells, KNOWN, T0) is None
    thin = frozenset(range(LAST - 5 * H, T0, H)) | (KNOWN - set(range(LAST - DAY, LAST, H)))
    assert overnight_signals.dip(rows, thin, T0) is None  # 5 of the prior 24 hours known


def test_held_call_holds_only_three_percent_under_the_usual_instant_buy():
    steady = hours(high=1000.0)
    hold = overnight_signals.held_call(steady | {LAST: Bucket(LAST, 970.0, 9, 900.0, 9)}, KNOWN, T0)
    assert hold == overnight_signals.HeldCall(
        verdict="hold", ask=999, going=969, usual=999, depth=pytest.approx(-0.03)
    )
    sell = overnight_signals.held_call(steady | {LAST: Bucket(LAST, 971.0, 9, 900.0, 9)}, KNOWN, T0)
    assert (sell.verdict, sell.ask) == ("sell", 970)
    high = overnight_signals.held_call(
        steady | {LAST: Bucket(LAST, 1100.4, 9, 900.0, 9)}, KNOWN, T0
    )
    assert (high.verdict, high.ask) == ("sell", 1099)


def test_held_call_needs_the_last_hour_and_a_full_enough_day():
    steady = hours(high=1000.0)
    assert overnight_signals.held_call(steady, KNOWN - {LAST}, T0) is None
    no_buys = steady | {LAST: Bucket(LAST, None, 0, 990.0, 9)}
    assert overnight_signals.held_call(no_buys, KNOWN, T0) is None
    sparse = {ts: b for ts, b in steady.items() if ts == LAST or (LAST - ts) // H > 13}
    assert overnight_signals.held_call(sparse, KNOWN, T0) is None  # 11 prior hours


def test_hours_after_the_decision_cannot_change_either_call():
    rows = with_dips((3, 6, 9), recovered=(3, 6, 9))
    future = {ts: Bucket(ts, 1.0, 10**6, 1.0, 10**6) for ts in range(T0, T0 + DAY, H)}
    known = KNOWN | set(future)
    assert overnight_signals.dip(rows | future, known, T0) == overnight_signals.dip(rows, KNOWN, T0)
    assert overnight_signals.held_call(rows | future, known, T0) == overnight_signals.held_call(
        rows, KNOWN, T0
    )


def test_held_call_never_lists_under_break_even():
    steady = hours(high=1000.0)
    sell = steady | {LAST: Bucket(LAST, 990.0, 9, 900.0, 9)}  # going ask 989
    floor = break_even_ask(990)
    assert floor == 1010 and net_proceeds(floor) >= 990 > net_proceeds(floor - 1)
    call = overnight_signals.held_call(sell, KNOWN, T0, cost=990)
    assert (call.verdict, call.ask, call.going) == ("break_even", 1010, 989)
    assert overnight_signals.held_call(sell, KNOWN, T0, cost=900).ask == 989  # above water
    assert overnight_signals.held_call(sell, KNOWN, T0, cost=990, exempt=True).ask == 990
    dipped = steady | {LAST: Bucket(LAST, 960.0, 9, 900.0, 9)}  # hold at 999
    assert overnight_signals.held_call(dipped, KNOWN, T0, cost=950).verdict == "hold"
    assert overnight_signals.held_call(dipped, KNOWN, T0, cost=990).ask == 1010


# --- the per-hour scan both sections read ----------------------------------------------------

DIP, KNIFE, FLAT, NO_LIMIT, MEMBERS = 2, 3, 4, 5, 6


@pytest.fixture
def conn(monkeypatch):
    monkeypatch.setattr(screener, "_hour_dips", None)
    monkeypatch.setattr(screener, "_hour_universe", None)
    c = db.connect(":memory:")
    db.migrate(c)
    db.upsert_items(
        c,
        [
            (DIP, "Dip item", False, 100_000, None, None, 1),
            (KNIFE, "Knife item", False, 100_000, None, None, 1),
            (FLAT, "Flat item", False, 100_000, None, None, 1),
            (NO_LIMIT, "No limit item", False, None, None, None, 1),
            (MEMBERS, "Members item", True, 100_000, None, None, 1),
        ],
        updated_at=T0 - 20 * DAY,
    )
    series = {
        DIP: with_dips((3, 6, 9), recovered=(3, 6, 9), days=16),
        KNIFE: with_dips((3, 6, 9), days=16),
        FLAT: hours(days=16),
        NO_LIMIT: with_dips((3, 6, 9), recovered=(3, 6, 9), days=16),
        MEMBERS: with_dips((3, 6, 9), recovered=(3, 6, 9), days=16),
    }
    for ts in range(T0 - 16 * DAY, T0, H):
        rows = [
            (i, b[ts].avg_high, b[ts].high_vol, b[ts].avg_low, b[ts].low_vol)
            for i, b in series.items()
        ]
        db.upsert_buckets(c, "1h", ts, rows)
        db.record_fetch(c, "1h", ts, ts + H + 60, 200, 3000)
    yield c
    c.close()


def test_the_hour_scan_finds_dips_that_came_back_and_caches_them(conn, tmp_path):
    dips = screener.hour_dips(conn, NOW, CFG)
    assert set(dips) == {DIP, NO_LIMIT, MEMBERS}  # the knife never came back; flat never fell
    d, (gp_per_day, two_sided) = dips[DIP]
    assert (d.bid, d.ask, d.dips, d.recovered) == (960, 1039, 3, 3) and two_sided
    assert screener.hour_dips(conn, NOW + 600, CFG) is dips  # same hour
    # Ingest's warm-up fills the same cache from a connection of its own.
    screener._hour_dips = None
    empty_cfg = replace(CFG, db_path=tmp_path / "empty.db")
    db.initialize_storage(empty_cfg)
    screener.warm_hour_dips(empty_cfg, NOW)
    assert screener._hour_dips[1] == {}


def test_simultaneous_accounts_share_the_first_scan_of_a_market_hour(tmp_path):
    cfg = replace(CFG, db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    ready = Barrier(3)

    def read(i):
        # Each public account has its own config and DB reader, with the same market.
        account = replace(cfg, accounts_dir=tmp_path / f"account-{i}")
        with closing(db.market_connection(account, readonly=True)) as connection:
            ready.wait(timeout=10)
            return screener.hour_dips(connection, NOW, account)

    with ThreadPoolExecutor(3) as pool:
        a, b, c = pool.map(read, range(3))
    assert a is b is c


def test_dip_rows_are_only_what_could_be_bought_now(conn):
    rows = screener.dip_rows(conn, NOW, CFG, OVERNIGHT_DEFAULTS, 20_000_000)
    assert [r["item_id"] for r in rows] == [DIP, MEMBERS]
    # Under half the bankroll traded a day: outside the overnight universe, no dip.
    assert screener.dip_rows(conn, NOW, CFG, OVERNIGHT_DEFAULTS, 10**10) == []
    # A thin margin after tax is no dip to show: 59 gp a unit is under 60.
    thin = replace(OVERNIGHT_DEFAULTS, min_unit_profit=60)
    assert screener.dip_rows(conn, NOW, CFG, thin, 20_000_000) == []
    f2p = screener.dip_rows(conn, NOW, CFG, replace(OVERNIGHT_DEFAULTS, members=False), 20_000_000)
    assert [r["item_id"] for r in f2p] == [DIP]
    view = cockpit.dip_view(rows[0] | {"limit_used": 0}, 2_500_000, frozenset())
    assert (view["qty"], view["bound"]) == (2_500_000 // 960, "cash share")
    assert view["unit_profit"] == 1039 - 1039 * 2 // 100 - 960 == 59
    assert view["profit_if_filled"] == 59 * view["qty"] and view["cost"] == 960 * view["qty"]
    capped = cockpit.dip_view(rows[0] | {"buy_limit": 900, "limit_used": 400}, 10**9, frozenset())
    assert (capped["qty"], capped["bound"]) == (500, "buy limit")


def test_hold_rows_use_integer_after_tax_money():
    held = {"item_id": 7, "name": "Dip item", "qty": 50, "listed_qty": 20, "avg_cost": 950}
    call = overnight_signals.HeldCall("hold", 999, 969, 999, -0.03)
    h = cockpit.hold_view(held, call, frozenset())
    assert h["qty"] == 50 and h["vs_cost"] == 50 * (net_proceeds(999) - 950) == 50 * 30
    assert cockpit.hold_view(held | {"avg_cost": None}, call, frozenset())["vs_cost"] is None
    assert cockpit.hold_view(held, call, frozenset({7}))["vs_cost"] == 50 * (999 - 950)
    assert cockpit.hold_view(held, None, frozenset())["verdict"] is None


def test_page_shows_day_lows_and_the_overnight_section_dips_and_held_calls(tmp_path, monkeypatch):
    import test_web_trade_log as web
    from fastapi.testclient import TestClient

    from ge_advisor.web import trade_log
    from ge_advisor.web.app import create_app

    cfg = web.make_cfg(tmp_path / "signals-page.db")
    dip = overnight_signals.Dip(960, 1039, -0.04, 11, 9, at_ask_units=5000)

    def row(item_id, d, limit=1000):
        return {"item_id": item_id, "name": f"Item {item_id}", "dip": d, "buy_limit": limit,
                "limit_used": 0, "buy_limit_group": None}  # fmt: skip

    found = [
        row(7, dip),
        # A bigger position with a weaker record comes after the cleaner record.
        row(11, overnight_signals.Dip(9600, 10390, -0.05, 10, 8, at_ask_units=5000), limit=390),
        row(12, replace(dip, at_ask_units=100)),  # buyers at the ask took too few: not sellable
        row(13, dip, limit=5),  # 5 x 59 gp: not worth a slot
    ]
    monkeypatch.setattr(screener, "dip_rows", lambda *a, **kw: found)
    monkeypatch.setattr(
        screener, "run_screen", lambda *a, **kw: ([], web.meta() | {"plan_slots": 8})
    )
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((NOW - 400,), []))
    held = [
        {"item_id": 7, "name": "Dip item", "qty": 40, "listed_qty": 0, "avg_cost": 950},
        {"item_id": 8, "name": "Under water", "qty": 5, "listed_qty": 0, "avg_cost": 1100},
        {"item_id": 9, "name": "Quiet item", "qty": 5, "listed_qty": 0, "avg_cost": None},
        {"item_id": 10, "name": "Listed item", "qty": 5, "listed_qty": 5, "avg_cost": 10},
    ]
    monkeypatch.setattr(trade_log, "holdings_view", lambda *a, **kw: {"rows": held})
    steady = hours(high=1000.0)
    dipped = tuple((steady | {LAST: Bucket(LAST, 960.0, 9, 900.0, 9)}).values())
    monkeypatch.setattr(screener, "recent_hours", lambda *a, **kw: ({7: dipped, 8: dipped}, KNOWN))
    with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(NOW))) as client:
        strip = client.get("/flip/section/daylow?budget=30000000").text
        night = client.get("/flip/section/overnight?budget=30000000").text
        monkeypatch.setattr(screener, "dip_rows", lambda *a, **kw: [])
        none = client.get("/flip/section/daylow?budget=30000000").text
    # Main page: bulk up to the buy limit left at the low, sell at the usual ask; only positions
    # worth 0.1% of the 30M bankroll (30K) and sellable are shown or counted, best record first.
    assert web.copied(web.row(strip, "daylow", 7)) == {"Buy": 960, "Qty": 1000, "Sell": 1039}
    assert "9 of 11" in web.row(strip, "daylow", 7) and "buy limit" in web.row(strip, "daylow", 7)
    assert web.row(strip, "daylow", 12) is None and web.row(strip, "daylow", 13) is None
    assert strip.index('id="daylow-7"') < strip.index('id="daylow-11"')
    assert "<b>2</b> items" in strip and "worth at least 30.0K" in strip
    assert "<section" in none and " hidden" in none.split(">", 1)[0] and "daylow-7" not in none
    # After the reset the buy can exceed 1,000, up to the 1,250 supported by sell volume.
    assert web.copied(web.row(night, "dip", 7)) == {"Buy": 960, "Sell": 1039, "Qty": 1250}
    assert (
        'href="/items/7?mode=overnight&amp;back=%2Fflip%3Fbudget%3D30000000%26open%3Dovernight'
        '%23overnight"' in web.row(night, "dip", 7)
    )
    assert "<b>8 spare slots</b>" in night and "sell by Fri 23:00" in night
    # Held: 4% under its usual price, so hold at 999; under water, list at break-even.
    assert web.copied(web.row(night, "hold", 7)) == {"List at": 999, "Qty": 40}
    assert ">Hold<" in web.row(night, "hold", 7)
    assert web.copied(web.row(night, "hold", 8)) == {"List at": break_even_ask(1100), "Qty": 5}
    assert ">Break-even<" in web.row(night, "hold", 8)
    assert "No call" in web.row(night, "hold", 9) and web.copied(web.row(night, "hold", 9)) == {}
    assert "No call" in web.row(night, "hold", 10)  # five carried, and five more listed


def test_dips_far_under_last_week_are_listed_last_with_a_chip(tmp_path, monkeypatch):
    import test_web_trade_log as web
    from fastapi.testclient import TestClient

    from ge_advisor.web.app import create_app

    cfg = web.make_cfg(tmp_path / "slide-page.db")
    dip = overnight_signals.Dip(960, 1039, -0.04, 11, 9, at_ask_units=5000, depth_wk=0.1)
    # The cleanest record of the three, but 38% under last week's level.
    slide = replace(dip, dips=12, recovered=12, depth_wk=-math.log(0.62))
    found = [
        {"item_id": i, "name": f"Item {i}", "dip": d, "buy_limit": 1000, "limit_used": 0,
         "buy_limit_group": None}
        for i, d in ((15, slide), (7, dip), (11, replace(dip, dips=10, recovered=8)))
    ]  # fmt: skip
    monkeypatch.setattr(screener, "dip_rows", lambda *a, **kw: found)
    monkeypatch.setattr(
        screener, "run_screen", lambda *a, **kw: ([], web.meta() | {"plan_slots": 8})
    )
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((NOW - 400,), []))
    with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(NOW))) as client:
        strip = client.get("/flip/section/daylow?budget=30000000").text
        night = client.get("/flip/section/overnight?budget=30000000").text
        found[0]["dip"] = replace(slide, depth_wk=None)  # too few prints last week: no flag
        unflagged = client.get("/flip/section/daylow?budget=30000000").text
    assert (
        strip.index('id="daylow-7"') < strip.index('id="daylow-11"') < strip.index('id="daylow-15"')
    )
    assert "38% under last week" in web.row(strip, "daylow", 15)
    assert "under last week" not in web.row(strip, "daylow", 7)
    assert "<b>3</b> items" in strip  # listed last, not dropped
    assert night.index('id="dip-7"') < night.index('id="dip-11"') < night.index('id="dip-15"')
    assert "38% under last week" in web.row(night, "dip", 15)
    assert unflagged.index('id="daylow-15"') < unflagged.index('id="daylow-7"')
    assert "under last week" not in web.row(unflagged, "daylow", 15)
    # The help says why a row is last only when one is.
    assert "35% or more under last week" in strip and "35% or more" not in unflagged


def test_day_low_rows_show_the_days_range_and_what_selling_at_the_high_keeps(tmp_path, monkeypatch):
    import test_web_trade_log as web
    from fastapi.testclient import TestClient

    from ge_advisor.web.app import create_app

    cfg = web.make_cfg(tmp_path / "range-page.db")
    dip = overnight_signals.Dip(960, 1039, -0.04, 11, 9, 5000, 0.04, day_low=955, day_high=1091)
    found = [
        {"item_id": i, "name": f"Item {i}", "dip": d, "buy_limit": 1000, "limit_used": 0,
         "buy_limit_group": None}
        for i, d in ((7, dip), (8, replace(dip, day_low=None, day_high=None)))
    ]  # fmt: skip
    monkeypatch.setattr(screener, "dip_rows", lambda *a, **kw: found)
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((NOW - 400,), []))
    with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(NOW))) as client:
        strip = client.get("/flip/section/daylow?budget=30000000").text
    row = web.row(strip, "daylow", 7)
    # Listing 1 gp under the 1,091 high keeps 1,090 - 21 tax - 960 = 109 a unit, on 1,000 units.
    assert "955–1,091" in row and "+11.4%" in row and "109,000" in row
    view = cockpit.dip_view(found[0], 10**9, frozenset())
    assert (view["high_unit"], view["high_gp"]) == (net_proceeds(1090) - 960, 109 * 1000)
    assert cockpit.dip_view(found[0], 10**9, frozenset({7}))["high_unit"] == 1090 - 960
    # Copy buttons are unchanged: the range is a fact, not a number to enter.
    assert web.copied(row) == {"Buy": 960, "Qty": 1000, "Sell": 1039}
    assert "Day range" in web.row(strip, "daylow", 8) or "–" in web.row(strip, "daylow", 8)


def test_dip_rows_leave_out_items_in_any_slot_or_held_even_on_a_stale_snapshot(
    tmp_path, monkeypatch
):
    """Seen live: Teak logs at a day low while a Teak logs bid was open. dip_rows blocks only
    what a fresh, logged-in snapshot shows; the page checks every slot it shows and what is
    carried when it renders, whatever the hour's cached scan holds."""
    import test_web_trade_log as web
    from fastapi.testclient import TestClient

    from ge_advisor import ge_bridge
    from ge_advisor.web.app import create_app

    cfg = web.make_cfg(tmp_path / "dip-exposure.db")
    dip = overnight_signals.Dip(960, 1039, -0.04, 11, 9, at_ask_units=5000)
    found = [
        {
            "item_id": i,
            "name": f"Item {i}",
            "dip": dip,
            "buy_limit": 1000,
            "limit_used": 0,
            "buy_limit_group": None,
        }
        for i in (7, 11, 14)
    ]
    monkeypatch.setattr(screener, "dip_rows", lambda *a, **kw: found)
    monkeypatch.setattr(
        screener, "run_screen", lambda *a, **kw: ([], web.meta() | {"plan_slots": 8})
    )
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: ((NOW - 400,), []))
    with closing(seed_connection(cfg)) as conn:
        db.upsert_items(conn, [(11, "Item 11", False, 1000, None, None, 1)], updated_at=T0 - DAY)
        db.upsert_buckets(conn, "1h", LAST, [(11, 1040.0, 50, 960.0, 50)])
        # Logged out an hour ago with a bid on item 7 open and item 11 carried.
        snap = web.bridge_snapshot(
            NOW - 3600, {0: ("BUYING", 7, 960, 500, 0, 0)}, inventory=[(11, 300)], logged_in=False
        )
        ge_bridge.save(conn, snap, NOW - 3600)
    with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(NOW))) as client:
        strip = client.get("/flip/section/daylow?budget=30000000").text
        night = client.get("/flip/section/overnight?budget=30000000").text
    assert web.row(strip, "daylow", 7) is None and web.row(strip, "daylow", 11) is None
    assert web.row(strip, "daylow", 14) is not None and "<b>1</b> item" in strip
    assert web.row(night, "dip", 7) is None and web.row(night, "dip", 11) is None
    assert web.row(night, "dip", 14) is not None


def test_held_call_lists_off_a_multiple_of_50():
    steady = hours(high=1000.0)
    sell = overnight_signals.held_call(
        steady | {LAST: Bucket(LAST, 1101.0, 9, 900.0, 9)}, KNOWN, T0
    )
    assert (sell.verdict, sell.ask, sell.going) == ("sell", 1099, 1100)  # 1,099 nets as 1,100
    exempt = steady | {LAST: Bucket(LAST, 1101.0, 9, 900.0, 9)}
    assert overnight_signals.held_call(exempt, KNOWN, T0, exempt=True).ask == 1100
