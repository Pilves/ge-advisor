"""Overnight dips and held-stock calls (R8): the last closed hour against the item's prior day."""

import math
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier

import pytest

from ge_advisor import db, screener
from ge_advisor.config import Config
from ge_advisor.engine import overnight_signals
from ge_advisor.engine.model import Bucket
from ge_advisor.engine.tax import break_even_ask, net_proceeds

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


def test_held_call_lists_off_a_multiple_of_50():
    steady = hours(high=1000.0)
    sell = overnight_signals.held_call(
        steady | {LAST: Bucket(LAST, 1101.0, 9, 900.0, 9)}, KNOWN, T0
    )
    assert (sell.verdict, sell.ask, sell.going) == ("sell", 1099, 1100)  # 1,099 nets as 1,100
    exempt = steady | {LAST: Bucket(LAST, 1101.0, 9, 900.0, 9)}
    assert overnight_signals.held_call(exempt, KNOWN, T0, exempt=True).ask == 1100
