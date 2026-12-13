"""Screener loading on a crafted DB, the run_screen pipeline against a fake engine, its cache, and
one end-to-end run through the real engine."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest
import test_web_trade_log as t

from ge_advisor import conversion_alerts, db, ge_bridge, reference_data, screener
from ge_advisor.config import Config
from ge_advisor.engine import indicators, overnight_rule
from ge_advisor.engine.model import Bucket, Candidate, Context, Params

H0 = 1794906000  # 2026-11-17T09:00Z
T = H0 + 3 * 3600  # 12:00Z
NOW = T + 13  # the 12:00 bucket is still open, so 11:55 is the newest closed one
M5, H1 = 300, 3600
CFG = Config(db_path="unused")  # tests pass their own connection
CANNONBALL, BOND, NO_LIMIT, NO_ROWS, UNMAPPED = 2, 13190, 3, 99, 777


@pytest.fixture(autouse=True)
def _empty_cache(monkeypatch):
    monkeypatch.setattr(screener, "_cached", None)
    monkeypatch.setattr(screener, "_hour_relative", None)


def bridge(conn, at, slots=()):
    """A logged-in GE Bridge snapshot saved at `at`: slot index -> (state, item, price, qty,
    filled, spent); the other slots are empty."""
    ge_bridge.save(conn, t.bridge_snapshot(at, slots), at)


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    db.migrate(c)
    db.upsert_items(
        c,
        [
            (CANNONBALL, "Cannonball", True, 11000, None, None, 5),
            (BOND, "Old school bond", False, 100, None, None, 1),
            (NO_LIMIT, "No limit item", True, None, None, None, 1),
            (NO_ROWS, "Never traded", True, 50, None, None, 1),
        ],
        updated_at=H0,
    )
    yield c
    c.close()


def row(item_id, low=1000.0, high=1100.0, vol=500):
    return (item_id, high, vol, low, vol)


def add(conn, period, ts, rows, n_items=None):
    db.upsert_buckets(conn, period, ts, rows)
    normal = 1500 if period == "5m" else 3000
    db.record_fetch(conn, period, ts, ts + 400, 200, normal if n_items is None else n_items)


def seed_5m(conn, first, last, rows=None, n_items_at=None):
    for ts in range(first, last + 1, M5):
        add(conn, "5m", ts, rows or [row(CANNONBALL)], (n_items_at or {}).get(ts))


def params(**kw):
    return replace(Params(), **kw)


# --- load_stage1 -----------------------------------------------------------------------------


def test_stage1_takes_the_k_newest_closed_buckets(conn):
    seed_5m(conn, T - 7 * H1, T)  # T itself is open at NOW
    items, meta = screener.load_stage1(conn, NOW, CFG, params(k_recent=12))
    expected = tuple(range(T - 12 * M5, T, M5))
    assert meta["recent_ts"] == expected
    assert meta["newest_ts"] == T - M5
    assert meta["suspect_excluded"] == []
    assert [it.item_id for it in items] == [CANNONBALL]
    assert items[0].recent_ts == expected
    assert [b.ts for b in items[0].recent] == list(expected)


def test_stage1_skips_suspect_and_empty_buckets(conn):
    suspect, empty = T - 2 * M5, T - 4 * M5
    seed_5m(conn, T - 7 * H1, empty - M5)
    seed_5m(conn, empty + M5, T - M5, n_items_at={suspect: 400})
    db.record_fetch(conn, "5m", empty, empty + 2000, 200, 0)  # settled empty: not a suspect

    _, meta = screener.load_stage1(conn, NOW, CFG, params(k_recent=4))
    assert meta["recent_ts"] == (T - 6 * M5, T - 5 * M5, T - 3 * M5, T - M5)
    assert meta["suspect_excluded"] == [suspect]


def test_stage1_looks_back_at_most_6h(conn):
    seed_5m(conn, T - 9 * H1, T - 6 * H1 - M5)  # all older than the cap
    seed_5m(conn, T - 5 * M5, T - M5)
    _, meta = screener.load_stage1(conn, NOW, CFG, params(k_recent=12))
    assert meta["recent_ts"] == tuple(range(T - 5 * M5, T, M5))


def test_stage1_excludes_pre_epoch_buckets(conn):
    seed_5m(conn, T - 4 * M5, T - M5)
    cfg = replace(CFG, model_epoch=T - 2 * M5)
    recent, _ = screener.recent_bucket_ts(conn, NOW, cfg, 12)
    assert recent == (T - 2 * M5, T - M5)


def test_stage1_without_usable_buckets(conn):
    seed_5m(conn, T - 9 * H1, T - 7 * H1)
    items, meta = screener.load_stage1(conn, NOW, CFG, params())
    assert items == []
    assert meta == {"recent_ts": (), "suspect_excluded": [], "newest_ts": None, "considered": 0}


def test_stage1_item_fields(conn):
    first = T - 3 * M5
    seed_5m(conn, first, T - M5, rows=[row(CANNONBALL), row(BOND), row(UNMAPPED)])
    add(conn, "5m", T - M5, [(NO_LIMIT, None, 0, 7.5, 3)])  # one row, one side only
    db.upsert_latest(conn, [(CANNONBALL, 1100, T - 60, 1000, T - 30)], fetched_at=T)

    items, meta = screener.load_stage1(conn, NOW, CFG, params(k_recent=3))
    by_id = {it.item_id: it for it in items}
    # UNMAPPED has rows but isn't in `items`; NO_ROWS is in `items` but has no rows.
    assert set(by_id) == {CANNONBALL, BOND, NO_LIMIT}
    assert meta["considered"] == 3

    cb, bond, nl = by_id[CANNONBALL], by_id[BOND], by_id[NO_LIMIT]
    assert (cb.name, cb.buy_limit, cb.exempt) == ("Cannonball", 11000, False)
    assert cb.latest == (1100, T - 60, 1000, T - 30)
    assert cb.recent[0] == Bucket(
        ts=first, avg_high=1100.0, high_vol=500, avg_low=1000.0, low_vol=500
    )
    assert bond.exempt is True and bond.latest is None
    assert nl.buy_limit is None
    assert nl.recent_ts == (first, first + M5, first + 2 * M5)
    assert nl.recent == (Bucket(T - M5, None, 0, 7.5, 3),)
    assert all(it.baseline == () and it.limit_used == 0 for it in items)


def test_stage1_limit_used_from_observed_buys(conn):
    seed_5m(conn, T - 3 * M5, T - M5, rows=[row(CANNONBALL), row(BOND)])
    # GE Bridge sees 30 bought by a cancelled buy (cancelled fills still count), then 20 more.
    bridge(conn, T - H1 + 60, {0: ("CANCELLED_BUY", CANNONBALL, 999, 100, 30, 29_970)})
    bridge(conn, T - H1 + 120)
    bridge(conn, T - 300, {0: ("BOUGHT", CANNONBALL, 999, 20, 20, 19_980)})
    bridge(conn, T - 200, {0: ("SELLING", CANNONBALL, 1100, 50, 0, 0)})  # selling is unlimited

    limit_used = screener.load_limit_used(conn, NOW)
    assert limit_used == {CANNONBALL: 50}
    items, _ = screener.load_stage1(conn, NOW, CFG, params(k_recent=3), limit_used)
    assert {it.item_id: it.limit_used for it in items} == {CANNONBALL: 50, BOND: 0}
    # Each purchase remains reserved for four hours from when GE Bridge saw it.
    assert screener.load_limit_used(conn, T - H1 + 60 + 4 * H1) == {CANNONBALL: 20}
    assert screener.load_limit_used(conn, T - 300 + 4 * H1) == {}


# --- load_baseline ---------------------------------------------------------------------------


def test_baseline_is_clamped_to_the_model_epoch(conn):
    epoch = CFG.model_epoch
    now = epoch + 3 * 86400 + 13
    for ts in (epoch - H1, epoch, epoch + H1, now - 13 - H1, now - 13):
        add(conn, "1h", ts, [row(CANNONBALL)])
    base = screener.load_baseline(conn, [CANNONBALL], now, CFG, params(baseline_days=14))
    # Before the epoch is out, and so is the bucket still open at `now`.
    assert [b.ts for b in base[CANNONBALL]] == [epoch, epoch + H1, now - 13 - H1]


def test_baseline_window_suspects_and_requested_ids(conn):
    first = H0 - 2 * 86400
    for ts in range(first, H0, H1):
        n = 300 if ts == H0 - 5 * H1 else None
        add(conn, "1h", ts, [row(CANNONBALL), row(BOND)], n)
    now = H0 + 13
    base = screener.load_baseline(conn, [CANNONBALL, NO_ROWS], now, CFG, params(baseline_days=1))
    assert set(base) == {CANNONBALL, NO_ROWS}
    assert base[NO_ROWS] == ()
    expected = [ts for ts in range(H0 - 86400 + H1, H0, H1) if ts != H0 - 5 * H1]
    assert [b.ts for b in base[CANNONBALL]] == expected


def test_session_baselines_equal_load_baseline_and_reload_only_when_reads_change(conn, monkeypatch):
    first = H0 - 3 * 86400
    for ts in range(first, H0, H1):
        add(conn, "1h", ts, [row(CANNONBALL), row(BOND)], 300 if ts == H0 - 5 * H1 else None)
    loaded = []
    real = screener.load_baseline
    monkeypatch.setattr(
        screener, "load_baseline", lambda c, ids, *a: loaded.append(sorted(ids)) or real(c, ids, *a)
    )
    p = params(baseline_days=1)

    def check(ids, now):
        got = screener.session_baselines(conn, ids, now, CFG, p)
        want = real(conn, ids, now, CFG, p)
        assert {i: got[i] for i in ids} == want

    check([CANNONBALL], H0 + 13)
    # Same hour: the kept rows answer, and a new item loads alone.
    check([CANNONBALL], H0 + 1800)
    check([CANNONBALL, BOND], H0 + 3599)
    assert loaded == [[CANNONBALL], [BOND]]
    # The next hour reads another window; so does a new hourly fetch within the hour.
    add(conn, "1h", H0, [row(CANNONBALL, low=900.0)])
    check([CANNONBALL], H0 + H1 + 5)
    add(conn, "1h", H0, [row(CANNONBALL, low=950.0)], n_items=3001)
    check([CANNONBALL], H0 + H1 + 6)
    assert loaded == [[CANNONBALL], [BOND], [CANNONBALL], [CANNONBALL]]


# --- run_screen with a fake engine -----------------------------------------------------------


def fake_engine(calls):
    def prefilter(item, params, now):
        return item.item_id != NO_LIMIT

    def evaluate(item, params, ctx):
        calls.append((item.item_id, len(item.baseline)))
        if item.item_id == NO_LIMIT:
            reasons = ("spread not persistent (1/12 buckets)",)
        elif item.item_id == BOND:
            reasons = ("price anomaly (z = 5.0 > 4)",)
        else:
            reasons = ()
        return Candidate(item.item_id, item.name, not reasons, reasons, (), ep=1.0)

    ranked_with = []  # the free_slots each rank call got

    def rank(cands, params, ctx, free_slots=None, mode="session"):
        ranked_with.append(free_slots)
        return sorted(cands, key=lambda c: not c.passed), {
            "plan_min_ep": 0,
            "plan_ep_before_minimum": 0,
            "plan_below_minimum": False,
        }

    return SimpleNamespace(
        prefilter=prefilter, evaluate=evaluate, rank_plan=rank, ranked_with=ranked_with
    )


def ctx(liquid=14_000_000, now=NOW):
    return Context(now=now, bankroll=liquid, liquid=liquid)


@pytest.fixture
def screen_db(conn):
    seed_5m(conn, T - 2 * H1, T - M5, rows=[row(CANNONBALL), row(BOND), row(NO_LIMIT)])
    for ts in range(H0 - 86400, T, H1):
        add(conn, "1h", ts, [row(CANNONBALL), row(BOND), row(NO_LIMIT)])
    return conn


def test_run_screen_pipeline(screen_db, monkeypatch):
    calls = []
    monkeypatch.setattr(screener, "score", fake_engine(calls))
    loaded = []
    real = screener.load_baseline
    monkeypatch.setattr(
        screener,
        "load_baseline",
        lambda conn, ids, *a: loaded.append(sorted(ids)) or real(conn, ids, *a),
    )

    cands, meta = screener.run_screen(screen_db, NOW, CFG, params(baseline_days=1), ctx())
    assert loaded[0] == [CANNONBALL, BOND]  # the prefilter reject gets no baseline
    # The second load is the convertible families' week for the relative-value tag.
    family = {i.item_id for f in reference_data.load_item_families() for i in f.items}
    assert len(loaded) == 2 and set(loaded[1]) <= family
    # ...but is still evaluated, without one, for its reason.
    # 23 hours: `since` is 13 s past an hour, so the hour starting before it is out.
    assert sorted(calls) == sorted([(CANNONBALL, 23), (BOND, 23), (NO_LIMIT, 0)])
    assert [(c.item_id, c.passed) for c in cands] == [
        (CANNONBALL, True),
        (NO_LIMIT, False),
        (BOND, False),
    ]
    assert meta["considered"] == 3
    assert (meta["prefiltered"], meta["evaluated"], meta["passed"]) == (1, 2, 1)
    assert meta["failures"] == {"price anomaly": 1, "spread not persistent": 1}
    assert set(meta["timings_ms"]) == {
        "stage1",
        "prefilter",
        "baseline",
        "evaluate",
        "relative",
        "rank",
        "total",
    }
    assert meta["cached"] is False


def test_run_screen_cache(screen_db, monkeypatch):
    calls = []
    monkeypatch.setattr(screener, "score", fake_engine(calls))
    p = params(baseline_days=1)

    def run(now=NOW, p=p, c=None):
        before = len(calls)
        _, meta = screener.run_screen(screen_db, now, CFG, p, c or ctx(now=now))
        assert meta["cached"] is (len(calls) == before)
        return meta["cached"]

    assert run() is False
    assert run() is True  # concurrent/same-second views share the result
    assert run(now=NOW + 200) is False  # a moving forecast cannot reuse an earlier horizon
    assert run(p=params(baseline_days=1, capture=0.1)) is False
    assert run(p=p) is False  # one entry only: the previous params were evicted
    assert run(c=ctx(liquid=20_000_000)) is False
    assert run() is False

    add(screen_db, "5m", T, [row(CANNONBALL)])
    assert run(now=NOW + 300) is False  # the 12:00 bucket closed and was fetched
    assert run(now=NOW + 310) is False
    assert run(now=NOW + 310) is True

    add(screen_db, "1h", T, [row(CANNONBALL)])
    add(screen_db, "5m", T + H1 - M5, [row(CANNONBALL)])
    assert run(now=T + H1 + 13) is False


def test_free_slots_reach_rank(screen_db, monkeypatch):
    engine = fake_engine([])
    monkeypatch.setattr(screener, "score", engine)
    p = params(baseline_days=1, slots=3)
    two = {0: ("BUYING", CANNONBALL, 5, 1, 0, 0), 1: ("BUYING", BOND, 5, 1, 0, 0)}
    bridge(screen_db, NOW - 60, two)

    assert screener.free_slots(screen_db, p, NOW) == 1
    _, meta = screener.run_screen(screen_db, NOW, CFG, p, ctx())
    assert engine.ranked_with == [1] and meta["free_slots"] == 1
    four = two | {2: ("BUYING", BOND, 5, 1, 0, 0), 3: ("SELLING", BOND, 9, 1, 0, 0)}
    bridge(screen_db, NOW - 30, four)
    assert screener.free_slots(screen_db, p, NOW) == 0  # never negative


def test_run_screen_cache_follows_ge_bridge(screen_db, monkeypatch):
    calls = []
    monkeypatch.setattr(screener, "score", fake_engine(calls))
    p = params(baseline_days=1)

    def run(now=NOW):
        before = len(calls)
        _, meta = screener.run_screen(screen_db, now, CFG, p, ctx(now=now))
        assert meta["cached"] is (len(calls) == before)
        return meta["cached"]

    assert run() is False
    assert run() is True
    bridge(screen_db, NOW, {0: ("BUYING", BOND, 5, 10, 0, 0)})
    assert run() is False  # one slot fewer
    assert run() is True
    bridge(screen_db, NOW + 10, {0: ("BUYING", BOND, 5, 10, 4, 20)})
    # The same slot, but the first fill counts against the buy limit.
    assert run(now=NOW + 20) is False
    assert run(now=NOW + 20) is True
    # The window expiring changes limit_used with no new snapshot at all.
    add(screen_db, "5m", T + 4 * H1 - M5, [row(CANNONBALL)])
    assert run(now=NOW + 10 + 4 * H1) is False


def test_cache_invalidates_at_each_observed_buy_expiry_without_new_market_data(
    screen_db, monkeypatch
):
    calls = []
    monkeypatch.setattr(screener, "score", fake_engine(calls))
    bridge(screen_db, NOW - 4 * H1 + 10, {0: ("BUYING", BOND, 5, 30, 10, 50)})
    bridge(screen_db, NOW - 4 * H1 + 20, {0: ("BOUGHT", BOND, 5, 30, 30, 150)})
    p = params(baseline_days=1)
    for offset, expected_used, cached in [
        (9, 30, False),
        (9, 30, True),
        (10, 20, False),
        (19, 20, False),
        (19, 20, True),
        (20, 0, False),
        (21, 0, False),
        (21, 0, True),
    ]:
        now = NOW + offset
        assert screener.load_limit_used(screen_db, now).get(BOND, 0) == expected_used
        assert screener.run_screen(screen_db, now, CFG, p, ctx(now=now))[1]["cached"] is cached


def test_stale_feed_never_serves_cached_recommendations(screen_db, monkeypatch):
    monkeypatch.setattr(screener, "score", fake_engine([]))
    candidates, meta = screener.run_screen(screen_db, NOW, CFG, Params(), ctx())
    assert candidates and not meta.get("stale")
    candidates, meta = screener.run_screen(screen_db, T + 1000, CFG, Params(), ctx(now=T + 1000))
    assert candidates == [] and meta["stale"] is True and meta["cached"] is False


# --- end to end through the real engine ------------------------------------------------------


def test_run_screen_end_to_end(conn):
    # A steady two-sided item with 14 days of matching hourly history, and a one-sided one.
    seed_5m(conn, T - H1, T - M5, rows=[row(CANNONBALL), (BOND, None, 0, 5_000_000.0, 3)])
    for ts in range(T - 14 * 86400, T, H1):
        add(conn, "1h", ts, [row(CANNONBALL, vol=6000)])

    cands, meta = screener.run_screen(conn, NOW, CFG, Params(), ctx())
    # Structure only: the engine's numbers are still being tuned.
    assert sorted(c.item_id for c in cands) == [CANNONBALL, BOND]  # one Candidate per item
    passed = [c for c in cands if c.passed]
    assert cands[: len(passed)] == passed  # passed first...
    assert [c.ep for c in passed] == sorted((c.ep for c in passed), reverse=True)  # ...by EP
    for c in cands:
        assert c.passed is (not c.reasons)
        assert c.passed or not c.selected
    for c in passed:
        assert c.bid < c.ask and c.qty > 0 and c.capital_tied > 0 and c.numbers
    assert not passed or any(c.selected for c in passed)
    assert not next(c for c in cands if c.item_id == BOND).passed  # one side never traded

    assert (meta["considered"], meta["prefiltered"], meta["passed"]) == (2, 1, len(passed))
    assert sum(meta["failures"].values()) == len(cands) - len(passed)
    assert all("(" not in group for group in meta["failures"])  # grouped without the numbers


PRAYER3, PRAYER4 = 139, 2434


def test_relative_value_tags_family_rows_and_changes_no_ranking_filter_or_pick(conn, monkeypatch):
    db.upsert_items(
        conn,
        [
            (PRAYER3, "Prayer potion(3)", True, 2000, None, None, 1),
            (PRAYER4, "Prayer potion(4)", True, 2000, None, None, 1),
        ],
        updated_at=H0,
    )

    def potion(item_id, mid, vol=4000):
        return (item_id, mid * 1.03, vol, mid * 0.97, vol)

    # Two weeks of hours: the (3)'s price per dose wobbles 990/1010 around the (4)'s 1,000, then
    # sits at 960 in the newest hour and the recent window: cheap against the (4).
    for k, ts in enumerate(range(T - H1, T - 14 * 86400 - 1, -H1)):
        per_dose = 960 if k == 0 else (990 if k % 2 else 1010)
        add(
            conn,
            "1h",
            ts,
            [row(CANNONBALL, vol=6000), potion(PRAYER3, 3 * per_dose), potion(PRAYER4, 4000)],
        )
    seed_5m(
        conn,
        T - H1,
        T - M5,
        rows=[row(CANNONBALL), potion(PRAYER3, 2880, 400), potion(PRAYER4, 4000, 400)],
    )

    tagged, meta = screener.run_screen(conn, NOW, CFG, Params(), ctx())
    monkeypatch.setattr(screener, "_cached", None)
    monkeypatch.setattr(screener, "_with_relative_value", lambda conn, now, cfg, cands: cands)
    plain, plain_meta = screener.run_screen(conn, NOW, CFG, Params(), ctx())

    cheap = next(c for c in tagged if c.item_id == PRAYER3)
    (flag,) = [f for f in cheap.flags if f.startswith("cheap vs ")]
    assert flag.startswith("cheap vs (4): its price per dose is ") and "Prayer potion(4)" in flag
    assert cheap.numbers["relative_z"] < -2
    dear = next(c for c in tagged if c.item_id == PRAYER4)
    assert any(f.startswith("dear vs (3): ") for f in dear.flags) and dear.numbers["relative_z"] > 2
    assert "relative_z" not in next(c for c in tagged if c.item_id == CANNONBALL).numbers
    # The item page's prices per dose are from the newest hour, as recent as the spread.
    mids = screener.relative_value(conn, NOW, CFG).mids
    assert mids[PRAYER3] == 2_880 and mids[PRAYER4] == 4_000

    def plan(cands):
        return [
            (c.item_id, c.passed, c.selected, c.reasons, c.bid, c.ask, c.qty, c.ep)
            + tuple(sorted((k, v) for k, v in c.numbers.items() if k != "relative_z"))
            for c in cands
        ]

    assert plan(tagged) == plan(plain)
    assert any(c.passed for c in tagged)
    assert [{**f, "flags": ()} for f in meta["volume_flips"]] == [
        {**f, "flags": ()} for f in plain_meta["volume_flips"]
    ]
    assert [c.flags for c in plain] == [
        tuple(f for f in c.flags if not f.startswith(("cheap vs ", "dear vs "))) for c in tagged
    ]


def test_parallel_requests_share_one_screen(tmp_path, monkeypatch):
    path = tmp_path / "screen.db"
    with closing(db.connect(path)) as conn:
        db.migrate(conn)
        seed_5m(conn, T - M5, T - M5)
    calls = []
    barrier = threading.Barrier(2)

    def screen(*args):
        calls.append(1)
        time.sleep(0.1)
        return [], {"cached": False}

    monkeypatch.setattr(screener, "_screen", screen)

    def request():
        with closing(db.connect(path)) as conn:
            barrier.wait(timeout=5)
            return screener.run_screen(conn, NOW, CFG, Params(), ctx())[1]["cached"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(lambda _: request(), range(2))) == [False, True]
    assert len(calls) == 1


def test_membership_reaches_engine_without_reinterpreting_slot_count(conn):
    seed_5m(conn, T - H1, T - M5, rows=[row(CANNONBALL), row(BOND)])
    for ts in range(T - 14 * 86400, T, H1):
        add(conn, "1h", ts, [row(CANNONBALL, vol=6000), row(BOND, vol=6000)])
    member_candidates, _ = screener.run_screen(conn, NOW, CFG, params(slots=3), ctx())
    assert next(c for c in member_candidates if c.item_id == CANNONBALL).passed
    for mode in ("session", "overnight"):
        candidates, _ = screener.run_screen(conn, NOW, CFG, params(members=False), ctx(), mode)
        member = next(c for c in candidates if c.item_id == CANNONBALL)
        assert member.reasons == ("members-only item (free-to-play account)",)
    assert screener.free_slots(conn, params(members=False)) == 3


def test_cache_invalidates_when_history_is_repaired_or_backfilled(screen_db, monkeypatch):
    engine = fake_engine([])
    monkeypatch.setattr(screener, "score", engine)
    p = params(baseline_days=7)

    def run():
        return screener.run_screen(screen_db, NOW, CFG, p, ctx())[1]["cached"]

    assert run() is False
    assert run() is True
    # Neither action changes the newest hourly timestamp.
    add(screen_db, "1h", H0 - 2 * 86400, [row(CANNONBALL)])
    assert run() is False
    assert run() is True
    db.record_fetch(screen_db, "1h", H0, NOW, 200, 3000, revised=1)
    assert run() is False


@pytest.mark.parametrize(
    ("hours", "read"),
    [
        pytest.param(
            overnight_rule.TRAIL_DAYS * 24,
            lambda c: screener.overnight_universe(c, NOW, CFG, 10_000_000),
            id="universe",
        ),
        pytest.param(
            indicators.WINDOW_H + indicators.FFILL_H,
            lambda c: screener.relative_value(c, NOW, CFG).mids,
            id="relative",
        ),
        pytest.param(
            conversion_alerts.SPAN_H,
            lambda c: conversion_alerts.hour_scan(c, NOW, CFG).newest,
            id="conversions",
        ),
        pytest.param(
            24,
            lambda c: screener.hour_baselines(
                c, frozenset({PRAYER3}), NOW, CFG, params(baseline_days=1)
            )[PRAYER3],
            id="overnight-baseline",
        ),
    ],
)
def test_hourly_cache_observes_backfill_in_suspect_warmup(conn, hours, read):
    for ts in (T - 2 * H1, T - H1):
        add(conn, "1h", ts, [row(PRAYER3), row(PRAYER4)], n_items=2)
    assert read(conn)
    # Backfill the three oldest warmup hours. With enough prior observations
    # both recent hours are now visibly partial. No in-window data changed.
    since = T - hours * H1
    for offset in (24, 23, 22):
        db.record_fetch(conn, "1h", since - offset * H1, NOW, 200, 5)
    assert not read(conn)


def test_dip_record_rechecks_backfilled_warmup(conn):
    for k in range(1, 15 * 24 + 1):
        low = 950 if k in (1, 73, 145, 217) else 1000
        add(conn, "1h", T - k * H1, [row(PRAYER3, low=low)], n_items=1)
    assert PRAYER3 in screener.hour_dips(conn, NOW, CFG)
    since = T - screener.DIP_HISTORY_S
    for offset in (24, 23, 22):
        db.record_fetch(conn, "1h", since - offset * H1, NOW, 200, 5)
    assert not screener.hour_dips(conn, NOW, CFG)


@pytest.mark.parametrize(
    ("mode", "days", "hours"),
    [
        ("overnight", 15, 15 * 24),
        ("session", 1, indicators.WINDOW_H + indicators.FFILL_H),
    ],
)
def test_same_second_screen_checks_the_earliest_hour_of_nested_scans(conn, mode, days, hours):
    add(conn, "5m", T - M5, [row(CANNONBALL)])
    p = params(baseline_days=days)

    def cached():
        return screener.run_screen(conn, NOW, CFG, p, ctx(), mode)[1]["cached"]

    assert not cached()
    oldest = T - (hours + 24) * H1
    db.record_fetch(conn, "1h", oldest - H1, NOW, 200, 5)
    assert cached()
    db.record_fetch(conn, "1h", oldest, NOW, 200, 5)
    assert not cached()


def test_same_second_screen_observes_five_minute_suspect_warmup(conn):
    add(conn, "5m", T - 2 * M5, [row(CANNONBALL)], n_items=1)
    add(conn, "5m", T - M5, [row(CANNONBALL)], n_items=5)

    def metadata():
        return screener.run_screen(conn, T, CFG, Params(), ctx(now=T))[1]

    assert metadata()["recent_ts"] == (T - 2 * M5, T - M5)
    assert metadata()["cached"]
    since = T - screener.LOOKBACK_5M_S
    for offset in (24, 23, 22):
        db.record_fetch(conn, "5m", since - offset * M5, T, 200, 5)
    meta = metadata()
    assert not meta["cached"]
    assert meta["recent_ts"] == (T - M5,)
    assert meta["suspect_excluded"] == [T - 2 * M5]


def test_cache_refreshes_market_moved_flags_after_latest_poll(screen_db, monkeypatch):
    monkeypatch.setattr(screener, "score", fake_engine([]))
    assert screener.run_screen(screen_db, NOW, CFG, Params(), ctx())[1]["cached"] is False
    assert screener.run_screen(screen_db, NOW, CFG, Params(), ctx())[1]["cached"] is True
    db.upsert_latest(screen_db, [(CANNONBALL, 700, NOW, 690, NOW)], fetched_at=NOW)
    assert screener.run_screen(screen_db, NOW, CFG, Params(), ctx())[1]["cached"] is False


def test_active_unknown_limit_buy_is_blocked_until_cancelled(conn):
    seed_5m(conn, T - H1, T - M5, rows=[row(NO_LIMIT)])
    for ts in range(T - 14 * 86400, T, H1):
        add(conn, "1h", ts, [row(NO_LIMIT, vol=6000)])
    bridge(conn, NOW - 10, {0: ("BUYING", NO_LIMIT, 1000, 100, 0, 0)})
    candidates, _ = screener.run_screen(conn, NOW, CFG, Params(), ctx())
    assert candidates[0].reasons == ("buy already active for this item",)
    bridge(conn, NOW + 1)  # cancelled with nothing bought
    candidates, meta = screener.run_screen(conn, NOW + 1, CFG, Params(), ctx(now=NOW + 1))
    # No longer blocked as active; an unknown limit still cannot size an offer.
    assert candidates[0].reasons == ("buy limit unknown; cannot size a maximum order",)
    assert not meta["cached"]


def test_rows_in_the_hand_kept_trade_log_count_nowhere(conn):
    with conn:  # a filled buy and an open buy the removed Offers page logged
        for item, qty in ((CANNONBALL, 10), (BOND, 0)):
            oid = conn.execute(
                "INSERT INTO offers (item_id, side, price, qty, placed_at, source) "
                "VALUES (?, 'buy', 1000, 10, ?, 'manual')",
                (item, NOW - 10),
            ).lastrowid
            if qty:
                conn.execute(
                    "INSERT INTO fills (offer_id, qty, price, filled_at) VALUES (?, ?, 1000, ?)",
                    (oid, qty, NOW - 5),
                )
    assert screener.held_item_ids(conn, NOW) == frozenset()
    assert screener.active_buy_items(conn, NOW) == frozenset()
    assert screener.load_limit_used(conn, NOW) == {}
    assert screener.free_slots(conn, Params(), NOW) == 8


def test_inventory_blocks_both_modes_and_clears_cached_screen_after_sale(conn):
    seed_5m(conn, T - H1, T - M5, rows=[row(CANNONBALL)])
    for ts in range(T - 14 * 86400, T, H1):
        add(conn, "1h", ts, [row(CANNONBALL, vol=6000)])
    bridge(conn, NOW - 60, {0: ("BOUGHT", CANNONBALL, 1000, 10, 10, 10_000)})
    # This is unsold inventory while GE Bridge sees the finished buy in its slot.
    for mode in ("overnight", "session"):
        candidates, _ = screener.run_screen(conn, NOW, CFG, Params(), ctx(), mode=mode)
        assert candidates[0].reasons == ("inventory already recorded or observed for this item",)
        assert candidates[0].numbers["held_inventory"] == 1
        assert not candidates[0].selected
    assert screener.run_screen(conn, NOW, CFG, Params(), ctx())[1]["cached"]
    bridge(conn, NOW - 30)  # collected and sold
    # Same free slots, limit usage and context; clearing the holding alone invalidates the cache.
    candidates, meta = screener.run_screen(conn, NOW, CFG, Params(), ctx())
    assert candidates[0].passed and not meta["cached"]


def test_overnight_history_is_loaded_once_an_hour_whatever_is_held(screen_db, monkeypatch):
    monkeypatch.setattr(screener, "_hour_baselines", None)
    monkeypatch.setattr(screener, "overnight_universe", lambda *a, **kw: frozenset({CANNONBALL}))
    loaded = []
    real = screener.load_baseline
    monkeypatch.setattr(
        screener,
        "load_baseline",
        lambda conn, ids, *a: loaded.append(sorted(ids)) or real(conn, ids, *a),
    )
    held = [frozenset()]
    monkeypatch.setattr(screener, "held_item_ids", lambda *a: held[0])
    p = params(baseline_days=1)
    screener.run_screen(screen_db, NOW, CFG, p, ctx(), mode="overnight")
    # Buying the item takes it out of the screen, but the hour's history stays loaded.
    held[0] = frozenset({CANNONBALL})
    screener.run_screen(screen_db, NOW + 60, CFG, p, ctx(), mode="overnight")
    assert loaded == [[CANNONBALL]]
