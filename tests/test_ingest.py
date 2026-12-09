"""ingest: pure scheduling rules exhaustively, then the async tasks against httpx.MockTransport
with a fake clock and sleep. No socket is ever opened."""

import asyncio
import gzip
import json
import logging
import time
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from ge_advisor import db, ingest, quality
from ge_advisor.config import Config
from ge_advisor.ingest import (
    MIN_TRAILING,
    Ingest,
    JsonFormatter,
    align_down,
    backfill_start,
    backfill_task,
    backfill_work,
    backoff_s,
    bucket_task,
    expected_buckets,
    first_fetch_at,
    initial_schedule,
    is_settled,
    latest_task,
    live_window_start,
    mapping_task,
    next_fetch_at,
    retention_task,
)
from ge_advisor.wiki_api import WikiClient

FIXTURES = Path(__file__).parent / "fixtures" / "api"
BASE = "https://prices.runescape.wiki/api/v2/osrs"
UA = "ge-advisor test suite"
CFG = Config()  # first attempt +15 s (5m) / +30 s (1h), retry 15 s, re-poll +4200 s, settle 1800 s
T = 1794907200  # 2026-11-17T09:20Z, a 5m bucket start
H = 1794906000  # 2026-11-17T09:00Z, a 1h bucket start
ONE = {1: (10.0, 1, 9.0, 1)}
TEN = {i: (10.0, 1, 9.0, 1) for i in range(1, 11)}  # a complete bucket, for trailing medians


def load(name):
    with gzip.open(FIXTURES / name, "rt", encoding="utf-8") as f:
        return json.load(f)


def payload(ts, items):
    return {
        "timestamp": ts,
        "data": {
            str(i): {
                "avgHighPrice": h,
                "highPriceVolume": hv,
                "avgLowPrice": lo,
                "lowPriceVolume": lv,
            }
            for i, (h, hv, lo, lv) in items.items()
        },
    }


def endpoint_ts(request):
    ts = request.url.params.get("timestamp")
    return request.url.path.rsplit("/", 1)[-1], None if ts is None else int(ts)


def mem_db():
    conn = db.connect(":memory:")
    db.migrate(conn)
    return conn


class Stop(BaseException):
    """Raised by the fake sleep to end a task's endless loop; nothing in ingest catches it."""


class FakeClock:
    def __init__(self, now, until=float("inf")):
        self.now = now
        self.until = until
        self.sleeps: list[float] = []

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        if self.now + seconds > self.until:
            raise Stop
        self.now += seconds
        await asyncio.sleep(0)


def run(task, handler, clock, conn, cfg=CFG):
    async def go():
        async with WikiClient(BASE, UA, transport=httpx.MockTransport(handler)) as client:
            try:
                await task(Ingest(conn, client, cfg, clock=clock, sleep=clock.sleep))
            except Stop:
                pass

    asyncio.run(go())


def events_for(caplog, ts):
    return [r for r in caplog.records if getattr(r, "fields", {}).get("ts") == ts]


# --- pure scheduling ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("t", "period_s", "expected"),
    [(T, 300, T), (T + 299.9, 300, T), (T + 300, 300, T + 300), (T - 0.1, 300, T - 300)],
)
def test_align_down(t, period_s, expected):
    assert align_down(t, period_s) == expected


def test_first_fetch_at_per_period():
    assert first_fetch_at("5m", T, CFG) == T + 300 + 15
    assert first_fetch_at("1h", H, CFG) == H + 3600 + 30
    cfg = replace(CFG, first_delay_5m_s=0, first_delay_1h_s=90)
    assert (first_fetch_at("5m", T, cfg), first_fetch_at("1h", H, cfg)) == (T + 300, H + 3690)


@pytest.mark.parametrize(
    ("now", "settled"),
    [(T + 300 + 1799, False), (T + 300 + 1800, True), (T + 300 + 1801, True), (T, False)],
)
def test_is_settled(now, settled):
    assert is_settled("5m", T, now, CFG) is settled


C = T + 300  # close of bucket T


@pytest.mark.parametrize(
    ("now", "has_data", "cfg", "expected"),
    [
        pytest.param(C + 15, False, CFG, C + 30, id="empty-retries"),
        pytest.param(C + 1799, False, CFG, C + 1814, id="empty-last-retry-before-settle"),
        pytest.param(C + 1800, False, CFG, None, id="empty-settled-exactly"),
        pytest.param(C + 5000, False, CFG, None, id="empty-long-settled"),
        pytest.param(C + 30, True, CFG, C + 4200, id="suspect-waits-for-repoll"),
        pytest.param(C + 3000, True, CFG, C + 4200, id="suspect-before-repoll"),
        pytest.param(C + 4200, True, CFG, None, id="suspect-repoll-done"),
        pytest.param(C + 9999, True, CFG, None, id="suspect-late"),
        pytest.param(C + 30, True, replace(CFG, repoll_offsets_s=()), None, id="no-repolls"),
        pytest.param(
            C + 15,
            True,
            replace(CFG, repoll_offsets_s=(7300, 300, 4200)),
            C + 300,
            id="offsets-unsorted",
        ),
        pytest.param(
            C + 300, True, replace(CFG, repoll_offsets_s=(300, 4200)), C + 4200, id="next-offset"
        ),
        pytest.param(
            C + 15, False, replace(CFG, empty_retry_s=60), C + 75, id="retry-interval-knob"
        ),
    ],
)
def test_next_fetch_at(now, has_data, cfg, expected):
    # The has_data cases here are suspect buckets; complete ones are covered below.
    assert next_fetch_at("5m", T, now, has_data=has_data, suspect=has_data, cfg=cfg) == expected


@pytest.mark.parametrize("now", [C + 15, C + 300, C + 4199])
@pytest.mark.parametrize("cfg", [CFG, replace(CFG, repoll_offsets_s=(300, 4200, 7300))])
def test_complete_bucket_is_done_after_its_first_fetch(now, cfg):
    assert next_fetch_at("5m", T, now, has_data=True, suspect=False, cfg=cfg) is None


def test_next_fetch_at_1h_uses_its_own_period():
    close = H + 3600
    assert next_fetch_at("1h", H, close + 30, has_data=True, suspect=True, cfg=CFG) == close + 4200
    assert next_fetch_at("1h", H, close + 30, has_data=True, suspect=False, cfg=CFG) is None
    assert next_fetch_at("1h", H, close + 1799, has_data=False, suspect=False, cfg=CFG) == (
        close + 1814
    )
    assert next_fetch_at("1h", H, close + 1800, has_data=False, suspect=False, cfg=CFG) is None


def test_live_window_reaches_back_to_the_last_repoll_plus_one_backoff():
    # Bucket T closes at C; it stays in the live window until a suspect bucket's re-poll at
    # C + 4200 plus one capped backoff (300 s) for retries of that re-poll.
    assert live_window_start("5m", C + 4499, CFG) == T
    assert live_window_start("5m", C + 4500, CFG) == T + 300
    # Without re-polls the window is the settle time (+ backoff); a longer settle time wins.
    no_repoll = replace(CFG, repoll_offsets_s=())
    assert live_window_start("5m", C + 2099, no_repoll) == T
    assert live_window_start("5m", C + 2100, no_repoll) == T + 300
    assert live_window_start("5m", C + 5299, replace(CFG, settle_s=5000)) == T


def test_initial_schedule_after_restart():
    now = C + 100  # T closed 100 s ago, T + 300 is open
    start = live_window_start("5m", now, CFG)
    assert start == T - 4200
    fetched = {
        T: 400,  # suspect when fetched before the restart: re-poll still ahead
        T - 3000: 380,  # likewise, older
        T - 1200: 1450,  # complete: done
        T - 2400: 0,  # settled-empty: done
        start - 300: 300,  # outside the window: neither re-polled nor refetched
    }
    suspects = {T, T - 3000, start - 300}
    pending, has_data = initial_schedule("5m", now, fetched, suspects, CFG)

    assert set(pending) == set(range(start, T + 301, 300)) - {T - 2400, T - 1200}
    assert has_data == {T, T - 3000}
    assert pending[T] == C + 4200
    assert pending[T - 3000] == T - 2700 + 4200
    assert pending[T + 300] == T + 615 > now  # the open bucket
    for ts in set(pending) - {T, T - 3000, T + 300}:
        assert pending[ts] == ts + 315 <= now  # missed while down: due now


def test_initial_schedule_without_repolls_skips_fetched_buckets():
    cfg = replace(CFG, repoll_offsets_s=())
    now = C + 100
    pending, has_data = initial_schedule("5m", now, {T: 400}, {T}, cfg)
    assert T not in pending and has_data == set()
    assert min(pending) == live_window_start("5m", now, cfg) == T - 1800


@pytest.mark.parametrize("now", [T, T + 1, T + 299, C, C + 15, C + 4321, H + 7 * 3600 + 17])
@pytest.mark.parametrize("period", ["5m", "1h"])
def test_backfill_and_live_loop_partition_the_timeline(now, period):
    """Every bucket from the backfill start to the open one is owned by exactly one of them."""
    cfg = replace(CFG, backfill_5m_days=1, backfill_1h_start=H - 48 * 3600)
    p = ingest.PERIOD_S[period]
    back = sorted(ts for prd, ts in backfill_work(now, {}, cfg) if prd == period)
    live = sorted(initial_schedule(period, now, {}, set(), cfg)[0])
    assert back + live == list(range(backfill_start(period, now, cfg), align_down(now, p) + 1, p))


def test_backfill_start_never_precedes_the_model_epoch():
    epoch = CFG.model_epoch
    assert backfill_start("1h", T, replace(CFG, backfill_1h_start=epoch - 10 * 86400)) == epoch
    assert backfill_start("1h", T, replace(CFG, backfill_1h_start=epoch + 7200)) == epoch + 7200
    # Three days after the epoch, a 7-day 5m window would reach back before it.
    assert backfill_start("5m", epoch + 3 * 86400, CFG) == epoch
    assert backfill_start("5m", epoch + 8 * 86400, CFG) == epoch + 86400


def test_expected_buckets_end_at_the_newest_settled_bucket():
    assert expected_buckets("5m", C + 1800, CFG)[-1] == T
    assert expected_buckets("5m", C + 1799, CFG)[-1] == T - 300
    assert expected_buckets("1h", H + 3600 + 1800, CFG)[-1] == H
    assert expected_buckets("1h", H + 3600 + 1799, CFG)[-1] == H - 3600


def test_expected_buckets_start():
    assert expected_buckets("1h", T, CFG)[0] == CFG.model_epoch
    unaligned = replace(CFG, backfill_1h_start=CFG.model_epoch + 1)
    assert expected_buckets("1h", T, unaligned)[0] == CFG.model_epoch + 3600
    assert len(expected_buckets("1h", T, replace(CFG, backfill_1h_start=T + 86400))) == 0


@pytest.mark.parametrize(
    ("now", "first"),
    [
        (T, T - 7 * 86400),  # exactly 7 days back is aligned, so it is included
        (T + 0.5, T - 7 * 86400 + 300),  # one bucket further back would exceed 7 days
        (T + 299, T - 7 * 86400 + 300),
    ],
)
def test_5m_backfill_window_boundary(now, first):
    assert backfill_start("5m", now, CFG) == first
    assert min(ts for p, ts in backfill_work(now, {}, CFG) if p == "5m") == first


def test_backfill_work_newest_first_with_gaps_and_resume():
    now = H + 5 * 3600 + 17
    cfg = replace(CFG, backfill_5m_days=1, backfill_1h_start=H - 24 * 3600)
    full = backfill_work(now, {}, cfg)
    # All 1h first (the screener's baseline gates everything), then 5m; each newest first.
    assert full == sorted(full, key=lambda w: (w[0] != "1h", -w[1]))
    assert {p for p, _ in full} == {"5m", "1h"}
    assert full[0][0] == "1h" and full[0][1] < live_window_start("1h", now, cfg)

    # Resumable: whatever is in fetch_log drops out and the order of the rest is unchanged.
    done = full[:40] + full[100:110]
    fetched = {"5m": {ts for p, ts in done if p == "5m"}, "1h": {ts for p, ts in done if p == "1h"}}
    assert backfill_work(now, fetched, cfg) == [w for w in full if w not in done]

    # Gaps: only the holes are left.
    holes = [full[5], full[77], full[-1]]
    fetched = {
        p: {ts for prd, ts in full if prd == p and (prd, ts) not in holes} for p in ("5m", "1h")
    }
    assert backfill_work(now, fetched, cfg) == holes


@pytest.mark.parametrize(
    ("failures", "delay"), [(1, 15), (2, 30), (3, 60), (4, 120), (5, 240), (6, 300), (500, 300)]
)
def test_backoff(failures, delay):
    assert backoff_s(failures) == delay


def test_json_formatter_keeps_bucket_ts():
    record = logging.LogRecord("ge_advisor.ingest", logging.INFO, __file__, 1, "x", None, None)
    record.fields = {"endpoint": "5m", "ts": T, "n_items": 3, "duration_ms": 12}
    out = json.loads(JsonFormatter().format(record))
    assert out["event"] == "x" and out["level"] == "INFO"
    assert (out["endpoint"], out["ts"], out["n_items"], out["duration_ms"]) == ("5m", T, 3, 12)
    assert out["time"].endswith("+00:00")


# --- async tasks ----------------------------------------------------------------------------


def test_suspect_bucket_is_repolled(caplog):
    """Empty, then partial (2 items against a trailing median of 10: suspect), so it is re-polled
    at close + 70 min, which finds it complete. Its complete neighbours are fetched once."""
    caplog.set_level(logging.DEBUG, logger="ge_advisor.ingest")
    conn = mem_db()
    dead = T - 300  # closed before start-up and never publishes
    partial = {1: (100.0, 5, 90.0, 3), 2: (50.0, 1, None, 0)}
    full = {**TEN, 1: (100.0, 6, 90.0, 3), 2: (50.0, 1, None, 0)}
    answers = iter([{}, partial, full])
    clock = FakeClock(C - 1, until=C + 4200 + 60)
    seen = []

    def handler(request):
        _, ts = endpoint_ts(request)
        seen.append((clock.now, ts))
        items = next(answers) if ts == T else {} if ts == dead else TEN
        return httpx.Response(200, json=payload(ts, items))

    run(lambda ing: bucket_task(ing, "5m", clock.now), handler, clock, conn)

    # First attempt at close + 15 s, one empty retry 15 s later, then the re-poll at + 70 min.
    assert [t for t, ts in seen if ts == T] == [C + 15, C + 30, C + 4200]
    assert conn.execute("SELECT count(*) FROM bucket_5m WHERE ts = ?", (T,)).fetchone()[0] == 10
    log_row = conn.execute(
        "SELECT fetched_at, n_items, revised FROM fetch_log WHERE endpoint = '5m' AND ts = ?",
        (T,),
    ).fetchone()
    assert tuple(log_row) == (C + 4200, 10, 9)  # one changed row + eight that arrived late
    events = [
        (
            r.getMessage(),
            r.fields["n_items"],
            r.fields["inserted"],
            r.fields["revised"],
            r.fields["suspect"],
        )
        for r in events_for(caplog, T)
    ]
    assert events == [
        ("bucket_not_ready", 0, 0, 0, False),
        ("bucket_fetched", 2, 2, 0, True),
        ("bucket_repolled", 10, 8, 9, False),
    ]
    # Every complete bucket was fetched exactly once.
    others = [ts for _, ts in seen if ts not in (T, dead)]
    assert len(others) == len(set(others)) > MIN_TRAILING

    # The dead bucket is retried every 15 s while settling, then recorded as empty.
    dead_times = [t for t, ts in seen if ts == dead]
    assert dead_times[0] == C - 1
    assert {b - a for a, b in zip(dead_times, dead_times[1:], strict=False)} == {15}
    dead_row = conn.execute(
        "SELECT fetched_at, n_items FROM fetch_log WHERE endpoint = '5m' AND ts = ?", (dead,)
    ).fetchone()
    assert tuple(dead_row) == (dead_times[-1], 0)
    assert 0 <= dead_times[-1] - (dead + 300 + 1800) < 15
    assert [r.getMessage() for r in events_for(caplog, dead)][-1] == "bucket_settled_empty"
    assert db.get_poll_state(conn, "5m")["last_ok_at"] is not None


def test_complete_buckets_are_not_repolled():
    conn = mem_db()
    seen = []

    def handler(request):
        _, ts = endpoint_ts(request)
        seen.append(ts)
        return httpx.Response(200, json=payload(ts, TEN))

    # Long enough for any re-poll at close + 4200, and past the window's grace.
    clock = FakeClock(C - 1, until=C + 4500 + 600)
    run(lambda ing: bucket_task(ing, "5m", clock.now), handler, clock, conn)

    assert len(seen) == len(set(seen)) > 25  # one request per bucket
    assert conn.execute("SELECT sum(revised) FROM fetch_log").fetchone()[0] == 0


def test_restart_repolls_only_buckets_that_were_suspect():
    conn = mem_db()
    now0 = C + 100
    window = live_window_start("5m", now0, CFG)
    suspect_ts = T - 600
    for ts in range(window - 3600, T + 1, 300):  # fetched before the restart, with warm-up
        db.record_fetch(conn, "5m", ts, ts + 315, 200, 400 if ts == suspect_ts else 1450)
    normal = load("5m.json.gz")["data"]  # 1486 items, so new buckets aren't suspect either
    seen = []

    def handler(request):
        _, ts = endpoint_ts(request)
        seen.append((clock.now, ts))
        return httpx.Response(200, json={"timestamp": ts, "data": normal})

    clock = FakeClock(now0, until=suspect_ts + 300 + 4200 + 10)
    run(lambda ing: bucket_task(ing, "5m", now0), handler, clock, conn)

    assert [t for t, ts in seen if ts == suspect_ts] == [suspect_ts + 300 + 4200]
    # Nothing else fetched before the restart is fetched again.
    assert all(ts > T for _, ts in seen if ts != suspect_ts)


def test_failing_bucket_backs_off_alone_and_does_not_starve_newer_ones(caplog):
    conn = mem_db()
    clock = FakeClock(C - 1, until=C + 900)
    seen = []

    def handler(request):
        _, ts = endpoint_ts(request)
        seen.append((clock.now, ts))
        if ts == T:
            return httpx.Response(500, text="oops")
        return httpx.Response(200, json=payload(ts, ONE))

    run(lambda ing: bucket_task(ing, "5m", clock.now), handler, clock, conn)

    fetched = {r["ts"] for r in conn.execute("SELECT ts FROM fetch_log WHERE endpoint = '5m'")}
    assert {T + 300, T + 600} <= fetched and T not in fetched
    # Newer buckets still get their first attempt on schedule, at close + 15 s.
    assert min(t for t, ts in seen if ts == T + 300) == C + 300 + 15
    assert min(t for t, ts in seen if ts == T + 600) == C + 600 + 15
    # The failing bucket keeps being retried, with growing gaps.
    bad = [t for t, ts in seen if ts == T]
    gaps = [b - a for a, b in zip(bad, bad[1:], strict=False)]
    assert len(bad) >= 3 and gaps == sorted(gaps) and gaps[-1] > gaps[0]
    # Endpoint-level error state clears on any success (data is fresh), so the stuck bucket is
    # surfaced by its logged failures and as missing in the quality report.
    assert sum(r.getMessage() == "fetch_failed" for r in caplog.records) == len(bad)


def test_partial_fixture_through_live_loop_is_flagged_suspect(caplog):
    """recon §8.3: the 09:45Z bucket was published with 426 items where ~1,450 was normal."""
    caplog.set_level(logging.INFO, logger="ge_advisor.ingest")
    conn = mem_db()
    partial_ts = 1794908700
    partial = load("5m_partial_1794908700.json.gz")
    normal = load("5m.json.gz")["data"]  # 1486 items
    assert (partial["timestamp"], len(partial["data"]), len(normal)) == (partial_ts, 426, 1486)

    def handler(request):
        _, ts = endpoint_ts(request)
        body = partial if ts == partial_ts else {"timestamp": ts, "data": normal}
        return httpx.Response(200, json=body)

    now0 = partial_ts + 300 + 20
    clock = FakeClock(now0, until=now0 + 60)
    run(lambda ing: bucket_task(ing, "5m", now0), handler, clock, conn)

    counts = dict(
        tuple(r) for r in conn.execute("SELECT ts, n_items FROM fetch_log WHERE endpoint = '5m'")
    )
    assert counts[partial_ts] == 426 and counts[partial_ts - 300] == 1486
    assert len(counts) > quality.MIN_TRAILING
    # Ingest judged it at its first fetch, so it gets the re-poll; its neighbours don't.
    flagged = {r.fields["ts"] for r in caplog.records if getattr(r, "fields", {}).get("suspect")}
    assert flagged == {partial_ts}
    since, until = partial_ts - 3600, partial_ts + 300
    assert quality.suspect_buckets(conn, "5m", since, until, share=CFG.suspect_share) == {
        partial_ts
    }

    report = quality.quality_report(conn, partial_ts + 300 + 1800, CFG)  # once it has settled
    five = next(e for e in report["endpoints"] if e["endpoint"] == "5m")
    assert five["suspect"] == [{"ts": partial_ts, "n_items": 426, "median": 1486}]


def test_latest_task_recovers_clears_error_and_flags_403(caplog):
    conn = mem_db()
    statuses = iter([500, 500, 200, 403, 200])
    states = []
    clock = FakeClock(T, until=T + 15 + 30 + 60 + 15 + 1)

    def handler(request):
        state = db.get_poll_state(conn, "latest")
        states.append(None if state is None else (state["last_ok_at"], state["last_error"]))
        status = next(statuses)
        if status == 200:
            row = {"high": 235, "highTime": T, "low": 226, "lowTime": T}
            return httpx.Response(200, json={"data": {"2": row}})
        return httpx.Response(status, text="." if status == 403 else "oops")

    run(latest_task, handler, clock, conn)

    # Backoff doubles over consecutive failures and resets after a success; a success waits
    # out the normal 60 s interval.
    assert clock.sleeps == [15, 30, 60, 15, 60]
    assert states[0] is None
    assert states[1][0] is None and "HTTP 500" in states[1][1]
    assert states[3] == (T + 45, None)  # the 200 cleared the error
    assert states[4][0] == T + 45 and "HTTP 403" in states[4][1]
    final = db.get_poll_state(conn, "latest")
    assert (final["last_ok_at"], final["last_error"]) == (T + 120, None)
    rows = conn.execute("SELECT item_id, high, low, fetched_at FROM latest")
    assert [tuple(r) for r in rows] == [(2, 235, 226, T + 120)]
    problems = [(r.levelno, r.getMessage()) for r in caplog.records if r.levelno >= logging.WARNING]
    assert problems == [
        (logging.ERROR, "fetch_failed"),
        (logging.ERROR, "fetch_failed"),
        (logging.CRITICAL, "ua_blocked"),
    ]


def test_backfill_newest_first_retries_and_records_empty():
    conn = mem_db()
    now0 = H + 5 * 3600 + 7
    cfg = replace(CFG, backfill_5m_days=1, backfill_1h_start=H - 4 * 3600)
    planned = backfill_work(now0, {}, cfg)
    done = planned[10:15]  # fetched by an earlier run
    for period, ts in done:
        db.record_fetch(conn, period, ts, ts, 200, 1)
    empty = planned[3]
    fail_once = [planned[0]]
    seen = []

    def handler(request):
        key = endpoint_ts(request)
        seen.append(key)
        if key in fail_once:
            fail_once.remove(key)
            return httpx.Response(500, text="oops")
        return httpx.Response(200, json=payload(key[1], {} if key == empty else ONE))

    clock = FakeClock(now0, until=now0 + 100)  # stop at the rescan sleep
    run(lambda ing: backfill_task(ing, now0), handler, clock, conn, cfg)

    remaining = [w for w in planned if w not in done]
    assert seen == [remaining[0], *remaining]  # one failure: retried, not skipped
    assert clock.sleeps == [15, cfg.backfill_rescan_s]
    logged = {
        (r["endpoint"], r["ts"]): r["n_items"]
        for r in conn.execute("SELECT endpoint, ts, n_items FROM fetch_log")
    }
    assert set(logged) == set(planned)
    assert logged[empty] == 0  # old buckets are settled, so empty is final
    fetched = {p: {ts for prd, ts in logged if prd == p} for p in ("5m", "1h")}
    assert backfill_work(now0, fetched, cfg) == []
    assert db.get_poll_state(conn, "backfill")["last_error"] is None


def test_backfill_skips_a_stuck_bucket_and_the_rescan_heals_it(caplog):
    conn = mem_db()
    now0 = H + 5 * 3600 + 7
    cfg = replace(CFG, backfill_5m_days=1, backfill_1h_start=H - 4 * 3600)
    planned = backfill_work(now0, {}, cfg)
    stuck = planned[2]
    fails_left = [5]  # fails its 5 tries in the first pass, works on the rescan
    seen = []

    def handler(request):
        key = endpoint_ts(request)
        seen.append((clock.now, key))
        if key == stuck and fails_left[0]:
            fails_left[0] -= 1
            return httpx.Response(500, text="oops")
        return httpx.Response(200, json=payload(key[1], ONE))

    rescan_at = now0 + 15 + 30 + 60 + 120 + cfg.backfill_rescan_s
    clock = FakeClock(now0, until=rescan_at + 10)  # stop at the second rescan sleep
    run(lambda ing: backfill_task(ing, now0), handler, clock, conn, cfg)

    # (a) Five tries with backoff in between, then the rest of the list goes on.
    assert clock.sleeps == [15, 30, 60, 120, cfg.backfill_rescan_s, cfg.backfill_rescan_s]
    first = [k for t, k in seen if t < rescan_at]
    assert first == [*planned[:2], *[stuck] * 5, *planned[3:]]
    skipped = [r for r in caplog.records if r.getMessage() == "backfill_skipped"]
    assert [(r.levelno, r.fields["endpoint"], r.fields["ts"]) for r in skipped] == [
        (logging.CRITICAL, *stuck)
    ]
    assert "HTTP 500" in skipped[0].fields["error"]

    # (b) The rescan uses the current time: it takes the skipped bucket (not in fetch_log) and
    # every bucket that has left the live window since start-up, newest first, and nothing
    # still inside the window.
    second = [k for t, k in seen if t >= rescan_at]
    aged_out = {
        (p, ts)
        for p, ps in ingest.PERIOD_S.items()
        for ts in range(live_window_start(p, now0, cfg), live_window_start(p, rescan_at, cfg), ps)
    }
    assert set(second) == {stuck} | aged_out and len(aged_out) > 10
    assert second == sorted(second, key=lambda w: (w[0] != "1h", -w[1]))
    assert all(ts < live_window_start(p, rescan_at, cfg) for p, ts in second)
    logged = {(r["endpoint"], r["ts"]) for r in conn.execute("SELECT endpoint, ts FROM fetch_log")}
    assert logged == set(planned) | aged_out


def test_live_loop_hands_stuck_buckets_out_of_its_window(caplog):
    conn = mem_db()
    repolled = T - 300  # first fetch is suspect (1 item vs 10), every re-poll fails
    attempts = {repolled: 0}
    seen = []

    def handler(request):
        _, ts = endpoint_ts(request)
        seen.append((clock.now, ts))
        if ts == repolled:
            attempts[ts] += 1
            if attempts[ts] > 1:
                return httpx.Response(500, text="oops")
            return httpx.Response(200, json=payload(ts, ONE))
        if ts == T:
            return httpx.Response(500, text="oops")
        return httpx.Response(200, json=payload(ts, TEN))

    end = C + 4500  # T leaves the live window here
    clock = FakeClock(C - 1, until=end + 400)
    run(lambda ing: bucket_task(ing, "5m", clock.now), handler, clock, conn)

    # (c) Retries happen only while the bucket is inside the live window, never after.
    bad = [t for t, ts in seen if ts == T]
    assert len(bad) > 10 and all(T >= live_window_start("5m", t, CFG) for t in bad)
    assert max(bad) < end
    handed = [r for r in caplog.records if r.getMessage() == "bucket_handed_to_backfill"]
    assert [(r.fields["ts"], r.fields["failures"]) for r in handed] == [(T, len(bad))]
    fetched = {r["ts"] for r in conn.execute("SELECT ts FROM fetch_log WHERE endpoint = '5m'")}
    assert T not in fetched
    # ...and backfill's next pass takes it.
    assert ("5m", T) in backfill_work(end + 300, {"5m": fetched}, CFG)

    # A suspect bucket's re-poll that keeps failing is retried until it leaves the window, then
    # dropped;
    # its first copy stays in fetch_log, so backfill doesn't take it.
    repolls = [t for t, ts in seen if ts == repolled][1:]
    assert repolls[0] == T + 4200 and all(t < T + 4500 for t in repolls)
    dropped = [r for r in caplog.records if r.getMessage() == "bucket_repoll_dropped"]
    assert [(r.fields["ts"], r.fields["failures"]) for r in dropped] == [(repolled, len(repolls))]
    assert repolled in fetched


def test_mapping_task_uses_etag():
    conn = mem_db()
    sent = []

    def handler(request):
        sent.append(request.headers.get("If-None-Match"))
        if request.headers.get("If-None-Match") == 'W/"v1"':
            return httpx.Response(304)
        item = {"id": 2, "name": "Steel cannonball", "members": True, "limit": 11000}
        return httpx.Response(200, json=[item], headers={"ETag": 'W/"v1"'})

    clock = FakeClock(T, until=T + 86400 + 1)
    run(mapping_task, handler, clock, conn)

    assert sent == [None, 'W/"v1"']
    assert clock.sleeps == [86400, 86400]
    rows = conn.execute("SELECT item_id, buy_limit, updated_at FROM items")
    assert [tuple(r) for r in rows] == [(2, 11000, T)]
    state = db.get_poll_state(conn, "mapping")
    assert (state["last_ok_at"], state["etag"]) == (T + 86400, 'W/"v1"')


def test_retention_task_prunes_5m_only():
    conn = mem_db()
    now = T + 7
    cutoff = align_down(now - 30 * 86400, 300)
    for ts in (cutoff - 300, cutoff, cutoff + 300):
        db.upsert_buckets(conn, "5m", ts, [(1, 1.0, 1, 1.0, 1)])
        db.record_fetch(conn, "5m", ts, ts, 200, 1)
    db.upsert_buckets(conn, "1h", align_down(cutoff - 3600, 3600), [(1, 1.0, 1, 1.0, 1)])

    def handler(request):
        raise AssertionError("retention makes no requests")

    clock = FakeClock(now, until=now + 1)
    run(retention_task, handler, clock, conn)

    kept = [r[0] for r in conn.execute("SELECT DISTINCT ts FROM bucket_5m ORDER BY ts")]
    assert kept == [cutoff, cutoff + 300]
    assert conn.execute("SELECT count(*) FROM bucket_1h").fetchone()[0] == 1
    assert clock.sleeps == [86400]


def test_start_runs_every_task_and_cancels_cleanly():
    conn = mem_db()
    cfg = replace(CFG, backfill_5m_days=1, backfill_1h_start=int(time.time()) - 3 * 3600)

    def handler(request):
        endpoint, ts = endpoint_ts(request)
        if endpoint == "latest":
            return httpx.Response(200, json={"data": {}})
        if endpoint == "mapping":
            return httpx.Response(200, json=[{"id": 2, "name": "x", "members": True}])
        return httpx.Response(200, json=payload(ts, ONE))

    async def go():
        async with WikiClient(BASE, UA, transport=httpx.MockTransport(handler)) as client:
            tasks = ingest.start(Ingest(conn, client, cfg))
            await asyncio.sleep(0.3)
            for task in tasks:
                task.cancel()
            return tasks, await asyncio.gather(*tasks, return_exceptions=True)

    tasks, results = asyncio.run(go())
    assert sorted(t.get_name() for t in tasks) == [
        "ingest:1h",
        "ingest:5m",
        "ingest:backfill",
        "ingest:latest",
        "ingest:mapping",
        "ingest:retention",
    ]
    # Cancelled, or (backfill) finished; nothing died.
    assert all(r is None or isinstance(r, asyncio.CancelledError) for r in results)
    for endpoint in ("latest", "mapping", "5m", "1h", "retention"):
        assert db.get_poll_state(conn, endpoint)["last_ok_at"] is not None, endpoint
    assert conn.execute("SELECT count(*) FROM items").fetchone()[0] == 1


def test_after_hourly_runs_after_each_hourly_bucket_with_data_and_never_stops_the_loop(caplog):
    caplog.set_level(logging.INFO, logger="ge_advisor.ingest")
    conn = mem_db()
    calls = []

    async def hook():
        calls.append(clock.now)
        if len(calls) == 1:
            raise RuntimeError("scan failed")

    def handler(request):
        _, ts = endpoint_ts(request)
        return httpx.Response(200, json=payload(ts, ONE if ts != H + 3600 else {}))

    now0 = H + 3600 + 30
    clock = FakeClock(now0, until=now0 + 2 * 3600)

    async def go():
        async with WikiClient(BASE, UA, transport=httpx.MockTransport(handler)) as client:
            ing = Ingest(conn, client, CFG, clock=clock, sleep=clock.sleep, after_hourly=hook)
            try:
                await bucket_task(ing, "1h", now0)
            except Stop:
                pass

    asyncio.run(go())
    with_data = [
        ts
        for (ts,) in conn.execute("SELECT ts FROM fetch_log WHERE endpoint = '1h' AND n_items > 0")
    ]
    # Once per bucket that came back with data, none for the empty one (H + 1 h). The first hook
    # failed, was logged, and the loop went on.
    assert H + 3600 not in with_data and len(calls) == len(with_data) == 3
    assert any("after_hourly_failed" in r.getMessage() for r in caplog.records)
