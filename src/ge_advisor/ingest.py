"""Ingest tasks: /latest, live 5m/1h buckets, /mapping, backfill and 5m retention.

All tasks share one WikiClient, so live polls and backfill together respect the request spacing,
and one SQLite connection used only on the event-loop thread. The timing rules are pure functions
of `now`, so they are tested exhaustively; the async loops just apply them.
"""

import asyncio
import json
import logging
import sqlite3
import statistics
import sys
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime

from ge_advisor import db
from ge_advisor.config import Config
from ge_advisor.pulse import Pulse
from ge_advisor.wiki_api import Period, WikiAPIError, WikiClient

PERIOD_S: dict[Period, int] = {"5m": 300, "1h": 3600}

_BACKOFF_BASE_S = 15.0
_BACKOFF_CAP_S = 300.0
_RETENTION_EVERY_S = 86400
_BACKFILL_MAX_TRIES = 5
# Suspect detection: trailing window and the minimum history before a bucket can be judged.
TRAILING_N = 12
MIN_TRAILING = 3

log = logging.getLogger(__name__)


# --- scheduling (pure) --------------------------------------------------------------------


def align_down(t: float, period_s: int) -> int:
    return int(t // period_s) * period_s


def is_settled(period: Period, ts: int, now: float, cfg: Config) -> bool:
    return now >= ts + PERIOD_S[period] + cfg.settle_s


def _oldest_closing_within(period: Period, now: float, horizon_s: float) -> int:
    """Oldest bucket whose close is less than `horizon_s` before `now`."""
    p = PERIOD_S[period]
    return align_down(now - p - horizon_s, p) + p


def live_window_start(period: Period, now: float, cfg: Config) -> int:
    """Oldest bucket the live loop owns: one still settling or with a re-poll to come.

    Older buckets belong to backfill. The window reaches back to the last re-poll, so a restart
    doesn't drop it, plus one capped backoff, so a failing last re-poll still gets retries.
    """
    horizon = max((cfg.settle_s, *cfg.repoll_offsets_s)) + _BACKOFF_CAP_S
    return _oldest_closing_within(period, now, horizon)


def first_delay_s(period: Period, cfg: Config) -> int:
    return cfg.first_delay_5m_s if period == "5m" else cfg.first_delay_1h_s


def bucket_stale_after_s(period: Period, cfg: Config) -> int:
    return 2 * PERIOD_S[period] + first_delay_s(period, cfg) + 300


def first_fetch_at(period: Period, ts: int, cfg: Config) -> float:
    return ts + PERIOD_S[period] + first_delay_s(period, cfg)


def next_fetch_at(
    period: Period, ts: int, now: float, *, has_data: bool, suspect: bool, cfg: Config
) -> float | None:
    """When to fetch bucket `ts` again after an attempt at `now`; None means it is done.

    Before the bucket has shown data, an empty answer means "not published yet" and is retried until
    the bucket settles. Once it has data it is done, unless it looks partially published
    (`suspect`): then the re-poll offsets remain.
    """
    close = ts + PERIOD_S[period]
    if has_data:
        if not suspect:
            # Recon §8.3: complete buckets never changed on a re-read, so a re-poll is wasted.
            return None
        later = [close + o for o in cfg.repoll_offsets_s if close + o > now]
        return min(later, default=None)
    if is_settled(period, ts, now, cfg):
        return None
    return now + cfg.empty_retry_s


def initial_schedule(
    period: Period, now: float, fetched: dict[int, int], suspects: set[int], cfg: Config
) -> tuple[dict[int, float], set[int]]:
    """Live-loop state at start-up, from `fetched` = {ts: n_items} in fetch_log and the
    `suspects` among them.

    Covers every bucket from the live window start up to the open one: unfetched buckets get a first
    attempt (already due if they closed while the process was down), suspect fetched ones their
    remaining re-polls.
    """
    p = PERIOD_S[period]
    pending: dict[int, float] = {}
    has_data: set[int] = set()
    for ts in range(live_window_start(period, now, cfg), align_down(now, p) + 1, p):
        n_items = fetched.get(ts)
        if n_items is None:
            pending[ts] = first_fetch_at(period, ts, cfg)
        elif n_items > 0:
            nxt = next_fetch_at(period, ts, now, has_data=True, suspect=ts in suspects, cfg=cfg)
            if nxt is not None:
                pending[ts] = nxt
                has_data.add(ts)
    return pending, has_data


def backfill_start(period: Period, now: float, cfg: Config) -> int:
    p = PERIOD_S[period]
    if period == "5m":
        start = now - cfg.backfill_5m_days * 86400
    else:
        start = cfg.model_epoch if cfg.backfill_1h_start is None else cfg.backfill_1h_start
    # Data before the epoch comes from another source and is never modelled (CLAUDE.md).
    start = max(start, cfg.model_epoch)
    return -int(-start // p) * p  # align up


def expected_buckets(period: Period, now: float, cfg: Config) -> range:
    """Settled buckets that should be in fetch_log by `now`: the quality report's baseline."""
    stop = _oldest_closing_within(period, now, cfg.settle_s)
    return range(backfill_start(period, now, cfg), stop, PERIOD_S[period])


def backfill_work(
    now: float, fetched: dict[Period, set[int]], cfg: Config
) -> list[tuple[Period, int]]:
    """Missing buckets older than the live window: all 1h first, then 5m, each newest first.
    The screener needs `min_history_days` of 1h baseline before anything can pass, while it
    reads only the last hour of 5m (which the live loop already covers), so 1h goes first."""
    work = [
        (period, ts)
        for period, p in PERIOD_S.items()
        for ts in range(backfill_start(period, now, cfg), live_window_start(period, now, cfg), p)
        if ts not in fetched.get(period, ())
    ]
    return sorted(work, key=lambda w: (w[0] != "1h", -w[1]))


def backoff_s(failures: int) -> float:
    return min(_BACKOFF_CAP_S, _BACKOFF_BASE_S * 2 ** min(failures - 1, 10))


# --- suspect (partially published) buckets, shared with quality -----------------------------


def flag_suspects(counts: Iterable[tuple[int, int]], share: float) -> dict[int, float]:
    """`(ts, n_items)` in ts order -> `{ts: trailing median}` for buckets with fewer than
    `share` x the median item count of the previous TRAILING_N non-empty, non-suspect buckets."""
    flagged: dict[int, float] = {}
    trailing: list[int] = []
    for ts, n in counts:
        if n == 0:
            continue  # settled-empty is reported separately
        median = statistics.median(trailing) if len(trailing) >= MIN_TRAILING else None
        if median is not None and n < share * median:
            # Kept out of the trailing window, so a long outage can't drag the median down and
            # stop flagging itself.
            flagged[ts] = median
        else:
            trailing = [*trailing, n][-TRAILING_N:]
    return flagged


def suspect_medians(
    conn: sqlite3.Connection, period: str, since_ts: int, until_ts: int, share: float
) -> dict[int, float]:
    """`flag_suspects` over fetch_log for buckets in [since_ts, until_ts)."""
    # Warm up on the buckets before `since_ts`, so the first ones in range are judged too.
    warmup = 2 * TRAILING_N * PERIOD_S[period]
    rows = conn.execute(
        "SELECT ts, n_items FROM fetch_log WHERE endpoint = ? AND ts >= ? AND ts < ? ORDER BY ts",
        (period, since_ts - warmup, until_ts),
    )
    flagged = flag_suspects(((r["ts"], r["n_items"]) for r in rows), share)
    return {ts: median for ts, median in flagged.items() if ts >= since_ts}


# --- logging --------------------------------------------------------------------------------


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            # "time", not "ts": events carry the bucket start as `ts`.
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)
    # httpx logs every request at INFO; our own events already carry endpoint and ts.
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _log(level: int, event: str, exc_info: BaseException | None = None, **fields: object) -> None:
    log.log(level, event, exc_info=exc_info, extra={"fields": fields})


def _ms_since(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)


# --- tasks ----------------------------------------------------------------------------------


@dataclass
class Ingest:
    conn: sqlite3.Connection
    client: WikiClient
    cfg: Config
    clock: Callable[[], float] = time.time
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep
    # Runs once at start and after each hourly bucket fetched with data, so work fixed for the
    # hour (the screener's dip scan) is done before a page asks for it.
    after_hourly: Callable[[], Awaitable[object]] | None = None
    # Told of every stored fetch and every failure, so open pages refresh at once (pulse.py).
    pulse: Pulse | None = None


async def _after_hourly(ing: Ingest) -> None:
    try:
        await ing.after_hourly()
    except Exception as e:
        _log(logging.WARNING, "after_hourly_failed", exc_info=e)


def _on_error(ing: Ingest, endpoint: str, exc: Exception, failures: int) -> float:
    delay = backoff_s(failures)
    fields = {"endpoint": endpoint, "error": str(exc), "failures": failures, "retry_in_s": delay}
    if isinstance(exc, WikiAPIError) and exc.status == 403:
        _log(logging.CRITICAL, "ua_blocked", **fields, user_agent=ing.cfg.user_agent)
    elif isinstance(exc, WikiAPIError):
        _log(logging.ERROR, "fetch_failed", **fields)
    else:
        _log(logging.ERROR, "task_error", exc_info=exc, **fields)
    error = f"{type(exc).__name__}: {exc}"
    if ing.pulse is not None:
        ing.pulse.fail(endpoint, int(ing.clock()), error)
    try:
        db.set_poll_state(ing.conn, endpoint, error=error)
    except Exception as e:
        _log(logging.ERROR, "poll_state_write_failed", exc_info=e, endpoint=endpoint)
    return delay


async def _every(
    ing: Ingest, endpoint: str, interval_s: float, step: Callable[[Ingest], Awaitable[None]]
) -> None:
    failures = 0
    while True:
        started = ing.clock()
        try:
            await step(ing)
            failures = 0
            delay = started + interval_s - ing.clock()
        except Exception as e:
            failures += 1
            delay = _on_error(ing, endpoint, e, failures)
        await ing.sleep(max(0.0, delay))


async def _poll_latest(ing: Ingest) -> None:
    t0 = time.perf_counter()
    rows = await ing.client.latest()
    now = int(ing.clock())
    db.upsert_latest(ing.conn, rows, now)
    db.set_poll_state(ing.conn, "latest", ok_at=now)
    if ing.pulse is not None:
        ing.pulse.record("latest", now)
    _log(
        logging.INFO,
        "latest_fetched",
        endpoint="latest",
        n_items=len(rows),
        duration_ms=_ms_since(t0),
    )


async def _poll_mapping(ing: Ingest) -> None:
    t0 = time.perf_counter()
    state = db.get_poll_state(ing.conn, "mapping")
    rows, etag = await ing.client.mapping(state["etag"] if state else None)
    now = int(ing.clock())
    if rows is not None:
        db.upsert_items(ing.conn, rows, now)
    db.set_poll_state(ing.conn, "mapping", ok_at=now, etag=etag)
    _log(
        logging.INFO,
        "mapping_unchanged" if rows is None else "mapping_fetched",
        endpoint="mapping",
        n_items=None if rows is None else len(rows),
        duration_ms=_ms_since(t0),
    )


async def _prune_5m(ing: Ingest) -> None:
    now = int(ing.clock())
    cutoff = align_down(now - ing.cfg.retention_5m_days * 86400, PERIOD_S["5m"])
    deleted = db.prune_5m(ing.conn, cutoff)
    db.set_poll_state(ing.conn, "retention", ok_at=now)
    _log(logging.INFO, "retention_pruned", endpoint="5m", ts=cutoff, deleted=deleted)


async def latest_task(ing: Ingest) -> None:
    await _every(ing, "latest", ing.cfg.latest_poll_s, _poll_latest)


async def mapping_task(ing: Ingest) -> None:
    await _every(ing, "mapping", ing.cfg.mapping_refresh_s, _poll_mapping)


async def retention_task(ing: Ingest) -> None:
    await _every(ing, "retention", _RETENTION_EVERY_S, _prune_5m)


async def _fetch_live_bucket(
    ing: Ingest, period: Period, ts: int, has_data: set[int]
) -> float | None:
    t0 = time.perf_counter()
    _, rows = await ing.client.bucket(period, ts)
    now = ing.clock()
    seen = ts in has_data
    inserted = revised = 0
    if rows:
        inserted, revised = db.upsert_buckets(
            ing.conn, period, ts, rows, fetched_at=int(now), repolled=seen
        )
        has_data.add(ts)
        # Prices and coverage are committed together before suspect classification.
    suspect = ts in has_data and ts in suspect_medians(
        ing.conn, period, ts, ts + PERIOD_S[period], ing.cfg.suspect_share
    )
    nxt = next_fetch_at(period, ts, now, has_data=ts in has_data, suspect=suspect, cfg=ing.cfg)

    if rows:
        level, event = logging.INFO, "bucket_repolled" if seen else "bucket_fetched"
    elif seen:
        # Keep the data we have and its fetch_log row; an empty copy can't be better than it.
        level, event = logging.WARNING, "bucket_went_empty"
    elif nxt is None:
        db.record_fetch(ing.conn, period, ts, int(now), 200, 0)
        level, event = logging.WARNING, "bucket_settled_empty"
    else:
        level, event = logging.DEBUG, "bucket_not_ready"
    db.set_poll_state(ing.conn, period, ok_at=int(now))
    if rows and ing.pulse is not None:
        ing.pulse.record(period, int(now))
    _log(
        level,
        event,
        endpoint=period,
        ts=ts,
        n_items=len(rows),
        inserted=inserted,
        revised=revised,
        suspect=suspect,
        duration_ms=_ms_since(t0),
    )
    if period == "1h" and rows and ing.after_hourly is not None:
        await _after_hourly(ing)
    return nxt


async def bucket_task(ing: Ingest, period: Period, now0: float) -> None:
    """Live loop for one period.

    It owns the buckets from `live_window_start(now)` on; backfill owns the older ones. `now0`
    must be the instant backfill_task got, so that at start-up the two split the buckets with no
    gap. Later the live loop never fetches a bucket that has left its window: a never-fetched one
    is handed to backfill's next rescan, a pending re-poll is dropped.
    """
    p = PERIOD_S[period]
    window = live_window_start(period, now0, ing.cfg)
    fetched = {
        r["ts"]: r["n_items"]
        for r in ing.conn.execute(
            "SELECT ts, n_items FROM fetch_log WHERE endpoint = ? AND ts >= ?", (period, window)
        )
    }
    suspects = set(
        suspect_medians(ing.conn, period, window, align_down(now0, p) + p, ing.cfg.suspect_share)
    )
    pending, has_data = initial_schedule(period, now0, fetched, suspects, ing.cfg)
    horizon = align_down(now0, p)
    failures: dict[int, int] = {}
    while True:
        now = ing.clock()
        # The open bucket is always scheduled, so `pending` is never empty.
        for ts in range(horizon + p, align_down(now, p) + 1, p):
            pending[ts] = first_fetch_at(period, ts, ing.cfg)
        horizon = max(horizon, align_down(now, p))
        ts = min(pending, key=pending.__getitem__)
        if pending[ts] > now:
            await ing.sleep(pending[ts] - now)
            continue
        if ts < live_window_start(period, now, ing.cfg):
            # Only a bucket that kept failing gets here. Dropping it bounds live retries in a
            # long outage, and keeps backfill (which takes exactly these buckets) the only owner.
            _log(
                logging.WARNING,
                "bucket_repoll_dropped" if ts in has_data else "bucket_handed_to_backfill",
                endpoint=period,
                ts=ts,
                failures=failures.pop(ts, 0),
            )
            del pending[ts]
            has_data.discard(ts)
            continue
        try:
            nxt = await _fetch_live_bucket(ing, period, ts, has_data)
        except Exception as e:
            # Back off this bucket only. Retrying it at the head of the queue would starve every
            # newer bucket, and fresh buckets are what the screener needs.
            failures[ts] = failures.get(ts, 0) + 1
            pending[ts] = ing.clock() + _on_error(ing, period, e, failures[ts])
            continue
        failures.pop(ts, None)
        if nxt is None:
            del pending[ts]
            has_data.discard(ts)
        else:
            pending[ts] = nxt


async def _fetch_backfill_bucket(ing: Ingest, period: Period, ts: int) -> None:
    t0 = time.perf_counter()
    _, rows = await ing.client.bucket(period, ts)
    now = int(ing.clock())
    inserted, revised = db.upsert_buckets(ing.conn, period, ts, rows, fetched_at=now)
    # Backfill only asks for buckets older than the live window, which are settled, so an empty
    # answer is final.
    db.set_poll_state(ing.conn, "backfill", ok_at=now)
    _log(
        logging.INFO,
        "backfill_fetched",
        endpoint=period,
        ts=ts,
        n_items=len(rows),
        inserted=inserted,
        revised=revised,
        duration_ms=_ms_since(t0),
    )


async def _backfill_pass(ing: Ingest, now: float) -> None:
    fetched: dict[Period, set[int]] = {
        period: {
            r["ts"]
            for r in ing.conn.execute("SELECT ts FROM fetch_log WHERE endpoint = ?", (period,))
        }
        for period in PERIOD_S
    }
    work = backfill_work(now, fetched, ing.cfg)
    counts = {period: sum(w[0] == period for w in work) for period in PERIOD_S}
    _log(logging.INFO, "backfill_planned", **{f"n_{k}": v for k, v in counts.items()})
    skipped = 0
    for period, ts in work:
        for failures in range(1, _BACKFILL_MAX_TRIES + 1):
            try:
                await _fetch_backfill_bucket(ing, period, ts)
                break
            except Exception as e:
                delay = _on_error(ing, "backfill", e, failures)
                if failures == _BACKFILL_MAX_TRIES:
                    # Leave it out of fetch_log: it stays a gap in the quality report, and the
                    # next rescan tries it again, instead of one bad bucket blocking the rest.
                    skipped += 1
                    _log(
                        logging.CRITICAL,
                        "backfill_skipped",
                        endpoint=period,
                        ts=ts,
                        failures=failures,
                        error=str(e),
                    )
                else:
                    await ing.sleep(delay)
    _log(logging.INFO, "backfill_done", n_buckets=len(work), skipped=skipped)


async def backfill_task(ing: Ingest, now0: float) -> None:
    now = now0
    while True:
        await _backfill_pass(ing, now)
        await ing.sleep(ing.cfg.backfill_rescan_s)
        # The current time: buckets that have left the live window since are backfill's now.
        now = ing.clock()


def _log_task_exit(task: asyncio.Task) -> None:
    if task.cancelled():
        return
    if (exc := task.exception()) is not None:
        _log(logging.CRITICAL, "task_died", exc_info=exc, task=task.get_name())


def start(ing: Ingest) -> list[asyncio.Task]:
    now0 = ing.clock()
    coros = [
        ("latest", latest_task(ing)),
        ("5m", bucket_task(ing, "5m", now0)),
        ("1h", bucket_task(ing, "1h", now0)),
        ("mapping", mapping_task(ing)),
        ("backfill", backfill_task(ing, now0)),
        ("retention", retention_task(ing)),
    ]
    if ing.after_hourly is not None:
        coros.append(("after_hourly", _after_hourly(ing)))
    tasks = []
    for name, coro in coros:
        task = asyncio.create_task(coro, name=f"ingest:{name}")
        task.add_done_callback(_log_task_exit)
        tasks.append(task)
    return tasks
