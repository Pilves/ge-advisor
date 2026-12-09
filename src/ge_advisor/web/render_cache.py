"""Cockpit results computed once per input change and served from memory.

A request names the cockpit parts it shows (sections and the page's extras) for one query. One
worker thread computes them on a connection of its own, publishing each part as soon as it is
ready, and the latest result per query is kept. A result is current while nothing has been
committed to the database since it was read and its clock is close enough to the request's:

- Any commit counts, whoever made it (ingest, GE Bridge posts, the trade log, recording what
  was shown): a watcher thread reads `PRAGMA data_version` on a connection of its own, which
  changes whenever another connection commits. A result carries the version read just before
  its read transaction began, so it is never labelled newer than the data it read.
- The clock: the policy's `max_age_s` (0: the same second only), and never past the moment the
  result's time-derived state flips (the compute function says when: prices turning stale, the
  bridge snapshot ageing out, the next 5-minute boundary).

With a nonzero `max_age_s` the worker also recomputes, in the background, the parts requested
within `hot_s` as soon as the data changes or a result expires, so a request rarely finds nothing
current. When it does, it waits up to the policy's `wait_s` and then gets the previous result
marked as not fresh (a section request then answers "no change yet"). With no previous result it
waits.

Ahead of requests the worker recomputes only what someone is waiting for: a part whose newest
computation was served (or preloaded), or any part after the market or the account's `content`
changed. An account-only commit that repeats the same content (a GE Bridge heartbeat)
leaves all parts to be computed when next asked for; it still makes
every earlier result not current, so nothing is served as fresh that was read before it.

With no policy, or without start() (an app used without its lifespan), nothing is kept: every
request computes on its own thread, as before.
"""

import itertools
import logging
import queue
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field

from ge_advisor import db
from ge_advisor.config import Config

log = logging.getLogger(__name__)

Compute = Callable[[dict, tuple[str, ...], int], Iterator[tuple[str, object]]]
EXPIRES = "expires"  # the compute function's first item: the first second the result may differ
NO_RESULT_TIMEOUT_S = 120.0  # a request with nothing to show waits at most this long
DEFAULT_PAGE = ("strip", "sell", "page", "daylow", "bank", "buy")


@dataclass(frozen=True)
class Policy:
    """How old a result may be when served, and what the worker does on its own."""

    max_age_s: int = 0  # serve a result computed up to this many seconds before the request
    wait_s: float | None = None  # wait this long for a newer result, else serve the previous
    previous_s: int = 600  # ...but never one computed longer ago than this
    warm: bool = False  # compute the default page at start-up and keep it current
    hot_s: float = 600.0  # keep refreshing parts requested within this many seconds
    retry_s: float = 30.0  # after a failed computation, refresh that query on demand only
    max_keys: int = 8  # queries kept (the default page, the checklist modes, what-if plans)
    poll_s: float = 0.25  # how often the watcher looks for commits


# The app in production: up to a minute of clock on unchanged data, 0.2 s of patience.
PRODUCTION = Policy(max_age_s=60, wait_s=0.2, warm=True)


@dataclass(frozen=True)
class Served:
    value: object
    computed_at: int  # the clock the part was computed at
    fresh: bool  # False: a newer result is being computed
    generation: int


@dataclass(eq=False)
class _Gen:
    """One computation of some parts of one query."""

    seq: int
    query: dict
    names: tuple[str, ...]
    now: int
    version: int | None = None  # set when the worker starts it
    expires: int | None = None
    parts: dict = field(default_factory=dict)
    done: bool = False
    error: BaseException | None = None

    def has(self, names) -> bool:
        return all(n in self.parts for n in names)

    def served(self, names, fresh: bool) -> dict[str, Served]:
        return {n: Served(self.parts[n], self.now, fresh, self.seq) for n in names}


@dataclass(eq=False)
class _Slot:
    gens: list[_Gen] = field(default_factory=list)
    hot: dict[str, float] = field(default_factory=dict)  # part -> last requested (monotonic)
    always: tuple[str, ...] = ()  # parts kept current whether requested or not
    failed: float = -1e9  # when a computation of this query last failed (monotonic)
    queued: dict[str, float] = field(default_factory=dict)  # part -> last queued (monotonic)
    basis: dict[str, tuple] = field(default_factory=dict)  # part -> _Watcher.changes when queued


class StoreChangedError(RuntimeError):
    """A running render cache cannot follow a replaced or removed SQLite file."""


class _Watcher:
    """A thread owning one read-only connection that answers PRAGMA data_version.

    `content(conn)` returns the game state and the last heartbeat separately. A change in game
    state counts in `changes`; a heartbeat on its own only invalidates existing results."""

    def __init__(
        self,
        cfg: Config,
        poll_s: float,
        on_change: Callable[[], None],
        content: Callable | None = None,
    ):
        self._cfg, self._poll_s, self._on_change = cfg, poll_s, on_change
        self._content = content
        self.changes = (0, 0)
        self.last_repeat = float("-inf")
        self._identities = self._store_ids()
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._ready: Future = Future()
        self._thread = threading.Thread(target=self._run, name="render-watcher", daemon=True)

    def _store_ids(self) -> tuple:
        try:
            paths = (db.account_path(self._cfg), self._cfg.db_path)
            return tuple((stat.st_dev, stat.st_ino) for stat in (p.stat() for p in paths))
        except OSError as exc:
            raise StoreChangedError("Account or market storage became unavailable") from exc

    def check_files(self) -> None:
        if self._store_ids() != self._identities:
            raise StoreChangedError("Account or market storage was replaced; restart the app")

    def start(self) -> None:
        self._thread.start()
        self._ready.result(timeout=30)

    def stop(self, *, wait: bool = False) -> None:
        self._q.put(None)
        self._thread.join(timeout=None if wait else 10)

    def version(self) -> int:
        self.check_files()
        answer: Future = Future()
        self._q.put(answer)
        return answer.result(timeout=30)

    def _run(self) -> None:
        try:
            conn = db.account_connection(self._cfg)
            conn.execute("PRAGMA query_only=ON")
            self.check_files()
        except BaseException as e:
            self._ready.set_exception(e)
            return
        self._ready.set_result(None)
        last = None
        version = 0
        state = heartbeat = None
        try:
            while True:
                try:
                    item = self._q.get(timeout=self._poll_s)
                except queue.Empty:
                    item = False
                if item is None:
                    return
                try:
                    tokens = (
                        conn.execute("PRAGMA main.data_version").fetchone()[0],
                        conn.execute("PRAGMA market.data_version").fetchone()[0],
                    )
                    if self._content is not None and (last is None or tokens[0] != last[0]):
                        try:
                            with conn:
                                conn.execute("BEGIN")
                                observed, observed_heartbeat = self._content(conn)
                        except sqlite3.Error:
                            observed, observed_heartbeat = object(), None  # force a refresh
                except Exception as e:
                    if isinstance(item, Future):
                        item.set_exception(e)
                    continue
                if tokens != last:
                    version += 1
                    if last is not None:
                        market, account = self.changes
                        if tokens[0] != last[0] and (self._content is None or observed != state):
                            account += 1
                        elif tokens[1] == last[1] and observed_heartbeat != heartbeat:
                            # A heartbeat creates no new work ahead.
                            # An explicit request still gets a computation at the new version.
                            self.last_repeat = time.monotonic()
                        self.changes = (market + (tokens[1] != last[1]), account)
                        self._on_change()
                    if self._content is not None and (last is None or tokens[0] != last[0]):
                        state, heartbeat = observed, observed_heartbeat
                    last = tokens
                if isinstance(item, Future):
                    item.set_result(version)
        finally:
            conn.close()


class RenderCache:
    def __init__(
        self,
        compute: Compute,
        clock: Callable[[], float],
        policy: Policy | None,
        order: tuple[str, ...] = (),
        content: Callable | None = None,
    ):
        """`compute(query, names, now)` yields (EXPIRES, ts) first and then (name, value) for
        each name, on one read transaction. `order` is the order parts are computed in (cheap
        first, so they are current soonest); names not in it come last. `content(conn)` returns
        (account state, heartbeat timestamp). Without it every account commit triggers refresh.
        With no `policy` the cache stays off."""
        self.compute, self.clock, self.policy = compute, clock, policy
        self._content = content
        self._rank = {name: i for i, name in enumerate(order)}
        self._cond = threading.Condition()
        self._slots: OrderedDict[tuple, _Slot] = OrderedDict()
        self._jobs: list = []  # a _Gen to compute or a callable to run, in order
        self._running = False
        self._stopping = False
        self._changed = False
        self._seq = itertools.count(1)
        self._previous_cutoff = 0
        self._watcher: _Watcher | None = None
        self._thread: threading.Thread | None = None

    # --- lifecycle ---

    def start(self, cfg: Config, warm: Callable[[], object] | None = None) -> None:
        """Start the watcher and the worker (not without a policy). With the policy's `warm`, the
        worker first runs `warm` (compiling templates and the like), then the default page."""
        if self.policy is None:
            return
        self._watcher = _Watcher(cfg, self.policy.poll_s, self._data_changed, self._content)
        self._watcher.start()
        self._stopping = False
        self._thread = threading.Thread(target=self._work, name="render-worker", daemon=True)
        self._thread.start()
        if self.policy.warm:
            if warm is not None:
                self.run(warm)
            with self._cond:
                slot = self._slot(())
                slot.always = DEFAULT_PAGE
                self._queue(slot, {}, (), int(self.clock()))

    def prime(self) -> None:
        """Prepare the default page once. With no future visits it ages out like a real request."""
        if self._thread is None:
            return
        with self._cond:
            slot = self._slot(())
            slot.hot.update(dict.fromkeys(DEFAULT_PAGE, time.monotonic()))
            self._queue(slot, {}, DEFAULT_PAGE, int(self.clock()))

    def stop(self, *, wait: bool = False) -> None:
        with self._cond:
            self._stopping = True
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=None if wait else 60)
        if self._watcher is not None:
            self._watcher.stop(wait=wait)
        self._thread = self._watcher = None
        with self._cond:
            self._slots.clear()
            self._jobs.clear()

    def run(self, fn: Callable, *args) -> Future:
        """Run `fn(*args)` on the worker thread, in turn with the computations (ingest's hourly
        warm-up), so the two never compete; on a thread of its own when there is no worker."""
        done: Future = Future()

        def call() -> None:
            if not done.set_running_or_notify_cancel():
                return
            try:
                done.set_result(fn(*args))
            except Exception as e:
                log.warning("render_job_failed", exc_info=e)
                done.set_exception(e)

        if self._thread is None:
            threading.Thread(target=call, name="render-job", daemon=True).start()
            return done
        with self._cond:
            self._jobs.append(call)
            self._cond.notify_all()
        return done

    # --- requests ---

    def forget_previous(self) -> None:
        """After a player changes what may be suggested, no older computation may be a fallback."""
        with self._cond:
            self._previous_cutoff = next(self._seq)
            self._cond.notify_all()

    def preload(self, query: dict, names: tuple[str, ...], now: int) -> None:
        """Keep these parts hot and queue missing work. A real GET can join the same generation."""
        watcher = self._watcher
        if watcher is None:
            return
        version = watcher.version()
        with self._cond:
            if self._stopping:
                return
            slot = self._slot(_key(query))
            touched = time.monotonic()
            slot.hot.update(dict.fromkeys(names, touched))
            if touched - slot.failed >= self.policy.retry_s:
                self._target(slot, query, names, version, now)

    def get(
        self, query: dict, names: tuple[str, ...], now: int, *, wait: bool | float = False
    ) -> dict[str, Served]:
        """The parts `names` of `query` for a request at `now`, all from one computation:
        current ones when there are, else (after the policy's wait, `wait` seconds, or with
        `wait=True` all of it) the newest ones computed, marked not fresh."""
        if self._thread is None:
            gen = _Gen(next(self._seq), dict(query), self._ordered(names), now)
            for name, value in self.compute(gen.query, gen.names, now):
                if name != EXPIRES:
                    gen.parts[name] = value
            return gen.served(names, True)
        patience = None if wait is True else float(wait) if wait else self.policy.wait_s
        start = time.monotonic()
        with self._cond:
            slot = self._slot(_key(query))
            for name in names:
                slot.hot[name] = start
        target = None
        while True:
            # Recheck both files after a wake. A commit can land while a worker is still
            # publishing its previous snapshot. Ask outside the lock used by the watcher.
            version = self._watcher.version()
            with self._cond:
                if self._stopping:
                    raise RuntimeError("render cache is stopping")
                if target is not None and target.error is not None:
                    raise target.error
                target = self._target(slot, query, names, version, now)
                if target.has(names):
                    return target.served(names, True)
                previous = next(
                    (
                        g
                        for g in reversed(slot.gens)
                        if g.seq > self._previous_cutoff
                        and g.has(names)
                        and 0 <= now - g.now <= self.policy.previous_s
                    ),
                    None,
                )
                limit = NO_RESULT_TIMEOUT_S if previous is None or patience is None else patience
                left = limit - (time.monotonic() - start)
                if left <= 0:
                    if previous is None:
                        raise TimeoutError("no cockpit result within the time limit")
                    return previous.served(names, False)
                self._cond.wait(left)

    def settle(self, timeout: float = 120.0) -> None:
        """Wait until the worker is idle and, when it refreshes on its own, every part requested
        lately is current (tests and the identity harness: a response is then the fresh result,
        not the updating one)."""
        if self._thread is None:
            return
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            version, now = self._watcher.version(), int(self.clock())
            with self._cond:
                idle = not self._jobs and not self._running
                if idle and not self._stale_hot(version, now):
                    return
                self._changed = True  # look again now rather than at the next poll
                self._cond.notify_all()
                self._cond.wait(0.02)
        raise TimeoutError("render cache did not settle")

    # --- internals (callers hold self._cond) ---

    def _slot(self, key: tuple) -> _Slot:
        slot = self._slots.get(key)
        if slot is None:
            slot = self._slots[key] = _Slot()
        self._slots.move_to_end(key)
        evictable = [k for k, s in self._slots.items() if not s.always and k != key]
        for old in evictable[: max(0, len(self._slots) - self.policy.max_keys)]:
            del self._slots[old]
        return slot

    def _ordered(self, names) -> tuple[str, ...]:
        return tuple(sorted(set(names), key=lambda n: (self._rank.get(n, len(self._rank)), n)))

    def _current(self, gen: _Gen, version: int, now: int) -> bool:
        """Whether `gen` may answer a request that saw `version` at `now`. A computation that
        started at a later data version than the request saw is at least as new as it."""
        return (
            gen.error is None
            and (gen.version is None or gen.version >= version)
            and gen.now <= now <= gen.now + self.policy.max_age_s
            and (gen.expires is None or now < gen.expires)
        )

    def _target(self, slot: _Slot, query: dict, names, version: int, now: int) -> _Gen:
        """A current or pending computation covering `names`, else a new one queued."""
        for gen in reversed(slot.gens):
            if set(names) <= set(gen.names) and self._current(gen, version, now):
                slot.hot.update(dict.fromkeys(names, time.monotonic()))  # asked for since queued
                return gen
        return self._queue(slot, query, names, now)

    def _queue(self, slot: _Slot, query: dict, names, now: int) -> _Gen:
        """Queue a computation of `names` and the slot's other parts worth computing (_hot)."""
        gen = _Gen(next(self._seq), dict(query), self._ordered((*names, *self._hot(slot))), now)
        queued, basis = time.monotonic(), self._watcher.changes
        for name in gen.names:
            slot.queued[name] = queued
            slot.basis[name] = basis
        for name in names:  # the caller asking for them will see this computation
            slot.hot[name] = queued
        slot.gens.append(gen)
        self._jobs.append(gen)
        self._cond.notify_all()
        return gen

    def _hot(self, slot: _Slot) -> list[str]:
        """Parts requested within hot_s (or always kept) that someone is waiting for: never
        queued, requested or preloaded since they were last queued, or queued before the market
        or the account's content last changed."""
        horizon = time.monotonic() - self.policy.hot_s
        recent = dict.fromkeys([*slot.always, *(n for n, t in slot.hot.items() if t >= horizon)])
        changes = self._watcher.changes
        return [
            n
            for n in recent
            if n not in slot.queued
            or slot.hot.get(n, float("-inf")) >= max(slot.queued[n], self._watcher.last_repeat)
            or slot.basis.get(n) != changes
        ]

    def _stale_hot(self, version: int, now: int) -> list[tuple[tuple, _Slot]]:
        """(key, slot) of the slots with a part worth computing (_hot) that no current or pending
        computation covers; none while the policy serves only same-second results (refreshing
        ahead is wasted)."""
        if not self.policy.max_age_s:
            return []
        out = []
        recent_failure = time.monotonic() - self.policy.retry_s
        for key, slot in self._slots.items():
            hot = set(self._hot(slot))
            covered = set().union(*(g.names for g in slot.gens if self._current(g, version, now)))
            if hot and slot.failed < recent_failure and not hot <= covered:
                out.append((key, slot))
        return out

    def _data_changed(self) -> None:
        with self._cond:
            self._changed = True
            self._cond.notify_all()

    # --- the worker ---

    def _work(self) -> None:
        while True:
            with self._cond:
                if self._stopping:
                    return
                self._changed = False  # a change from here on wakes the wait below
            try:
                version, now = self._watcher.version(), int(self.clock())
            except StoreChangedError:
                with self._cond:
                    self._cond.wait(timeout=self.policy.poll_s)
                continue
            with self._cond:
                if self._stopping:
                    return
                if not self._jobs:
                    for key, slot in self._stale_hot(version, now):
                        self._queue(slot, dict(key), (), now)
                if not self._jobs:
                    self._cond.wait_for(lambda: self._changed or self._jobs or self._stopping, 1.0)
                    continue
                job = self._jobs.pop(0)
                self._running = True
            try:
                if isinstance(job, _Gen):
                    self._execute(job)
                else:
                    job()
            finally:
                with self._cond:
                    self._running = False
                    self._cond.notify_all()

    def _execute(self, gen: _Gen) -> None:
        # Read before the computation's read transaction begins, so the label is never newer
        # than the data the result is computed from.
        t0 = time.perf_counter()
        try:
            version = self._watcher.version()
            with self._cond:
                gen.version = version
            # A queued computation can start after a GE Bridge save stamped later than its
            # request: computed at the request's clock it would read that save as from the future,
            # so not fresh. Compute at the clock the read starts at; `gen.now` stays its label.
            now = max(gen.now, int(self.clock()))
            for name, value in self.compute(gen.query, gen.names, now):
                with self._cond:
                    if name == EXPIRES:
                        gen.expires = max(value, now + 1)
                    else:
                        gen.parts[name] = value
                    self._cond.notify_all()
        except Exception as e:
            log.warning(
                "cockpit_compute_failed", exc_info=e, extra={"fields": {"names": gen.names}}
            )
            with self._cond:
                gen.error = e
                if slot := self._slots.get(_key(gen.query)):
                    slot.failed = time.monotonic()
        finally:
            with self._cond:
                gen.done = True
                slot = self._slots.get(_key(gen.query))
                if slot is not None:
                    # Keep what is still queued or running and, for each part, the newest
                    # finished result: a computation of a few parts does not drop the others.
                    newest = {
                        name: g for g in slot.gens if g.done and g.error is None for name in g.names
                    }
                    kept = set(newest.values())
                    slot.gens = [g for g in slot.gens if not g.done or g in kept]
                self._cond.notify_all()
        log.info(
            "cockpit_computed",
            extra={
                "fields": {
                    "query": gen.query,
                    "names": gen.names,
                    "now": gen.now,
                    "duration_ms": round((time.perf_counter() - t0) * 1000),
                }
            },
        )


def _key(query: dict) -> tuple:
    return tuple(sorted(query.items()))
