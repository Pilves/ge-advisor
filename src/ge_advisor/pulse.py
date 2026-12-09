"""Data arrivals: the one place every feed reports "new data arrived" or "still alive".

Writers (all of them, so a reader can trust it is complete):
- ingest: `latest`, `5m`, `1h` after rows are stored, and their failures (`fail`);
- the integration endpoints: `snapshot` (GE Bridge state), `events` (its event log), `bank`
  (Bank Memory), `fu` (Flipping Utilities), each with `changed` false when the post only
  confirmed what was already stored;
- the collector's status reports (`report`), for the `stream` and `timer` links.

Readers:
- the page's event stream (web/stream.py): `subscribe` gets the topics that moved, `prices`
  (latest, 5m, 1h), `bridge` (snapshot, events, bank, fu: data the page shows changed) and `link`
  (contact without new data), so open pages refresh the moment data lands;
- the freshness views: each feed's arrivals over the last hour, its last failure and the
  collector links;
- caches keyed on "inputs changed": `changed_at(topic)` is when that topic last had new data.

In memory only, per app process: after a restart the history starts again, and the collector
reports again within its period. Thread-safe: ingest runs on the event loop, the integration
endpoints in the threadpool.
"""

import asyncio
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field

TOPICS = {
    "latest": "prices",
    "5m": "prices",
    "1h": "prices",
    "snapshot": "bridge",
    "events": "bridge",
    "bank": "bridge",
    "fu": "bridge",
    "stream": "link",
    "timer": "link",
}
WINDOW_S = 3600
# A link counts as up while its last good report is at most this many periods old (plus slack
# for one slow post), so one late heartbeat does not flip it.
LINK_PERIODS = 2
LINK_SLACK_S = 5


@dataclass
class Link:
    """A collector's last report. `at`: when it reported, `read_at`: when it last read the game
    PC, `since`: when its current session began (stream), `every`: its period in seconds."""

    ok: bool
    at: float
    every: int
    since: int | None = None
    read_at: float | None = None
    error: str | None = None
    error_at: float | None = None


@dataclass(eq=False)
class Subscriber:
    loop: asyncio.AbstractEventLoop
    wake: asyncio.Event
    topics: set[str] = field(default_factory=set)


class Pulse:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._arrivals: dict[str, deque[tuple[float, bool]]] = defaultdict(deque)
        self._errors: dict[str, tuple[float, str]] = {}
        self._links: dict[str, Link] = {}
        self._changed: dict[str, float] = {}
        self._subscribers: set[Subscriber] = set()

    # --- writers ---

    def record(self, feed: str, at: float, *, changed: bool = True) -> None:
        """`feed` delivered at `at`: new data, or (changed=False) a repeat of what is stored."""
        topic = TOPICS[feed] if changed else "link"
        with self._lock:
            arrivals = self._arrivals[feed]
            arrivals.append((at, changed))
            while arrivals and arrivals[0][0] < at - WINDOW_S:
                arrivals.popleft()
            if changed:
                self._changed[topic] = at
        self._notify(topic)

    def holding_preference_changed(self) -> None:
        """Refresh account recommendations without recording a game or market-feed arrival."""
        self._notify("bridge")

    def ignored_items_changed(self) -> None:
        self._notify("ignored")

    def fail(self, feed: str, at: float, error: str) -> None:
        with self._lock:
            self._errors[feed] = (at, error)

    def report(
        self,
        mode: str,
        at: float,
        *,
        ok: bool,
        every: int,
        read: bool,
        since: int | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            prior = self._links.get(mode)
            self._links[mode] = Link(
                ok=ok,
                at=at,
                every=every,
                since=since if ok else None,
                read_at=at if read else prior and prior.read_at,
                error=error if not ok else prior and prior.error,
                error_at=at if not ok else prior and prior.error_at,
            )
        if not ok:
            self.fail(mode, at, error or "down")
        self.record(mode, at, changed=False)

    # --- readers ---

    def arrivals(self, feed: str, since: float) -> list[tuple[float, bool]]:
        """(time, brought new data) for each arrival since `since`, oldest first."""
        with self._lock:
            return [a for a in self._arrivals.get(feed, ()) if a[0] >= since]

    def last_error(self, feed: str) -> tuple[float, str] | None:
        with self._lock:
            return self._errors.get(feed)

    def link(self, mode: str) -> Link | None:
        with self._lock:
            return self._links.get(mode)

    def link_up(self, mode: str, now: float) -> bool:
        link = self.link(mode)
        return bool(link and link.ok and now - link.at <= LINK_PERIODS * link.every + LINK_SLACK_S)

    def changed_at(self, topic: str) -> float | None:
        with self._lock:
            return self._changed.get(topic)

    # --- event-stream fan-out ---

    def subscribe(self) -> Subscriber:
        """Call on the event loop that will wait on `wake`."""
        sub = Subscriber(asyncio.get_running_loop(), asyncio.Event())
        with self._lock:
            self._subscribers.add(sub)
        return sub

    def unsubscribe(self, sub: Subscriber) -> None:
        with self._lock:
            self._subscribers.discard(sub)

    def take(self, sub: Subscriber) -> set[str]:
        """The topics that moved since the last take, and clear them."""
        with self._lock:
            topics, sub.topics = sub.topics, set()
        sub.wake.clear()
        return topics

    def _notify(self, topic: str) -> None:
        with self._lock:
            subscribers = list(self._subscribers)
            for sub in subscribers:
                sub.topics.add(topic)
        for sub in subscribers:
            try:
                sub.loop.call_soon_threadsafe(sub.wake.set)
            except RuntimeError:
                pass  # its loop has closed; the stream is ending
