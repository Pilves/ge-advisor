"""How fresh each feed is: when it last synced, when the next sync is due, and when it is stale.

States: fresh; late (past the expected next sync); stale (old enough that the page changes
behaviour, at the thresholds the code already applies: `ingest.bucket_stale_after_s` for the
5-minute and hourly buckets, three polls for /latest as /healthz judges it, and
`ge_bridge.MAX_AGE` for the game state). Logged out has no stale point: the page then plans from
the account as last seen on purpose.

The functions up to `read` are pure; `read` gathers their inputs from the database and the pulse
(the collector links). Times are unix seconds on the server's clock.
"""

import sqlite3
from dataclasses import dataclass

from ge_advisor import db, ge_bridge, ge_events, quality
from ge_advisor.config import Config
from ge_advisor.ingest import PERIOD_S, bucket_stale_after_s, first_delay_s
from ge_advisor.pulse import Pulse

# Slack past an expected sync before it counts as late: one request or one collector run (the
# timer's runs took 4.2 s median and 8.6 s at p90 on 2026-11-18).
GRACE_S = 10
# deploy/ge-advisor-fu.timer's period: the game state's cadence when the stream is down and no
# collector has reported yet.
TIMER_PERIOD_S = 60
FRESH, LATE, STALE, NONE = "fresh", "late", "stale", "none"
SEVERITY = {NONE: 0, FRESH: 1, LATE: 2, STALE: 3}


@dataclass(frozen=True)
class Feed:
    """One feed. `synced`: when it last arrived; `data_at`: when its data is from (a bucket's
    start, the plugin's observation); `due`: when the next arrival is expected; `late_at` and
    `stale_at`: past these it is late or stale (None: never)."""

    key: str
    synced: int | None
    data_at: int | None
    due: int | None
    late_at: int | None
    stale_at: int | None

    def state(self, now: float) -> str:
        if self.synced is None:
            return NONE
        if self.stale_at is not None and now > self.stale_at:
            return STALE
        if self.late_at is not None and now > self.late_at:
            return LATE
        return FRESH


def latest_feed(last_ok: int | None, poll_s: int) -> Feed:
    if last_ok is None:
        return Feed("latest", None, None, None, None, None)
    due = last_ok + poll_s
    return Feed("latest", last_ok, last_ok, due, due + GRACE_S, last_ok + 3 * poll_s)


def bucket_feed(period: str, newest: int | None, fetched_at: int | None, cfg: Config) -> Feed:
    """The newest usable bucket starting at `newest`, fetched at `fetched_at`. The next one is
    due at its first fetch; it is late after one empty retry more."""
    if newest is None:
        return Feed(period, None, None, None, None, None)
    due = newest + 2 * PERIOD_S[period] + first_delay_s(period, cfg)
    return Feed(
        period,
        fetched_at if fetched_at is not None else newest + PERIOD_S[period],
        newest,
        due,
        due + cfg.empty_retry_s + GRACE_S,
        newest + bucket_stale_after_s(period, cfg),
    )


def game_feed(ge: dict | None, contact: int | None, every: int) -> Feed:
    """GE Bridge's state as the page uses it (`ge_bridge.load`). `contact`: when the game PC was
    last heard from; `every`: the collector's period. Stale exactly when `ge["fresh"]` turns
    false for a logged-in snapshot."""
    if ge is None:
        return Feed("game", None, None, None, None, None)
    synced = max(ge["checked_at"], contact or 0)
    due = synced + every
    stale_at = (
        min(ge["saved_at"], ge["checked_at"]) + ge_bridge.MAX_AGE if ge["logged_in"] else None
    )
    return Feed("game", synced, ge["saved_at"], due, due + GRACE_S, stale_at)


def worst(feeds: list[Feed], now: float) -> Feed:
    """The feed in the worst state; among equals the first."""
    return max(feeds, key=lambda f: SEVERITY[f.state(now)])


def earliest(times: list[int | None]) -> int | None:
    """When the first of several feeds turns late (or stale): a combined entry is as late as its
    latest feed."""
    return min((t for t in times if t is not None), default=None)


def strip_view(prices: list[Feed], game: Feed, ge: dict | None, now: float):
    """What the status strip shows: one entry for prices, one for the game, and an alert per
    stale feed saying what the page does about it. `prices` is ordered 5m, latest, 1h: the
    5-minute buckets are what Buy now reads, so their state leads among equals."""
    shown = worst(prices, now)
    state = shown.state(now)
    if state in (FRESH, NONE):
        # All fresh: the age is the last /latest poll, the most frequent price sync.
        shown = next((f for f in prices if f.key == "latest" and f.synced), shown)
    labels = {"5m": "Prices", "latest": "Latest trades", "1h": "Hourly prices"}
    price_entry = {
        "label": "Prices" if state in (FRESH, NONE) else labels[shown.key],
        # Buckets age from their start, as Buy now's "Prices are N m old"; polls from the poll.
        "since": shown.data_at,
        "state": state,
        "late_at": earliest([f.late_at for f in prices]),
        "stale_at": earliest([f.stale_at for f in prices]),
        "synced": {f.key: f.synced for f in prices},
    }
    alerts = []
    consequence = {
        "5m": "buy advice paused",
        "latest": "offer checks use older trades",
        "1h": "baselines lag",
    }
    for f in prices:
        if f.state(now) != STALE:
            continue
        # Keep the feed clock visible. A logged-out player with no offers has
        # no offer checks to act on when only the latest-trade poll falls behind.
        if f.key == "latest" and not (
            ge and (ge["logged_in"] or any(s["state"] != "EMPTY" for s in ge["slots"]))
        ):
            continue
        alerts.append({"text": labels[f.key], "since": f.data_at, "then": consequence[f.key]})
    game_state = game.state(now)
    game_entry = {
        "state": game_state,
        "last_contact": game.synced,
        "late_at": game.late_at,
        "stale_at": game.stale_at,
        "logged_in": bool(ge and ge["logged_in"]),
        "saved_at": ge and ge["saved_at"],
    }
    if game_state == STALE:
        alerts.append(
            {"text": "Game state", "since": game.data_at, "then": "offers shown as last seen"}
        )
    return {"prices": price_entry, "game": game_entry, "alerts": alerts}


# --- reading ----------------------------------------------------------------------------------


def _bucket(conn: sqlite3.Connection, period: str, now: float, cfg: Config, newest=None):
    if newest is None:
        newest = quality.newest_usable_bucket(conn, period, now, cfg)
    row = conn.execute(
        "SELECT fetched_at FROM fetch_log WHERE endpoint = ? AND ts = ?", (period, newest)
    ).fetchone()
    return bucket_feed(period, newest, row and row[0], cfg)


def game_link(pulse: Pulse, now: float) -> tuple[str | None, int]:
    """Which collector is carrying the game state ("stream", "timer" or None before any has
    reported) and its period."""
    for mode in ("stream", "timer"):
        if pulse.link_up(mode, now):
            return mode, pulse.link(mode).every
    timer = pulse.link("timer")
    return None, timer.every if timer else TIMER_PERIOD_S


def read(
    conn: sqlite3.Connection,
    now: int,
    cfg: Config,
    pulse: Pulse,
    *,
    ge: dict | None = None,
    newest_5m: int | None = None,
) -> dict:
    """Every feed's Feed, plus what the views add. Pass `ge` and `newest_5m` when the caller has
    them (the cockpit's own values keep the strip's stale exactly the page's)."""
    poll = db.get_poll_state(conn, "latest")
    ge = ge if ge is not None else ge_bridge.load(conn, now)
    cursor = conn.execute("SELECT * FROM ge_bridge_event_cursor").fetchone()
    contact = max(
        [t for t in (ge and ge["checked_at"], cursor and cursor["updated_at"]) if t is not None],
        default=None,
    )
    via, every = game_link(pulse, now)
    prices = [
        _bucket(conn, "5m", now, cfg, newest_5m),
        latest_feed(poll and poll["last_ok_at"], cfg.latest_poll_s),
        _bucket(conn, "1h", now, cfg),
    ]
    return {
        "prices": prices,
        "game": game_feed(ge, contact, every),
        "ge": ge,
        "via": via,
        "every": every,
        "cursor": cursor,
    }


def strip(conn: sqlite3.Connection, now: int, cfg: Config, pulse: Pulse, *, ge, newest_5m):
    feeds = read(conn, now, cfg, pulse, ge=ge, newest_5m=newest_5m)
    return strip_view(feeds["prices"], feeds["game"], feeds["ge"], now)


def pipeline(conn: sqlite3.Connection, now: int, cfg: Config, pulse: Pulse) -> dict:
    """Data health's full view: every feed with its source, cadence, last success and failure,
    next expected sync and state; the collector links; the event cursor; and each feed's
    arrivals over the last hour."""
    feeds = read(conn, now, cfg, pulse)
    ge, cursor = feeds["ge"], feeds["cursor"]
    since = now - 3600
    by_key = {f.key: f for f in [*feeds["prices"], feeds["game"]]}

    def failure(*names: str) -> dict | None:
        errors = [e for e in (pulse.last_error(n) for n in names) if e is not None]
        if not errors:
            stored = [db.get_poll_state(conn, n) for n in names]
            text = next((s["last_error"] for s in stored if s and s["last_error"]), None)
            return None if text is None else {"at": None, "error": text}
        at, error = max(errors)
        return {"at": int(at), "error": error}

    def row(key: str, name: str, source: str, cadence: str, failed=None) -> dict:
        feed = by_key[key]
        return {
            "key": key,
            "name": name,
            "source": source,
            "cadence": cadence,
            "feed": feed,
            "state": feed.state(now),
            "failure": failed,
        }

    rows = [
        row(
            "latest",
            "Latest trades",
            "OSRS Wiki /latest",
            f"every {cfg.latest_poll_s} s",
            failure("latest"),
        ),
        row(
            "5m",
            "5-minute prices",
            "OSRS Wiki /5m",
            f"each bucket, {cfg.first_delay_5m_s} s after it closes",
            failure("5m"),
        ),
        row(
            "1h",
            "Hourly prices",
            "OSRS Wiki /1h",
            f"each hour, {cfg.first_delay_1h_s} s after it closes",
            failure("1h"),
        ),
        row(
            "game",
            "Game state",
            "GE Bridge on bench",
            f"as it changes; every {feeds['every']} s at least"
            if feeds["via"] == "stream"
            else f"every {feeds['every']} s at least",
            failure("stream", "timer"),
        ),
    ]
    stream, timer = pulse.link("stream"), pulse.link("timer")
    fu = conn.execute("SELECT checked_at FROM fu_snapshot WHERE id = 1").fetchone()
    bank = conn.execute("SELECT saved_at, checked_at FROM bank_snapshot WHERE id = 1").fetchone()
    last_event = conn.execute(
        "SELECT t_ms, type FROM ge_bridge_events ORDER BY event_id DESC LIMIT 1"
    ).fetchone()
    event_arrivals = [
        (r[0], True)
        for r in conn.execute(
            "SELECT DISTINCT received_at FROM ge_bridge_events WHERE received_at >= ?", (since,)
        )
    ]
    timeline = [
        ("Latest trades", pulse.arrivals("latest", since)),
        ("5-minute prices", _fetches(conn, "5m", since)),
        ("Hourly prices", _fetches(conn, "1h", since)),
        ("Game state", pulse.arrivals("snapshot", since)),
        ("Game events", sorted(set(event_arrivals) | set(pulse.arrivals("events", since)))),
        ("Stream", pulse.arrivals("stream", since)),
        ("Timer", pulse.arrivals("timer", since)),
    ]
    return {
        "now": now,
        "rows": rows,
        "via": feeds["via"],
        "stream": stream,
        "stream_up": pulse.link_up("stream", now),
        "timer": timer,
        "timer_up": pulse.link_up("timer", now),
        "fu_checked": fu and fu[0],
        "ge": ge,
        "bank": bank and dict(bank),
        "bank_stale_after": ge_bridge.BANK_CASH_MAX_AGE,
        "cursor": cursor and dict(cursor),
        "ledger_current": ge_events.active(conn),
        "last_event": last_event and {"t": last_event[0] // 1000, "type": last_event[1]},
        "timeline": [
            {"name": name, "ticks": timeline_ticks(arrivals, since)} for name, arrivals in timeline
        ],
        "since": since,
    }


def _fetches(conn: sqlite3.Connection, period: str, since: int) -> list[tuple[float, bool]]:
    return [
        (r[0], r[1] > 0)
        for r in conn.execute(
            "SELECT fetched_at, n_items FROM fetch_log WHERE endpoint = ? AND fetched_at >= ? "
            "ORDER BY fetched_at",
            (period, since),
        )
    ]


def timeline_ticks(arrivals: list[tuple[float, bool]], since: float, width: int = 600):
    """x positions (0..width) over the hour from `since`, and whether each brought new data."""
    return [
        (round((t - since) / 3600 * width, 1), changed)
        for t, changed in arrivals
        if since <= t <= since + 3600
    ]


def fmt_ago(seconds: float | None) -> str:
    """Compact, as the page's live ages: 14 s, 3 m, 1 h 12 m, 2 d 3 h (base.html's agoText)."""
    if seconds is None:
        return "–"
    s = max(0, int(seconds))
    if s < 60:
        return f"{s} s"
    m = s // 60
    if m < 60:
        return f"{m} m"
    h, m = divmod(m, 60)
    if h < 48:
        return f"{h} h {m} m" if m else f"{h} h"
    d, h = divmod(h, 24)
    return f"{d} d {h} h" if h else f"{d} d"
