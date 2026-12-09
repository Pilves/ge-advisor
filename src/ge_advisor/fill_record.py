"""The owner's own fill record from the event ledger: how his offers of a kind filled, for the fill
column of the buy rows.

Each offer placed in the event log gets a pace from the touch curve at placement: its quantity
over beta x the units the curve credits its price with in the hour before (`pace_h`). Per side,
the offers split into thirds by that pace, and a row's leg takes the third its own pace falls in.
The figure is the Kaplan-Meier chance of a first fill within HORIZON_S, the clock stopping at a
cancellation, the first logout after placement or now. The owner cancels slow bids, so the
stops are not independent of fills and the figure leans optimistic.

Why thirds by pace, not liquidity bands (r14 s02/s03, 382 offers of 11-17/18, split in time,
Brier with censoring weights, skill against one rate for every offer of the side): the band
statistic scored -0.04 on average, the curve's own times taken at face value scored worse than
that rate for a first fill within 5 min (-0.37 and -0.85 for bids), and thirds by the curve's pace
scored better in all 16 fold and event cells (+0.13 on average).

The statistics are pure; `load` reads the ledger and caches.
"""

import math
import sqlite3
import statistics
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ge_advisor import db, profit
from ge_advisor.config import Config
from ge_advisor.engine.features import BUCKET_5M, BUCKETS_PER_HOUR, HOUR
from ge_advisor.engine.fill import TOUCH_CAPTURE, touch_volume
from ge_advisor.engine.max_order import BETA
from ge_advisor.engine.model import Bucket

# His unfilled bids were cancelled after a median 4.9 min (r14): at 15 min Kaplan-Meier rests on
# 3-5 offers per cell, at 5 min on 14-25.
HORIZON_S = 300
# Offers per third before it has its own figure; under 3 x this the side's pooled figure shows,
# under this none (the caller falls back to the curve's estimate).
MIN_OFFERS = 20
# A bid the touch curve credits with at most this share of the last hour's instant-sell units
# (its capture 50-100 bp under the bucket average) fills only when a seller dumps through it.
DIP_CAPTURE = TOUCH_CAPTURE[1]
DIP_WINDOW_S = HOUR
# A pace is kept once the hour before placement is surely stored (each 5m bucket is fetched about
# 315 s after it starts); younger offers are paced again on every load.
SETTLED_S = 3 * BUCKET_5M
THIRDS = ("fastest", "middle", "slowest")


@dataclass(frozen=True)
class Offer:
    side: str  # "buy" or "sell"
    placed: int
    first: int | None  # first fill seen as it happened, before `stop`
    stop: int  # cancelled, first logout after placement, cleared, or now
    pace_h: float  # math.inf when the curve credits its price with nothing
    dip: bool


def pace_h(qty: int, touch_units: float, buckets: int) -> float:
    """Hours the touch curve's units at this price over `buckets` 5m buckets take to cover `qty`
    at beta, without the time-of-day ratio."""
    per_hour = touch_units * BUCKETS_PER_HOUR / buckets if buckets else 0.0
    return qty / (BETA * per_hour) if per_hour > 0 else math.inf


def is_dip(touch_units: float, side_units: float) -> bool:
    return side_units > 0 and touch_units <= DIP_CAPTURE * side_units


def kaplan_meier(pairs: Iterable[tuple[float, bool]], t: float) -> float:
    """P(event by t) from (time, event seen) pairs. A censored time drops out of the risk set
    after the events at the same time."""
    pairs = sorted(pairs, key=lambda p: (p[0], not p[1]))
    at_risk, survival = len(pairs), 1.0
    for time, seen in pairs:
        if time > t:
            break
        if seen:
            survival *= 1 - 1 / at_risk
        at_risk -= 1
    return 1 - survival


def _cell(offers: Sequence[Offer]) -> dict:
    pairs = [
        ((o.first if o.first is not None else o.stop) - o.placed, o.first is not None)
        for o in offers
    ]
    filled = [t for t, seen in pairs if seen]
    return {
        "n": len(offers),
        "p": kaplan_meier(pairs, HORIZON_S),
        "median_first_s": statistics.median(filled) if filled else None,
    }


def summary(offers: Iterable[Offer]) -> dict:
    """Per side: the pooled cell, the thirds by pace (with their cut points) once the side has
    3 x MIN_OFFERS offers, and, for bids, the dip record. A cell: n, p (Kaplan-Meier P(first
    fill within HORIZON_S)), median_first_s (of the offers that filled)."""
    out = {}
    offers = list(offers)
    for side in ("buy", "sell"):
        mine = sorted((o for o in offers if o.side == side), key=lambda o: o.pace_h)
        entry = {"all": _cell(mine), "cuts": None, "thirds": None}
        if len(mine) >= 3 * MIN_OFFERS:
            k = len(mine) // 3
            entry["cuts"] = (mine[k].pace_h, mine[2 * k].pace_h)
            groups = ([], [], [])
            for o in mine:
                groups[_third(o.pace_h, entry["cuts"])].append(o)
            entry["thirds"] = tuple(_cell(g) for g in groups)
        if side == "buy":
            dips = [o for o in mine if o.dip]
            unfilled = [o.stop - o.placed for o in dips if o.first is None]
            entry["dip"] = {
                "n": len(dips),
                "filled": sum(
                    1 for o in dips if o.first is not None and o.first - o.placed <= DIP_WINDOW_S
                ),
                "median_open_s": statistics.median(unfilled) if unfilled else None,
            }
        out[side] = entry
    return out


def _third(pace: float, cuts: tuple[float, float]) -> int:
    return 0 if pace < cuts[0] else 2 if pace >= cuts[1] else 1


def leg(record: dict, side: str, pace: float) -> dict | None:
    """The figure for one leg of a row: its third of the side's offers, the side's pooled figure
    while there are too few for thirds, or None with under MIN_OFFERS offers."""
    entry = record[side]
    if entry["thirds"] is not None:
        third = _third(pace, entry["cuts"])
        cell = entry["thirds"][third]
        if cell["n"] >= MIN_OFFERS:  # ties at either cut can leave a third undersized
            return cell | {"group": THIRDS[third]}
    if entry["all"]["n"] >= MIN_OFFERS:
        return entry["all"] | {"group": "all"}
    return None


# --- reading the ledger ---------------------------------------------------------------------

_lock = threading.Lock()
_paces: dict[tuple, tuple[float, bool] | None] = {}  # (db, offer_id) -> (pace, dip); immutable
_cached: tuple[tuple, dict] | None = None


def _pace(conn: sqlite3.Connection, side: str, item_id: int, price: int, qty: int, placed: int):
    """(pace_h, dip) from the 12 5m buckets closed before placement; None if none are stored."""
    last = placed // BUCKET_5M * BUCKET_5M - BUCKET_5M
    starts = [last - BUCKET_5M * k for k in range(BUCKETS_PER_HOUR)]
    recent = [
        Bucket(*row)
        for row in conn.execute(
            "SELECT ts, avg_high, high_vol, avg_low, low_vol FROM bucket_5m "
            f"WHERE item_id = ? AND ts IN ({','.join('?' * len(starts))})",
            (item_id, *starts),
        )
    ]
    if not recent:
        return None
    if side == "buy":
        units, _ = touch_volume(recent, price, 2**31)
        side_units = sum(b.low_vol for b in recent)
    else:
        _, units = touch_volume(recent, 1, price)
        side_units = sum(b.high_vol for b in recent)
    dip = side == "buy" and is_dip(units, side_units)
    return pace_h(qty, units, BUCKETS_PER_HOUR), dip


def observed_until(conn: sqlite3.Connection, now: int) -> int | None:
    """Last second of confirmed log coverage by now. A partial read covers only up to its
    latest event, and a read to EOF covers through the read time (ge_events.save)."""
    row = conn.execute("SELECT covered_to FROM ge_bridge_event_cursor WHERE id = 1").fetchone()
    return None if row is None or row[0] is None else min(now, row[0])


def session_ends(conn: sqlite3.Connection, now: int) -> list[int]:
    """When each logged-in session of the event log ended (an open one at `now`), ascending."""
    sessions = profit.logged_in(
        (
            (row[0] // 1000, row[1], None if row[2] is None else row[2] // 1000)
            for row in conn.execute(
                "SELECT t_ms, type, (SELECT max(p.t_ms) FROM ge_bridge_events p "
                "WHERE p.t_ms < e.t_ms) FROM ge_bridge_events e "
                "WHERE type IN ('start', 'login', 'logout') AND t_ms < ? ORDER BY t_ms, event_id",
                ((now + 1) * 1000,),
            )
        ),
        now,
    )
    return sorted(end for _, end in sessions)


def clock_stop(
    placed: int, ends: Sequence[int], now: int, cleared: int | None, cancelled: int | None
) -> int:
    """Where an offer's clock stops: its cancellation, the first logout after placement (fills
    while logged out are known only to an interval), its clear, or now."""
    logout = next((end for end in ends if end >= placed), now)
    return max(placed, min(s for s in (now, logout, cleared, cancelled) if s is not None))


def offers(conn: sqlite3.Connection, now: int, cfg: Config) -> list[Offer]:
    """Every offer placed in the event log by `now` whose market hour is still stored."""
    through = observed_until(conn, now)
    if through is None:
        return []
    ends = session_ends(conn, through)
    firsts = dict(
        conn.execute(
            "SELECT offer_id, min(ts) FROM event_fills WHERE basis = 'exact' GROUP BY offer_id"
        )
    )
    out = []
    account_scope = str(db.account_path(cfg))
    for row in conn.execute(
        "SELECT offer_id, side, item_id, price, total, placed_ts, ended, ended_ts, cleared_ts "
        "FROM event_offers WHERE placed_ts IS NOT NULL AND opening = 0 AND placed_ts <= ? "
        "ORDER BY placed_ts, offer_id",
        (through,),
    ):
        offer_id, side, item_id, price, total, placed, ended, ended_ts, cleared = row
        key = (account_scope, offer_id)
        paced = _paces[key] if key in _paces else _pace(conn, side, item_id, price, total, placed)
        if now - placed >= SETTLED_S:
            _paces[key] = paced
        if paced is None:
            continue
        stop = clock_stop(
            placed, ends, through, cleared, ended_ts if ended == "cancelled" else None
        )
        first = firsts.get(offer_id)
        first = first if first is not None and first <= stop else None
        out.append(Offer(side, placed, first, stop, *paced))
    return out


def load(conn: sqlite3.Connection, now: int, cfg: Config) -> dict:
    """summary() of the owner's offers, kept until the event log grows or the minute changes."""
    global _cached
    newest = conn.execute("SELECT max(event_id) FROM ge_bridge_events").fetchone()[0]
    key = (str(db.account_path(cfg)), newest, now // 60)
    with _lock:
        if _cached is not None and _cached[0] == key:
            return _cached[1]
        result = summary(offers(conn, now, cfg))
        _cached = (key, result)
        return result
