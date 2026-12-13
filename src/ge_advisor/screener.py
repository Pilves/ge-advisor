"""Flip-now screener: loads `ItemData` from the DB and runs the pure engine over it.

Stage 1 loads only the recent 5m window for every item, which is all `prefilter` needs. The 1h
baseline is loaded only for surviving items, avoiding the full historical universe.
"""

import json
import math
import re
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass, replace
from functools import wraps

from ge_advisor import (
    allowance_events,
    bridge_views,
    calibration,
    db,
    ge_bridge,
    ge_events,
    observed_buys,
    quality,
    reference_data,
)
from ge_advisor.config import Config
from ge_advisor.engine import (
    filters,
    indicators,
    max_order,
    overnight_rule,
    overnight_signals,
    score,
)
from ge_advisor.engine.model import Bucket, Candidate, Context, ItemData, Params
from ge_advisor.engine.tax import net_proceeds
from ge_advisor.ingest import PERIOD_S, bucket_stale_after_s

LOOKBACK_5M_S = 6 * 3600

# One entry: (key, result). Replaced as a whole, so concurrent requests at worst compute twice.
_cached: tuple[tuple, tuple[list[Candidate], dict]] | None = None
# ponytail: one lock avoids duplicate expensive screens; use per-key locks if contention grows.
_screen_lock = threading.RLock()
# The overnight rule reads only hours before the decision hour, so one baseline load serves
# every screen within that hour. Same replace-as-a-whole policy as _cached.
_hour_baselines: tuple[tuple, dict[int, tuple[Bucket, ...]]] | None = None
_session_baselines: tuple[tuple, dict[int, tuple[Bucket, ...]]] | None = None
_hour_universe: tuple[tuple, frozenset[int]] | None = None
_hour_dips: tuple[tuple, dict[int, tuple[overnight_signals.Dip, tuple[float, bool]]]] | None = None
_hour_relative: tuple[tuple, "Relative"] | None = None
# A dip's record looks back 14 days, each earlier dip against its own prior day.
DIP_HISTORY_S = (overnight_signals.RECORD_DAYS + 1) * 86400 + 2 * 3600
RELATIVE_HISTORY_S = (indicators.WINDOW_H + indicators.FFILL_H) * PERIOD_S["1h"]


def one_market_reader(scan):
    """Fill an hourly market cache once when several accounts first request the same hour.

    The wrapped scan checks the market file and its fetch revision on the caller's connection.
    Each scan has its own lock, shared by its callers in this process.
    """
    lock = threading.Lock()

    @wraps(scan)
    def read(*args, **kwargs):
        with lock:
            return scan(*args, **kwargs)

    return read


def _tuple_cursor(conn: sqlite3.Connection) -> sqlite3.Cursor:
    cur = conn.cursor()
    cur.row_factory = None  # plain tuples: cheaper than sqlite3.Row over ~18k rows
    return cur


def recent_bucket_ts(
    conn: sqlite3.Connection, now: int, cfg: Config, k: int
) -> tuple[tuple[int, ...], list[int]]:
    """The k newest usable 5m bucket starts within LOOKBACK_5M_S, ascending, and the suspect
    buckets passed over on the way to them."""
    p = PERIOD_S["5m"]
    since = max(cfg.model_epoch, now - LOOKBACK_5M_S)
    # Closed by `now` (ts + p <= now), so a past `now` never sees a bucket in progress.
    fetched = conn.execute(
        "SELECT ts FROM fetch_log WHERE endpoint = '5m' AND n_items > 0 AND ts >= ? AND ts <= ?"
        " ORDER BY ts DESC",
        (since, now - p),
    ).fetchall()
    suspects = quality.suspect_buckets(conn, "5m", since, now, share=cfg.suspect_share)
    recent: list[int] = []
    excluded: list[int] = []
    for (ts,) in fetched:
        if len(recent) == k:
            break
        (excluded if ts in suspects else recent).append(ts)
    return tuple(sorted(recent)), sorted(excluded)


def _expand_group_items(item_ids: Iterable[int]) -> frozenset[int]:
    """Known exposure to a variant also blocks its documented shared-limit siblings."""
    expanded = set(item_ids)
    for group in reference_data.load_buy_limit_groups():
        if expanded.intersection(group.item_ids):
            expanded.update(group.item_ids)
    return frozenset(expanded)


def _group_limits(conn: sqlite3.Connection) -> dict[int, int | None]:
    """Trust a shared allowance only when every member has the same positive catalog limit."""
    groups = reference_data.load_buy_limit_groups()
    members = [item_id for group in groups for item_id in group.item_ids]
    catalog = dict(
        conn.execute(
            "SELECT item_id, buy_limit FROM items"
            " WHERE item_id IN (SELECT value FROM json_each(?))",
            (json.dumps(members),),
        )
    )
    limits = {}
    for group in groups:
        values = {catalog.get(item_id) for item_id in group.item_ids}
        value = next(iter(values)) if len(values) == 1 else None
        limits[group.group_id] = value if isinstance(value, int) and value > 0 else None
    return limits


def active_buy_items(conn: sqlite3.Connection, now: int) -> frozenset[int]:
    """Block another recommendation even when an active item's buy limit is unknown. A stale or
    logged-out snapshot's buys count too: offers keep trading while logged out, so the slots last
    seen are the best truth there is."""
    observed = ge_bridge.load(conn, now)
    active = ge_events.unconfirmed_buys(conn, observed, now).items
    if observed and observed["ge_loaded"]:
        active.update(
            slot["item_id"]
            for slot in observed["slots"]
            if slot["seen"] and slot["state"] == "BUYING"
        )
    return _expand_group_items(active)


def held_item_ids(conn: sqlite3.Connection, now: int, rebuy_h: float = 0.0) -> frozenset[int]:
    """Avoid adding exposure to unsold GE items GE Bridge observed.

    Saved bank items are not included because they are not necessarily trading inventory. A stale
    or logged-out snapshot's slots count, and so does what it last saw carried (the cockpit's held
    rows): logged out, nothing else says what is held. With `rebuy_h` (Params.hold_no_rebuy_h),
    carried items whose oldest matched buy is at least that many hours old count while logged in
    too.
    """
    held = set()
    observed = ge_bridge.load(conn, now)
    if observed and not observed["fresh"]:
        held.update(row["item_id"] for row in bridge_views.holdings(conn, observed, now)["rows"])
    elif observed and rebuy_h > 0:
        cutoff = now - rebuy_h * 3600
        held.update(
            row["item_id"]
            for row in bridge_views.holdings(conn, observed, now)["rows"]
            if row.get("bought_ts") is not None and row["bought_ts"] <= cutoff
        )
    if observed and observed["ge_loaded"]:
        for slot in observed["slots"]:
            if not slot["seen"]:
                continue
            if (slot["state"] in ("BOUGHT", "CANCELLED_BUY") and slot["filled"] > 0) or (
                slot["state"] in ("SELLING", "CANCELLED_SELL") and slot["qty"] > slot["filled"]
            ):
                held.add(slot["item_id"])
    return _expand_group_items(held)


def _limit_values(report: list[dict], field: str) -> dict[int, int]:
    """Broadcast positive quantities or known timestamps once across documented item families."""
    return {item_id: row[field] for row in report if row[field] for item_id in row["item_ids"]}


def _day_limit_used(conn: sqlite3.Connection, now: int, report: list[dict]) -> dict[int, int]:
    """Size day orders against individually proven purchases during incomplete event coverage.

    The report retains its single snapshot/event attribution. Two sources can describe the same
    purchases. Take their larger count per item before pooling a shared family. Exclude inferred
    fills and opening balances from the additional sizing floor.
    """
    used = _limit_values(report, "used")
    if report and report[0]["source"] == "events":
        return used
    exact = dict(
        conn.execute(
            "SELECT f.item_id,sum(f.qty) FROM event_fills f "
            "JOIN ge_bridge_events g USING(event_id) JOIN event_offers o USING(offer_id) "
            "WHERE f.side='buy' AND f.basis='exact' "
            "AND f.ts>? AND f.ts<=? AND g.received_at<=? AND g.type='fill' "
            "AND o.placed_ts IS NOT NULL AND NOT o.opening AND NOT o.unobserved "
            "AND json_extract(g.body,'$.qty')=f.qty GROUP BY f.item_id",
            (now - observed_buys.WINDOW, now, now),
        )
    )
    if not exact:
        return used
    groups = {
        i: group.item_ids
        for group in reference_data.load_buy_limit_groups()
        for i in group.item_ids
    }
    involved = {groups[i] for i in exact if i in groups}
    observed = Counter()
    if involved:
        for row in ge_bridge.buy_observations(conn, now):
            observed[row["item_id"]] += row["qty"]
    for item, qty in exact.items():
        if item not in groups:
            used[item] = max(used.get(item, 0), qty)
    for members in involved:
        qty = sum(max(exact.get(i, 0), observed[i]) for i in members)
        for member in members:
            used[member] = max(used.get(member, 0), qty)
    return used


def load_limit_used(conn: sqlite3.Connection, now: int) -> dict[int, int]:
    """Conservative purchased/reserved quantities, broadcast once across documented families."""
    return _limit_values(buy_limit_report(conn, now), "used")


def buy_limit_report(
    conn: sqlite3.Connection, now: int, *, include_items: Iterable[int] = ()
) -> list[dict]:
    """Units GE Bridge observed bought, with conservative release times; an open observed buy
    holds the whole limit. Observations that may count a purchase twice are flagged. All reads
    share one snapshot. Include requested standing items even on a saved, logged-out snapshot.
    """
    if conn.in_transaction:
        return _buy_limit_report(conn, now, include_items)
    with conn:
        conn.execute("BEGIN")
        return _buy_limit_report(conn, now, include_items)


def _buy_limit_report(
    conn: sqlite3.Connection, now: int, include_items: Iterable[int]
) -> list[dict]:
    observed_qty: Counter[int] = Counter()
    timed: dict[int, list[tuple[int, int]]] = {}
    uncertain: set[int] = set()
    snapshot = ge_bridge.load(conn, now)
    observations = ge_bridge.buy_observations(conn, now)
    covered = allowance_events.covered_to(
        conn, now, observed_buys.WINDOW, ge_bridge.MAX_AGE, observations, snapshot
    )
    if covered is not None:
        observations = [
            dict(row)
            for row in conn.execute(
                "SELECT item_id,qty,ts+? AS expires_at FROM event_fills "
                "WHERE side='buy' AND ts>? AND ts<=?",
                (observed_buys.WINDOW, now - observed_buys.WINDOW, now),
            )
        ]
    for observation in observations:
        item_id, qty = observation["item_id"], observation["qty"]
        observed_qty[item_id] += qty
        timed.setdefault(item_id, []).append((observation["expires_at"], qty))
        if observation.get("uncertain", False):
            uncertain.add(item_id)
    active_observed = set()
    if snapshot and snapshot["fresh"] and snapshot["ge_loaded"]:
        active_observed = {
            slot["item_id"]
            for slot in snapshot["slots"]
            if slot["seen"] and slot["state"] == "BUYING"
        }
    item_ids = set(observed_qty) | active_observed | set(include_items)
    if not item_ids:
        return []
    groups = reference_data.load_buy_limit_groups()
    by_item = {item_id: group for group in groups for item_id in group.item_ids}
    shared_limits = _group_limits(conn)
    catalog = {
        row["item_id"]: row
        for row in conn.execute(
            "SELECT item_id,name,buy_limit FROM items "
            "WHERE item_id IN (SELECT value FROM json_each(?))",
            (json.dumps(sorted(item_ids)),),
        )
    }
    report = []
    emitted = set()
    for item_id in sorted(item_ids):
        group = by_item.get(item_id)
        key = ("group", group.group_id) if group else ("item", item_id)
        if key in emitted:
            continue
        emitted.add(key)
        members = tuple(group.item_ids) if group else (item_id,)
        item = catalog.get(item_id)
        limit = shared_limits[group.group_id] if group else item["buy_limit"] if item else None
        if not isinstance(limit, int) or limit <= 0:
            limit = None
        # Every prior observed purchase has aged out by the last expiry. The true GE window
        # can reset earlier. A later purchase can start a new window of its own.
        expiries: Counter[int] = Counter()
        for member in members:
            for expiry, qty in timed.get(member, ()):
                expiries[expiry] += qty
        seen = sum(observed_qty[member] for member in members)
        active = any(member in active_observed for member in members)
        used = seen
        if active and limit is not None:
            used = max(used, limit)
        remaining = max(0, limit - used) if limit is not None else None
        next_at = next_qty = None
        if limit is not None and not active:
            future_used = used
            for expiry, qty in sorted(expiries.items()):
                future_used -= qty
                released = max(0, limit - future_used) - remaining
                if released > 0:
                    next_at, next_qty = expiry, released
                    break
        report.append(
            {
                "item_id": group.group_id if group else item_id,
                "item_ids": members,
                "name": group.name if group else item["name"] if item else f"Item {item_id}",
                "group_name": group.name if group else None,
                "limit": limit,
                "observed_qty": seen,
                "source": "events" if covered is not None else "snapshot",
                "source_as_of": covered
                if covered is not None
                else (snapshot["saved_at"] if snapshot else None),
                "used": used,
                "remaining": remaining,
                "observed_clear_by": max(expiries, default=None) if limit is not None else None,
                "next_release_at": next_at,
                "next_release_qty": next_qty,
                "active_observed_buy": active,
                "overlap_possible": any(member in uncertain for member in members),
            }
        )
    return report


def free_slots(conn: sqlite3.Connection, params: Params, now: int | None = None) -> int:
    """Use observed GE slots when available (the last seen ones while logged out or stale: their
    offers are still there); without GE Bridge every slot is free."""
    slots = params.slots if params.members else min(params.slots, 3)
    observed = ge_bridge.load(conn, now) if now is not None else None
    if observed and observed["slots_known"]:
        return sum(s["state"] == "EMPTY" for s in observed["slots"] if s["slot"] < slots)
    if observed and ge_events.unconfirmed_buys(conn, observed, now).slots:
        # An exact placement identifies a slot missing from the later partial board.
        return sum(
            s["seen"] and s["state"] == "EMPTY" and s["slot"] < slots
            for s in observed["slots"]
            if observed["ge_loaded"]
        )
    occupied = 0
    if observed and observed["ge_loaded"]:
        # Partial observations establish occupied slots, but cannot establish empty ones.
        occupied = sum(
            s["seen"] and s["state"] != "EMPTY" and s["slot"] < slots for s in observed["slots"]
        )
    return max(0, slots - occupied)


def load_stage1(
    conn: sqlite3.Connection,
    now: int,
    cfg: Config,
    params: Params,
    limit_used: Mapping[int, int] | None = None,
    active_buys: frozenset[int] = frozenset(),
    held_items: frozenset[int] = frozenset(),
    limit_reset_at: Mapping[int, int] | None = None,
) -> tuple[list[ItemData], dict]:
    """One ItemData per known item with recent rows; baseline left empty.

    `limit_used` is already broadcast by load_limit_used. Do not sum those per-member totals
    again when building the engine inputs.
    """
    recent_ts, excluded = recent_bucket_ts(conn, now, cfg, params.k_recent)
    limit_used = limit_used or {}
    limit_reset_at = limit_reset_at or {}
    meta = {
        "recent_ts": recent_ts,
        "suspect_excluded": excluded,
        "newest_ts": recent_ts[-1] if recent_ts else None,
        "considered": 0,
    }
    if not recent_ts:
        return [], meta

    rows = _tuple_cursor(conn).execute(
        f"""
        SELECT b.item_id, b.ts, b.avg_high, b.high_vol, b.avg_low, b.low_vol,
               i.name, i.buy_limit, i.members, l.item_id IS NOT NULL,
               l.high, l.high_time, l.low, l.low_time
        FROM bucket_5m b
        JOIN items i USING (item_id)
        LEFT JOIN latest l USING (item_id)
        WHERE b.ts IN ({",".join("?" * len(recent_ts))})
        ORDER BY b.item_id, b.ts
        """,
        recent_ts,
    )
    recent_rows: dict[int, list[Bucket]] = {}
    info: dict[int, tuple] = {}
    for row in rows:
        item_id = row[0]
        if item_id not in recent_rows:
            recent_rows[item_id] = []
            info[item_id] = row[6:]
        recent_rows[item_id].append(Bucket(*row[1:6]))

    exempt = reference_data.load_tax_exempt()
    groups = {
        item_id: group
        for group in reference_data.load_buy_limit_groups()
        for item_id in group.item_ids
    }
    shared_limits = _group_limits(conn)
    items = []
    for item_id, buckets in recent_rows.items():
        name, buy_limit, members, has_latest, *latest = info[item_id]
        group = groups.get(item_id)
        items.append(
            ItemData(
                item_id=item_id,
                name=name,
                buy_limit=shared_limits[group.group_id] if group else buy_limit,
                exempt=item_id in exempt,
                recent_ts=recent_ts,
                recent=tuple(buckets),
                limit_used=limit_used.get(item_id, 0),
                limit_reset_at=limit_reset_at.get(item_id),
                latest=tuple(latest) if has_latest else None,
                members=bool(members),
                active_buy=item_id in active_buys,
                held_inventory=item_id in held_items,
                buy_limit_group=group.group_id if group else None,
            )
        )
    meta["considered"] = len(items)
    return items, meta


def load_baseline(
    conn: sqlite3.Connection, item_ids: Iterable[int], now: int, cfg: Config, params: Params
) -> dict[int, tuple[Bucket, ...]]:
    """Closed 1h buckets since max(model epoch, now - baseline_days), suspects excluded, per item
    (every requested id is a key)."""
    p = PERIOD_S["1h"]
    since = max(cfg.model_epoch, int(now - params.baseline_days * 86400))
    suspects = quality.suspect_buckets(conn, "1h", since, now, share=cfg.suspect_share)
    out: dict[int, list[Bucket]] = {item_id: [] for item_id in item_ids}
    rows = _tuple_cursor(conn).execute(
        """
        SELECT item_id, ts, avg_high, high_vol, avg_low, low_vol
        FROM bucket_1h INDEXED BY bucket_1h_item_ts
        WHERE item_id IN (SELECT value FROM json_each(?)) AND ts >= ? AND ts <= ?
        ORDER BY item_id, ts
        """,
        (json.dumps(list(out)), since, now - p),
    )
    for item_id, ts, avg_high, high_vol, avg_low, low_vol in rows:
        if ts not in suspects:
            out[item_id].append(Bucket(ts, avg_high, high_vol, avg_low, low_vol))
    return {item_id: tuple(buckets) for item_id, buckets in out.items()}


def hour_baselines(
    conn: sqlite3.Connection, item_ids: frozenset[int], now: int, cfg: Config, params: Params
) -> dict[int, tuple[Bucket, ...]]:
    """load_baseline as of the decision hour, cached for the hour per item: a later request
    loads only the items not yet cached, and may get back more items than it asked for. Revised
    or backfilled hourly buckets change the fetch version and force a reload."""
    global _hour_baselines
    t0 = now // PERIOD_S["1h"] * PERIOD_S["1h"]
    since = max(cfg.model_epoch, int(t0 - params.baseline_days * 86400))
    key = (
        t0,
        fetch_version(conn, "1h", since, t0),
        params.baseline_days,
        replace(cfg, accounts_dir=None),
    )
    hit = _hour_baselines
    cached = hit[1] if hit is not None and hit[0] == key else {}
    missing = item_ids - cached.keys()
    if not missing and hit is not None and hit[0] == key:
        return cached
    baselines = cached | load_baseline(conn, missing, t0, cfg, params)
    _hour_baselines = (key, baselines)
    return baselines


def session_baselines(
    conn: sqlite3.Connection, item_ids: Iterable[int], now: int, cfg: Config, params: Params
) -> dict[int, tuple[Bucket, ...]]:
    """load_baseline at `now`, kept per item for as long as it would read the same rows: the
    same closed hours (they move at hour boundaries), suspects and fetch_log rows. A later call
    loads only the items not kept yet, and may get back more items than it asked for."""
    global _session_baselines
    p = PERIOD_S["1h"]
    since = max(cfg.model_epoch, int(now - params.baseline_days * 86400))
    first, last = -(-since // p) * p, (now - p) // p * p
    suspects = quality.suspect_buckets(conn, "1h", since, now, share=cfg.suspect_share)
    key = (
        first,
        last,
        tuple(sorted(ts for ts in suspects if ts <= last)),
        fetch_version(conn, "1h", first, last + p),
        db.market_cache_identity(conn),
    )
    hit = _session_baselines
    cached = hit[1] if hit is not None and hit[0] == key else {}
    missing = frozenset(item_ids) - cached.keys()
    if not missing and hit is not None and hit[0] == key:
        return cached
    baselines = cached | load_baseline(conn, missing, now, cfg, params)
    _session_baselines = (key, baselines)
    return baselines


def _baseline_ts(conn: sqlite3.Connection, now: int, cfg: Config, params: Params) -> frozenset:
    """Known, non-suspect hourly buckets of the baseline window, as the engine's ItemData wants."""
    since = max(cfg.model_epoch, int(now - params.baseline_days * 86400))
    suspects = quality.suspect_buckets(conn, "1h", since, now, share=cfg.suspect_share)
    return frozenset(
        row[0]
        for row in conn.execute(
            "SELECT ts FROM fetch_log WHERE endpoint = '1h' AND n_items > 0"
            " AND ts >= ? AND ts <= ?",
            (since, now - PERIOD_S["1h"]),
        )
        if row[0] not in suspects
    )


def rule_quotes(
    conn: sqlite3.Connection,
    now: int,
    cfg: Config,
    params: Params,
    ctx: Context,
    item_ids: Iterable[int] = (),
    *,
    standing_orders: Mapping[int, tuple[int, int]] | None = None,
) -> dict[int, Candidate]:
    """Quote items at the current cash share, or each funded slot at its remaining quantity.

    Standing orders are keyed by GE slot, with (item ID, remaining units). Each gets its
    own score even if two orders for the same item have different amounts outstanding.
    """
    orders = standing_orders if standing_orders is not None else {i: (i, None) for i in item_ids}
    universe = overnight_universe(conn, now, cfg, ctx.bankroll)
    ids = frozenset(i for i, _ in orders.values() if i in universe)
    if not ids:
        return {}
    baselines = hour_baselines(conn, ids, now, cfg, params)
    known = _baseline_ts(conn, now, cfg, params)
    exempt = reference_data.load_tax_exempt()
    groups = {i: g for g in reference_data.load_buy_limit_groups() for i in g.item_ids}
    shared = _group_limits(conn)
    report = buy_limit_report(conn, now)
    # Quote the existing order itself. Its own open slot reserves capacity against competing
    # recommendations, but only the recorded purchases consume its four-hour allowance.
    purchased = _limit_values(report, "observed_qty")
    clear_by = _limit_values(report, "observed_clear_by")
    items = {}
    for item_id, name, buy_limit, members in conn.execute(
        "SELECT item_id, name, buy_limit, members FROM items"
        " WHERE item_id IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(ids)),),
    ):
        group = groups.get(item_id)
        items[item_id] = ItemData(
            item_id=item_id,
            name=name,
            buy_limit=shared[group.group_id] if group else buy_limit,
            exempt=item_id in exempt,
            recent_ts=(),
            recent=(),
            limit_used=purchased.get(item_id, 0),
            limit_reset_at=clear_by.get(item_id),
            baseline=baselines.get(item_id, ()),
            baseline_ts=known,
            members=bool(members),
            buy_limit_group=group.group_id if group else None,
        )
    return {
        key: overnight_rule.evaluate(items[item_id], params, ctx, qty)
        for key, (item_id, qty) in orders.items()
        if item_id in items
    }


@one_market_reader
def hour_dips(
    conn: sqlite3.Connection, now: int, cfg: Config
) -> dict[int, tuple[overnight_signals.Dip, tuple[float, bool]]]:
    """Items at a dip with a record of coming back (overnight_signals.dip) as of the decision
    hour, with their universe stats (_universe_stats); the bankroll-dependent checks are left to
    dip_rows. Fixed for the decision hour, so cached; ingest warms it after each hourly fetch
    (warm_hour_dips) so a page request rarely pays for it."""
    global _hour_dips
    p = PERIOD_S["1h"]
    t0 = now // p * p
    since = max(cfg.model_epoch, t0 - DIP_HISTORY_S)
    key = (t0, fetch_version(conn, "1h", since, t0), replace(cfg, accounts_dir=None))
    hit = _hour_dips
    if hit is not None and hit[0] == key:
        return hit[1]
    suspects = quality.suspect_buckets(conn, "1h", since, t0, share=cfg.suspect_share)
    known = frozenset(
        ts
        for (ts,) in conn.execute(
            "SELECT ts FROM fetch_log WHERE endpoint = '1h' AND n_items > 0 AND ts >= ? AND ts < ?",
            (since, t0),
        )
        if ts not in suspects
    )
    # The last day of every item is one cheap read; a week of turnover and two weeks of history
    # are then read only for the items at a dip now.
    day: dict[int, dict[int, Bucket]] = {}
    for item_id, ts, avg_high, high_vol, avg_low, low_vol in _tuple_cursor(conn).execute(
        "SELECT item_id, ts, avg_high, high_vol, avg_low, low_vol FROM bucket_1h"
        " WHERE ts IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(ts for ts in known if ts >= t0 - 25 * p)),),
    ):
        day.setdefault(item_id, {})[ts] = Bucket(ts, avg_high, high_vol, avg_low, low_vol)
    gated = [i for i, rows in day.items() if overnight_signals.dip_at(rows, known, t0 - p)]
    stats = _universe_stats(conn, now, cfg, gated) if gated else {}
    liquid = [i for i, st in stats.items() if st[1]]
    history = load_baseline(conn, liquid, t0, cfg, Params(baseline_days=DIP_HISTORY_S / 86400))
    dips = {}
    for item_id, rows in history.items():
        d = overnight_signals.dip({b.ts: b for b in rows}, known, t0)
        if d is not None:
            dips[item_id] = (d, stats[item_id])
    _hour_dips = (key, dips)
    return dips


def warm_hour_dips(cfg: Config, now: int) -> None:
    """Fill the hour_dips and relative_value caches on a connection of its own (ingest runs this
    in a thread after each hourly fetch)."""
    with closing(db.market_connection(cfg, readonly=True)) as conn, conn:
        conn.execute("BEGIN")
        hour_dips(conn, now, cfg)
        relative_value(conn, now, cfg)


def hour_dip_bids(conn: sqlite3.Connection, now: int, cfg: Config, bankroll: int) -> dict[int, int]:
    """item_id -> dip bid, for every item at a validated dip in the overnight universe at this
    bankroll, open offers or not (end of session: is an open buy already at a dip?)."""
    return {
        item_id: d.bid
        for item_id, (d, stats) in hour_dips(conn, now, cfg).items()
        if _in_universe(stats, bankroll)
    }


def dip_rows(
    conn: sqlite3.Connection,
    now: int,
    cfg: Config,
    params: Params,
    bankroll: int,
    *,
    day: bool = False,
) -> list[dict]:
    """hour_dips for items that could be bought now: in the overnight universe at this bankroll,
    at least `min_unit_profit` gp a unit after tax, known buy limit, no bond, members' items only
    on a members' account, nothing already held or being bought. Each: item_id, name, dip,
    buy_limit (shared family limit when verified), limit_used, limit_reset_at, buy_limit_group."""
    exempt = reference_data.load_tax_exempt()
    dips = {
        item_id: d
        for item_id, (d, stats) in hour_dips(conn, now, cfg).items()
        if _in_universe(stats, bankroll)
        and net_proceeds(d.ask, item_id in exempt) - d.bid >= max(1, params.min_unit_profit)
    }
    if not dips:
        return []
    blocked = held_item_ids(conn, now, params.hold_no_rebuy_h) | active_buy_items(conn, now)
    report = buy_limit_report(conn, now)
    used = _day_limit_used(conn, now, report) if day else _limit_values(report, "used")
    clear_by = _limit_values(report, "observed_clear_by")
    groups = {i: g for g in reference_data.load_buy_limit_groups() for i in g.item_ids}
    shared = _group_limits(conn)
    out = []
    for item_id, name, buy_limit, members in conn.execute(
        "SELECT item_id, name, buy_limit, members FROM items"
        " WHERE item_id IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(dips)),),
    ):
        group = groups.get(item_id)
        limit = shared[group.group_id] if group else buy_limit
        if (
            limit is None
            or item_id in blocked
            or filters.resale_supported(item_id)
            or (members and not params.members)
        ):
            continue
        out.append(
            {
                "item_id": item_id,
                "name": name,
                "dip": dips[item_id],
                "buy_limit": limit,
                "limit_used": used.get(item_id, 0),
                "limit_reset_at": clear_by.get(item_id),
                "buy_limit_group": group.group_id if group else None,
            }
        )
    return out


@dataclass(frozen=True)
class Relative:
    """Relative value of the convertible families as of a decision hour: each tested pair's
    window, each leg's most extreme pair, and each item's newest two-sided hourly mid in the
    window (for prices per dose)."""

    spreads: tuple[indicators.Spread, ...]
    values: dict[int, indicators.RelativeValue]
    mids: dict[int, float]


@one_market_reader
def relative_value(conn: sqlite3.Connection, now: int, cfg: Config) -> Relative:
    """indicators.spreads over the family pairs (reference_data.load_item_families) as of the
    decision hour. Hourly data only, so fixed for the hour and cached like hour_baselines; a
    revised or newly fetched hour forces a reload."""
    global _hour_relative
    p = PERIOD_S["1h"]
    t0 = now // p * p
    since = max(cfg.model_epoch, t0 - RELATIVE_HISTORY_S)
    key = (t0, fetch_version(conn, "1h", since, t0), replace(cfg, accounts_dir=None))
    hit = _hour_relative
    if hit is not None and hit[0] == key:
        return hit[1]
    families = reference_data.load_item_families()
    doses = {item.item_id: item.doses for f in families for item in f.items}
    pairs = [indicators.Pair(a, b, doses[a], doses[b]) for f in families for a, b in f.pairs]
    ids = {i for pair in pairs for i in (pair.a, pair.b)}
    baselines = load_baseline(conn, ids, t0, cfg, Params(baseline_days=(t0 - since) / 86400))
    suspects = quality.suspect_buckets(conn, "1h", since, t0, share=cfg.suspect_share)
    known = frozenset(
        ts
        for (ts,) in conn.execute(
            "SELECT ts FROM fetch_log WHERE endpoint = '1h' AND n_items > 0 AND ts >= ? AND ts < ?",
            (since, t0),
        )
        if ts not in suspects
    )
    window = indicators.spreads(baselines, pairs, t0, known)
    # Prices per dose as recent as the spread's: carried at most FFILL_H hours.
    last = indicators.newest_hour(t0, known)
    oldest = math.inf if last is None else last - indicators.FFILL_H * p
    mids = {
        item_id: (b.avg_low + b.avg_high) / 2
        for item_id, rows in baselines.items()
        for b in rows  # ascending, so the newest two-sided hour wins
        if b.avg_low is not None and b.avg_high is not None and b.ts in known and b.ts >= oldest
    }
    result = Relative(tuple(window), indicators.most_extreme(window), mids)
    _hour_relative = (key, result)
    return result


def relative_flags(conn: sqlite3.Connection, now: int, cfg: Config) -> dict[int, str]:
    """Each family item's relative-value flag (indicators.tag) where |z| >= THRESHOLD."""
    items = {item.item_id: item for f in reference_data.load_item_families() for item in f.items}
    out = {}
    for item_id, value in relative_value(conn, now, cfg).values.items():
        partner = items[value.partner]
        if text := indicators.tag(value, partner.name, partner.variant):
            out[item_id] = text
    return out


def _with_relative_value(
    conn: sqlite3.Connection, now: int, cfg: Config, cands: list[Candidate]
) -> list[Candidate]:
    """Add the relative-value flag and z to family items. Context only: no ranking, filter or
    pick reads flags or these numbers."""
    values = relative_value(conn, now, cfg).values
    if not values:
        return cands
    flags = relative_flags(conn, now, cfg)
    return [
        replace(
            c,
            flags=(*c.flags, flags[c.item_id]) if c.item_id in flags else c.flags,
            numbers={**c.numbers, "relative_z": values[c.item_id].z},
        )
        if c.item_id in values
        else c
        for c in cands
    ]


def recent_hours(
    conn: sqlite3.Connection, item_ids: Iterable[int], now: int, cfg: Config
) -> tuple[dict[int, tuple[Bucket, ...]], frozenset[int]]:
    """The last 26 closed hourly buckets of a few items (held stock), suspects excluded, and the
    known hours among them: enough for overnight_signals.held_call."""
    since = max(cfg.model_epoch, now - 26 * PERIOD_S["1h"])
    buckets = load_baseline(conn, item_ids, now, cfg, Params(baseline_days=26 / 24))
    suspects = quality.suspect_buckets(conn, "1h", since, now, share=cfg.suspect_share)
    known = frozenset(
        ts
        for (ts,) in conn.execute(
            "SELECT ts FROM fetch_log WHERE endpoint = '1h' AND n_items > 0"
            " AND ts >= ? AND ts <= ?",
            (since, now - PERIOD_S["1h"]),
        )
        if ts not in suspects
    )
    return buckets, known


def overnight_universe(
    conn: sqlite3.Connection, now: int, cfg: Config, bankroll: int
) -> frozenset[int]:
    """Items meeting the overnight rule's cheap universe checks, in one query over the 7 days of
    known hourly buckets before the decision hour: gp traded per day, the two-sided share of
    those hours, and two-sided trading in at least 2 of the last 4. The engine applies the same
    checks exactly; this only spares loading 15 days of history for illiquid items. Fixed for
    the decision hour, so cached like hour_baselines."""
    global _hour_universe
    t0 = now // PERIOD_S["1h"] * PERIOD_S["1h"]
    since = max(cfg.model_epoch, t0 - overnight_rule.TRAIL_DAYS * 86400)
    key = (t0, bankroll, fetch_version(conn, "1h", since, t0), replace(cfg, accounts_dir=None))
    hit = _hour_universe
    if hit is not None and hit[0] == key:
        return hit[1]
    stats = _universe_stats(conn, now, cfg)
    universe = frozenset(i for i, st in stats.items() if _in_universe(st, bankroll))
    _hour_universe = (key, universe)
    return universe


def _universe_stats(
    conn: sqlite3.Connection, now: int, cfg: Config, ids=None
) -> dict[int, tuple[float, bool]]:
    """Per item (every item, or only `ids`), over the 7 known days before the decision hour:
    (gp traded per day, both sides traded in at least half those hours and in at least 2 of the
    last 4). overnight_universe and the dip scan judge items on these."""
    t0 = now // PERIOD_S["1h"] * PERIOD_S["1h"]
    since = max(cfg.model_epoch, t0 - overnight_rule.TRAIL_DAYS * 86400)
    suspects = quality.suspect_buckets(conn, "1h", since, now, share=cfg.suspect_share)
    known = [
        ts
        for (ts,) in conn.execute(
            "SELECT ts FROM fetch_log WHERE endpoint = '1h' AND n_items > 0 AND ts >= ? AND ts < ?",
            (since, t0),
        )
        if ts not in suspects
    ]
    rows = _tuple_cursor(conn).execute(
        "SELECT item_id, sum(coalesce(avg_low, 0) * low_vol + coalesce(avg_high, 0) * high_vol),"
        " sum(avg_low IS NOT NULL AND avg_high IS NOT NULL),"
        " sum(ts >= ? AND avg_low IS NOT NULL), sum(ts >= ? AND avg_high IS NOT NULL)"
        " FROM bucket_1h WHERE ts IN (SELECT value FROM json_each(?))"
        + ("" if ids is None else " AND item_id IN (SELECT value FROM json_each(?))")
        + " GROUP BY item_id",
        (t0 - 4 * 3600, t0 - 4 * 3600, json.dumps(known))
        + (() if ids is None else (json.dumps(sorted(ids)),)),
    )
    days = max(len(known), 1) / 24
    return {
        item_id: (
            gp / days,
            two_sided >= overnight_rule.MIN_TWO_SIDED * len(known) * (1 - 1e-9)
            and min(lows, highs) >= 2,
        )
        for item_id, gp, two_sided, lows, highs in rows
    }


def _in_universe(stats: tuple[float, bool], bankroll: int) -> bool:
    gp_per_day, two_sided = stats
    floor = overnight_rule.MIN_TURNOVER_SHARE * max(0, bankroll) * (1 - 1e-9)
    return two_sided and gp_per_day >= floor


def fetch_version(conn: sqlite3.Connection, period: str, since: int, now: int) -> tuple:
    """Version the closed buckets and the observations that decide their usability."""
    # Match suspect_medians. A backfill just before the window can make
    # an in-window bucket suspect without changing its own fetch log row.
    warmup = 2 * quality.TRAILING_N * PERIOD_S[period]
    return tuple(
        conn.execute(
            "SELECT max(ts), max(fetched_at), count(*), sum(n_items), sum(revised)"
            " FROM fetch_log WHERE endpoint = ? AND ts >= ? AND ts <= ?",
            (period, since - warmup, now - PERIOD_S[period]),
        ).fetchone()
    )


def _reason_group(c: Candidate) -> str:
    # Engine reasons read "<what failed> (<numbers>)"; the part before the numbers is the group.
    return re.split(r" \(|:", c.reasons[0], maxsplit=1)[0] if c.reasons else "(no reason given)"


def _screen(
    conn: sqlite3.Connection,
    now: int,
    cfg: Config,
    params: Params,
    ctx: Context,
    limit_used: Mapping[int, int],
    limit_reset_at: Mapping[int, int],
    slots_free: int,
    mode: str = "session",
    ignored: frozenset[int] = frozenset(),
) -> tuple[list[Candidate], dict]:
    t0 = time.perf_counter()
    # Slot-sized profiles split the cash budget across the slots being planned.
    ctx = replace(ctx, slots=slots_free)
    active_buys = active_buy_items(conn, now)
    held_items = held_item_ids(conn, now, params.hold_no_rebuy_h)
    items, meta = load_stage1(
        conn, now, cfg, params, limit_used, active_buys, held_items, limit_reset_at
    )
    if ignored:
        # Items the player ignores are never candidates, so ranking and sizing give their slot
        # and cash to the next ones (ignore_list).
        items = [item for item in items if item.item_id not in ignored]
        meta["considered"] = len(items)
    t1 = time.perf_counter()
    rule = mode == "overnight"
    universe = overnight_universe(conn, now, cfg, ctx.bankroll) if rule else frozenset()

    def survives(item: ItemData) -> bool:
        if mode == "session":
            return score.prefilter(item, params, now)
        if (
            (item.members and not params.members)
            or filters.resale_supported(item.item_id)
            or item.active_buy
            or item.held_inventory
        ):
            return False
        return item.buy_limit is not None and item.item_id in universe

    survivors = {item.item_id for item in items if survives(item)}
    t2 = time.perf_counter()
    baselines = (
        # The whole universe, not just the survivors: it is fixed for the hour, so a change in
        # held or active items does not reload two weeks of history.
        hour_baselines(conn, universe | frozenset(survivors), now, cfg, params)
        if rule
        else session_baselines(conn, survivors, now, cfg, params)
    )
    tiers, summaries = calibration.capture_estimates(
        conn, now, cfg, *calibration.tier_priors(params)
    )
    baseline_ts = _baseline_ts(conn, now, cfg, params)
    t3 = time.perf_counter()
    # Items that failed prefilter are evaluated too, without a baseline: they stop at the same
    # recent-window stage, and that gives their reasons for the "filtered out" summary.
    evaluate = overnight_rule.evaluate if rule else score.evaluate
    cands = [
        evaluate(
            replace(item, baseline=baselines[item.item_id], baseline_ts=baseline_ts)
            if item.item_id in survivors
            else item,
            replace(
                params,
                capture=(
                    summaries[tiers[item.item_id]]["overnight_capture"]["estimate"]
                    if mode == "overnight"
                    else summaries[tiers[item.item_id]]["estimate"]
                ),
                kappa=summaries[tiers[item.item_id]]["kappa"],
            )
            if item.item_id in tiers
            else params,
            ctx,
        )
        for item in items
    ]
    group_names = {g.group_id: g.name for g in reference_data.load_buy_limit_groups()}
    cands = [
        replace(c, numbers={**c.numbers, "shared_group": group_names[c.buy_limit_group]})
        if c.buy_limit_group in group_names
        else c
        for c in cands
    ]
    t4 = time.perf_counter()
    if mode == "session":
        cands = _with_relative_value(conn, now, cfg, cands)
    t4r = time.perf_counter()
    ranked, plan = score.rank_plan(cands, params, ctx, free_slots=slots_free, mode=mode)
    item_by_id = {item.item_id: item for item in items}
    ranked = [
        replace(
            candidate,
            numbers={
                **candidate.numbers,
                "liquidity_tier": (
                    tiers[candidate.item_id] + 1 if candidate.item_id in tiers else None
                ),
                "buy_limit": item_by_id[candidate.item_id].buy_limit,
                "limit_remaining": (
                    None
                    if item_by_id[candidate.item_id].buy_limit is None
                    else max(
                        0,
                        item_by_id[candidate.item_id].buy_limit
                        - item_by_id[candidate.item_id].limit_used,
                    )
                ),
            },
        )
        for candidate in ranked
    ]
    if mode == "session":
        meta["volume_flips"] = max_order.volume_flips(ranked, params, ctx)
    t5 = time.perf_counter()

    def ms(a: float, b: float) -> int:
        return round((b - a) * 1000)

    meta |= plan | {
        "prefiltered": len(items) - len(survivors),  # dropped by prefilter
        "evaluated": len(survivors),  # with a baseline
        "passed": sum(c.passed for c in cands),
        "failures": dict(Counter(_reason_group(c) for c in cands if not c.passed).most_common()),
        "timings_ms": {
            "stage1": ms(t0, t1),
            "prefilter": ms(t1, t2),
            "baseline": ms(t2, t3),
            "evaluate": ms(t3, t4),
            "relative": ms(t4, t4r),
            "rank": ms(t4r, t5),
            "total": ms(t0, t5),
        },
        "free_slots": slots_free,
        "cached": False,
    }
    return ranked, meta


def run_screen(
    conn: sqlite3.Connection,
    now: int,
    cfg: Config,
    params: Params,
    ctx: Context,
    mode: str = "session",
    ignored: frozenset[int] = frozenset(),
) -> tuple[list[Candidate], dict]:
    """Stage 1 -> prefilter -> baseline for survivors -> evaluate -> rank.

    Same-second requests with identical inputs share a result. Decision time is an input: a
    moving horizon changes time-of-day flow, play windows and update risk even before a new
    market bucket arrives. `ctx.slots`, when set, replaces the free-slot count (planning and
    what-if budgets). `ignored` items are left out before anything is ranked. Treat the
    returned list and dict as read-only.
    """
    global _cached
    report = buy_limit_report(conn, now)
    limit_used = (
        _day_limit_used(conn, now, report) if mode == "session" else _limit_values(report, "used")
    )
    clear_by = _limit_values(report, "observed_clear_by") if mode == "overnight" else {}
    slots_free = free_slots(conn, params, now) if ctx.slots is None else ctx.slots
    recent_ts, excluded = recent_bucket_ts(conn, now, cfg, params.k_recent)
    newest_usable = recent_ts[-1] if recent_ts else None
    stale_after = bucket_stale_after_s("5m", cfg)
    if newest_usable is None or now - newest_usable > stale_after:
        return [], {
            "recent_ts": recent_ts,
            "suspect_excluded": excluded,
            "newest_ts": newest_usable,
            "considered": 0,
            "prefiltered": 0,
            "evaluated": 0,
            "passed": 0,
            "failures": {},
            "timings_ms": {},
            "free_slots": slots_free,
            "cached": False,
            "stale": True,
        }
    # The outer cache must cover the nested market scans, including their
    # hour-aligned windows when the decision falls partway through an hour.
    t0 = now // PERIOD_S["1h"] * PERIOD_S["1h"]
    if mode == "overnight":
        start = min(int(t0 - params.baseline_days * 86400), t0 - overnight_rule.TRAIL_DAYS * 86400)
    else:
        start = min(int(now - params.baseline_days * 86400), t0 - RELATIVE_HISTORY_S)
    key = (
        mode,
        now,
        db.account_path(cfg),
        fetch_version(conn, "5m", max(cfg.model_epoch, now - LOOKBACK_5M_S), now),
        fetch_version(conn, "1h", max(cfg.model_epoch, start), now),
        conn.execute("SELECT max(fetched_at) FROM latest").fetchone()[0],
        conn.execute("SELECT max(updated_at) FROM items").fetchone()[0],
        reference_data.load_buy_limit_groups(),
        tuple(sorted(_group_limits(conn).items())),
        params,
        ctx,
        cfg,
        tuple(sorted(limit_used.items())),
        tuple(sorted(clear_by.items())),
        active_buy_items(conn, now),
        held_item_ids(conn, now, params.hold_no_rebuy_h),
        slots_free,
        ignored,
    )
    with _screen_lock:
        hit = _cached
        if hit is not None and hit[0] == key:
            cands, meta = hit[1]
            return cands, {**meta, "cached": True}
        result = _screen(
            conn, now, cfg, params, ctx, limit_used, clear_by, slots_free, mode, ignored
        )
        _cached = (key, result)
        return result
