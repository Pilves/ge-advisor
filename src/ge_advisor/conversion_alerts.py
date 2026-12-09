"""Conversions paying unusually well right now (engine/conversions.py, R27): the hourly scan over
the stored hourly buckets (no API calls), cached for the hour like the screener's dip scan and
warmed by ingest after each hourly fetch, and the rows the cockpit shows."""

import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace

from ge_advisor import db, quality, reference_data, screener
from ge_advisor.config import Config
from ge_advisor.engine import conversions
from ge_advisor.engine.conversions import HOUR, Reading
from ge_advisor.engine.model import Params

# Hours one scan reads: the newest closed hour and the one before, each one's trailing window,
# and a day more for consumable prices and the volumes that size a position.
SPAN_H = conversions.WINDOW_H + 2 + conversions.PRICE_FRESH_H


@dataclass(frozen=True)
class HourScan:
    newest: int | None  # the newest closed hour read
    readings: dict[str, tuple[Reading | None, Reading | None]]  # key -> (newest, the hour before)
    limits: dict[int, int]  # buy limits of the legs


_hour: tuple[tuple, HourScan] | None = None


def _version(conn: sqlite3.Connection, since: int, end: int) -> tuple:
    # Backfilled or revised hours change history without changing the newest hour.
    return tuple(
        conn.execute(
            "SELECT max(ts), max(fetched_at), count(*), sum(n_items), sum(revised)"
            " FROM fetch_log WHERE endpoint = '1h' AND ts >= ? AND ts < ?",
            (since, end),
        ).fetchone()
    )


@screener.one_market_reader
def hour_scan(conn: sqlite3.Connection, now: int, cfg: Config) -> HourScan:
    """Every reference conversion's readings at the newest closed hour fetched and the hour
    before. Fixed until a newer hour arrives (or history is revised), so cached by that rather
    than by the clock: a page early in an hour, before its bucket is fetched, reuses it."""
    global _hour
    (fetched,) = conn.execute(
        "SELECT max(ts) FROM fetch_log WHERE endpoint = '1h' AND n_items > 0 AND ts < ?",
        (now // HOUR * HOUR,),
    ).fetchone()
    if fetched is None or fetched < now // HOUR * HOUR - 2 * HOUR:
        return HourScan(None, {}, {})
    end = fetched + HOUR
    since = max(cfg.model_epoch, end - SPAN_H * HOUR)
    mapping_version = conn.execute("SELECT max(updated_at) FROM items").fetchone()[0]
    key = (end, _version(conn, since, end), mapping_version, replace(cfg, accounts_dir=None))
    hit = _hour
    if hit is not None and hit[0] == key:
        return hit[1]
    suspects = quality.suspect_buckets(conn, "1h", since, end, share=cfg.suspect_share)
    newest = max(
        (
            ts
            for (ts,) in conn.execute(
                "SELECT ts FROM fetch_log WHERE endpoint = '1h' AND n_items > 0"
                " AND ts >= ? AND ts < ?",
                (since, end),
            )
            if ts not in suspects
        ),
        default=None,
    )
    scan = HourScan(None, {}, {})
    if newest is not None:
        convs = reference_data.load_conversions()
        ids = sorted(set().union(*(c.items for c in convs)))

        def series_for(item_ids, hours):
            baseline = Params(baseline_days=hours / 24)
            return {
                item_id: {b.ts: b for b in rows}
                for item_id, rows in screener.load_baseline(
                    conn, item_ids, end, cfg, baseline
                ).items()
            }

        exempt = reference_data.load_tax_exempt()
        recent = series_for(ids, (end - newest) // HOUR + conversions.PRICE_FRESH_H + 1)
        convs = tuple(
            c
            for c in convs
            if all(
                conversions.can_reach_floor(conversions.quote(c, recent, t, exempt))
                for t in (newest, newest - HOUR)
            )
        )
        ids = sorted({item for c in convs for item in c.items})
        series = series_for(ids, SPAN_H) if convs else {}
        limits = {
            item_id: limit
            for item_id, limit in conn.execute(
                "SELECT item_id, buy_limit FROM items"
                " WHERE item_id IN (SELECT value FROM json_each(?))",
                (json.dumps(ids),),
            )
            if limit
        }
        scan = HourScan(
            newest,
            {c.key: conversions.readings(c, series, newest, limits, exempt) for c in convs},
            limits,
        )
    _hour = (key, scan)
    return scan


def warm(cfg: Config, now: int) -> None:
    """Fill the hour's scan on a connection of its own (ingest runs this after hourly fetches)."""
    with closing(db.market_connection(cfg, readonly=True)) as conn, conn:
        conn.execute("BEGIN")
        hour_scan(conn, now, cfg)


def rows(
    conn: sqlite3.Connection,
    now: int,
    cfg: Config,
    bankroll: int,
    coins: int,
    hidden: frozenset[str],
) -> list[dict]:
    """The conversions unusual now at this bankroll and not hidden, best extra per clicking hour
    first: what to buy and sell at the newest hour's prices, gp per action and per clicking hour
    now and normally (the trailing median), and the actions the coins and buy limits left allow."""
    scan = hour_scan(conn, now, cfg)
    if scan.newest is None or scan.newest < now // HOUR * HOUR - 2 * HOUR:
        return []  # the hourly feed is behind: nothing to say about now
    found = [
        (c, scan.readings[c.key][0])
        for c in reference_data.load_conversions()
        if c.key not in hidden
        and c.key in scan.readings
        and conversions.unusual(*scan.readings[c.key], bankroll)
    ]
    if not found:
        return []
    used = screener.load_limit_used(conn, now)
    out = []
    for c, r in found:
        q = r.quote
        bought_legs = c.inputs + c.consumables
        if any(leg.item_id not in scan.limits for leg in bought_legs):
            continue
        left = {
            leg.item_id: scan.limits[leg.item_id] - used.get(leg.item_id, 0) for leg in bought_legs
        }
        n = conversions.actions_allowed(c, q.cost, coins, left)
        bound = "coins" if n == max(0, coins) // q.cost else "buy limit"
        position = conversions.position_actions(r, bankroll)
        if position < n:
            n, bound = position, "position cap"
        whole = conversions.affordable_batch(
            c, q, n, min(coins, bankroll // conversions.POSITION_SLOTS)
        )
        if whole < n:
            n, bound = (
                whole,
                "coins" if coins <= bankroll // conversions.POSITION_SLOTS else "position cap",
            )
        if n <= 0:
            continue
        rate = c.actions_per_hour
        out.append(
            {
                "key": c.key,
                "name": c.name,
                "action": c.action,
                "requirements": c.requirements,
                "source": c.source,
                "buys": [
                    (leg, price, math.ceil(n * leg.qty))
                    for leg, price in zip(
                        c.inputs + c.consumables, q.buy + q.consumables, strict=True
                    )
                ],
                "sells": [(leg, price) for leg, price in zip(c.outputs, q.sell, strict=True)],
                "coins_out": c.coins_out,
                "per_action": math.floor(q.margin),
                "normal_action": round(r.median),
                "per_hour": math.floor(q.margin * rate),
                "normal_hour": round(r.median * rate),
                "actions": n,
                "bound": bound,
                "profit": math.floor(q.margin * n),
                "ts": r.ts,
            }
        )
    out.sort(key=lambda row: (row["normal_hour"] - row["per_hour"], row["name"]))
    return out
