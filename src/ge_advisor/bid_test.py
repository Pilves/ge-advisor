"""The bid placement test's record (engine/placement.py): its state, and how the owner's test buys
fared per arm. The verdict is the owner's; nothing here feeds back into the arms.

A buy counts when the event log links it to a shown row with an arm and it was placed at exactly
that row's bid (event_offer_links.bid_test = 1). Per price tier (the reference price under 1,000
gp or not) and arm:

- the chance of a first fill within 5 and 15 min: Kaplan-Meier, the clock stopping as in
  fill_record (a cancellation, the first logout after placement, the clear, or now). The owner
  cancels slow bids, so this estimate depends on informative stops that may differ across arms;
- the observed share filled within 15 and 60 min, averaged over all orders of that age;
  each order contributes its exact fills seen up to its observation stop;
- the price improvement over the +1 gp bid on the units filled, gp per unit and bp of the price;
- the markout: each fill's after-tax edge 15 and 60 min later against the 15-min price the app
  lists at (positions.market_ask), gp per unit and bp of the price paid; fills whose horizon has
  not passed yet wait;
- realised profit per placed order by six hours, plus profit per original unit sold at a known
  cost to date.

Intervals are 95% percentile bootstraps over offers; differences against +1 gp use the same
resamples. The paired view takes items that ran in an arm and in +1 gp within a tier.

The statistics are pure (`outcomes`); the rest reads the database.
"""

import bisect
import json
import math
import random
import sqlite3
import statistics
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ge_advisor import db, fill_record, lead, reference_data
from ge_advisor.config import Config
from ge_advisor.engine.features import BUCKET_5M, HOUR
from ge_advisor.engine.model import Bucket
from ge_advisor.engine.placement import ARMS, HORIZON_S
from ge_advisor.engine.positions import RECENT_S, market_ask
from ge_advisor.engine.tax import net_proceeds

TARGET = 150  # test buys per arm and price tier before anything is concluded
MAX_DAYS = 14
TIER_EDGE = 1_000  # gp: 1 gp is 10 bp or more under it
TIERS = ("under_1k", "over_1k")
FIRST_S = (300, HORIZON_S)
SHARE_S = (HORIZON_S, 3_600)
PROFIT_HORIZON_S = 6 * HOUR
MARKOUT_S = (HORIZON_S, 3_600)
BOOTSTRAP = 400
SEED = 20261118
STARTED_KEY = "bid_experiment.started"


def tier(ref: float) -> str:
    return TIERS[0] if round(ref) < TIER_EDGE else TIERS[1]


# --- state --------------------------------------------------------------------------------------


def started(conn: sqlite3.Connection) -> int | None:
    row = conn.execute("SELECT value_json FROM settings WHERE key = ?", (STARTED_KEY,)).fetchone()
    return None if row is None else json.loads(row[0])


def mark_started(conn: sqlite3.Connection, now: int) -> None:
    """The test's clock starts when a row with an arm is first recorded as shown."""
    conn.execute(
        "INSERT OR IGNORE INTO settings (key, value_json) VALUES (?, ?)",
        (STARTED_KEY, json.dumps(now)),
    )


def counts(conn: sqlite3.Connection) -> dict[tuple[str, str], int]:
    """Test buys per (tier, arm)."""
    out = {(t, a): 0 for t in TIERS for a in ARMS}
    for arm, ref in conn.execute(
        "SELECT bid_arm, bid_ref FROM event_offer_links WHERE bid_test = 1"
    ):
        out[tier(ref), arm] += 1
    return out


def stop_reason(n: Mapping[tuple[str, str], int], start: int | None, now: int) -> str | None:
    """'days' after MAX_DAYS from the start, 'target' once every arm has TARGET test buys in both
    tiers, else None (still assigning)."""
    if start is not None and now >= start + MAX_DAYS * 86_400:
        return "days"
    if all(n.get((t, a), 0) >= TARGET for t in TIERS for a in ARMS):
        return "target"
    return None


def status(conn: sqlite3.Connection, now: int, on: bool) -> dict:
    """on (the setting), started, counts, stopped ('days' / 'target' / None) and assigning:
    whether rows get arms now. A stopped test assigns none until the owner decides."""
    start, n = started(conn), counts(conn)
    stopped = stop_reason(n, start, now)
    return {
        "on": on,
        "started": start,
        "counts": n,
        "total": sum(n.values()),
        "target_total": TARGET * len(TIERS) * len(ARMS),
        "stopped": stopped,
        "assigning": on and stopped is None,
        "day": None if start is None else min(MAX_DAYS, (now - start) // 86_400 + 1),
        "ends": None if start is None else start + MAX_DAYS * 86_400,
    }


# --- outcomes -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Buy:
    offer_id: int
    item_id: int
    arm: str
    ref: float
    total: int
    placed: int
    stop: int  # where its clock stops (fill_record.clock_stop)
    fills: tuple[tuple[int, int, int | None], ...]  # seen as they happened by `stop`: ts, qty, gp
    priced: tuple[int, int]  # every fill with a known gp: units, gp
    sold: tuple[int, int]  # units sold so far with a known cost, their profit after tax
    exempt: bool
    realised_6h: int | None = None  # unknown if profit or its timing is ambiguous

    @property
    def control(self) -> int:
        return round(self.ref) + 1


@dataclass(frozen=True)
class _Row:
    """One buy reduced to what the statistics need."""

    item_id: int
    first: tuple[int, bool]  # time to the first fill, or to the stop
    shares: tuple[float | None, ...]  # one cumulative share per mature SHARE_S horizon
    age: int
    realised_6h: int | None
    improve: tuple[int, int, int]  # gp under the +1 bid, units, gp paid
    marks: tuple[tuple[int, int, int], ...]  # per MARKOUT_S: edge gp, units, gp paid
    sold: tuple[int, int]


def _row(b: Buy, buckets: Sequence[Bucket], now: int, through: int) -> _Row:
    first = (b.fills[0][0] - b.placed, True) if b.fills else (b.stop - b.placed, False)
    age = through - b.placed
    shares = tuple(
        sum(qty for ts, qty, _ in b.fills if ts <= b.placed + h) / b.total if age >= h else None
        for h in SHARE_S
    )
    starts = [x.ts for x in buckets]
    marks = []
    for h in MARKOUT_S:
        edge = units = paid = 0
        for ts, qty, gp in b.fills:
            at = ts + h
            if gp is None or at > now:
                continue
            lo = bisect.bisect_left(starts, at - RECENT_S - BUCKET_5M)
            ask = market_ask(buckets[lo : bisect.bisect_right(starts, at - BUCKET_5M)], at)
            if ask is None:
                continue
            edge += net_proceeds(ask, b.exempt) * qty - gp
            units += qty
            paid += gp
        marks.append((edge, units, paid))
    units, gp = b.priced
    return _Row(
        b.item_id,
        first,
        shares,
        age,
        b.realised_6h,
        (b.control * units - gp, units, gp),
        tuple(marks),
        b.sold,
    )


def _first_within(rows: Sequence[_Row], t: int) -> float | None:
    return fill_record.kaplan_meier((r.first for r in rows), t) if rows else None


def _per_unit(gp: int, units: int) -> float | None:
    return gp / units if units else None


def _bp(gp: int, paid: int) -> float | None:
    return gp / paid * 1e4 if paid else None


def _stats(rows: Sequence[_Row]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for t in FIRST_S:
        out[f"first_{t // 60}"] = _first_within(rows, t)
    for i, t in enumerate(SHARE_S):
        shares = [r.shares[i] for r in rows if r.shares[i] is not None]
        out[f"share_{t // 60}"] = statistics.fmean(shares) if shares else None
    gp, units, paid = (sum(r.improve[i] for r in rows) for i in range(3))
    out["improve_gp"], out["improve_bp"] = _per_unit(gp, units), _bp(gp, paid)
    for i, h in enumerate(MARKOUT_S):
        edge, units, paid = (sum(r.marks[i][j] for r in rows) for j in range(3))
        out[f"mark_{h // 60}_gp"] = _per_unit(edge, units)
        out[f"mark_{h // 60}_bp"] = _bp(edge, paid)
    units, profit = sum(r.sold[0] for r in rows), sum(r.sold[1] for r in rows)
    out["realised_gp"] = _per_unit(profit, units)
    profits = [r.realised_6h for r in rows if r.age >= PROFIT_HORIZON_S]
    out["gp_per_order_6h"] = statistics.fmean(profits) if profits and None not in profits else None
    return out


METRICS = (
    ("first_5", "First fill ≤ 5 min", "share"),
    ("first_15", "First fill ≤ 15 min", "share"),
    ("share_15", "Fill share observed by 15 min", "share"),
    ("share_60", "Fill share observed by 60 min", "share"),
    ("improve_gp", "Under the +1 gp bid, gp/unit", "gp"),
    ("improve_bp", "Under the +1 gp bid, bp", "bp"),
    ("mark_15_gp", "Edge at 15 min, gp/unit", "gp"),
    ("mark_15_bp", "Edge at 15 min, bp", "bp"),
    ("mark_60_gp", "Edge at 60 min, gp/unit", "gp"),
    ("mark_60_bp", "Edge at 60 min, bp", "bp"),
    ("gp_per_order_6h", "Realised at 6 h, gp/placed order", "gp"),
    ("realised_gp", "Realised, gp/unit sold", "gp"),
)


def _interval(values: Iterable[float | None]) -> tuple[float, float] | None:
    vals = sorted(v for v in values if v is not None)
    if len(vals) < 20:
        return None
    return vals[int(0.025 * (len(vals) - 1))], vals[math.ceil(0.975 * (len(vals) - 1))]


def _paired(by_arm: Mapping[str, Sequence[_Row]], rng: random.Random) -> dict:
    """Per arm against +1 gp, over items that ran in both: the mean per-item difference in the
    share of offers with a first fill within 15 min (offers stopped earlier unfilled left out) and
    in the 60-min edge in bp."""

    def per_item(rows: Sequence[_Row]) -> dict[int, tuple[float | None, float | None]]:
        groups: dict[int, list[_Row]] = {}
        for r in rows:
            groups.setdefault(r.item_id, []).append(r)
        out = {}
        for item, rs in groups.items():
            known = [r for r in rs if r.first[1] or r.first[0] >= FIRST_S[1]]
            fill = (
                sum(r.first[1] and r.first[0] <= FIRST_S[1] for r in known) / len(known)
                if known
                else None
            )
            edge, _, paid = (sum(r.marks[1][j] for r in rs) for j in range(3))
            out[item] = (fill, _bp(edge, paid))
        return out

    control = per_item(by_arm["plus1"])
    out = {}
    for arm in ARMS[1:]:
        mine = per_item(by_arm[arm])
        items = sorted(set(mine) & set(control))
        diffs = []
        for k in (0, 1):
            d = [
                mine[i][k] - control[i][k]
                for i in items
                if mine[i][k] is not None and control[i][k] is not None
            ]
            boots = (
                [statistics.fmean(rng.choices(d, k=len(d))) for _ in range(BOOTSTRAP)] if d else []
            )
            diffs.append(
                {"n": len(d), "mean": statistics.fmean(d) if d else None, "ci": _interval(boots)}
            )
        out[arm] = {"items": len(items), "fill_15": diffs[0], "mark_60_bp": diffs[1]}
    return out


def outcomes(
    buys: Iterable[Buy],
    buckets: Mapping[int, Sequence[Bucket]],
    now: int,
    seed: int = SEED,
    *,
    through: int | None = None,
) -> dict:
    """Per tier: per arm n offers, offers with a fill, fills, each METRICS value with its
    interval, the difference against +1 gp with its interval, and the paired view by item."""
    rng = random.Random(seed)
    rows: dict[str, dict[str, list[_Row]]] = {t: {a: [] for a in ARMS} for t in TIERS}
    filled: dict[tuple[str, str], list[int]] = {}
    covered = min(now, through) if through is not None else now
    for b in buys:
        rows[tier(b.ref)][b.arm].append(_row(b, buckets.get(b.item_id, ()), now, covered))
        n = filled.setdefault((tier(b.ref), b.arm), [0, 0])
        n[0] += b.priced[0] > 0
        n[1] += len(b.fills)
    out = {}
    for t in TIERS:
        boots = {
            a: [_stats(rng.choices(rs, k=len(rs))) for _ in range(BOOTSTRAP)] if rs else []
            for a, rs in rows[t].items()
        }
        arms = {}
        base = _stats(rows[t]["plus1"])
        for a in ARMS:
            point = _stats(rows[t][a])
            metrics = {}
            for key, _, _ in METRICS:
                diff = None
                if a != "plus1" and point[key] is not None and base[key] is not None:
                    diff = {
                        "value": point[key] - base[key],
                        "ci": _interval(
                            None if x[key] is None or y[key] is None else x[key] - y[key]
                            for x, y in zip(boots[a], boots["plus1"], strict=True)
                        ),
                    }
                metrics[key] = {
                    "value": point[key],
                    "ci": _interval(x[key] for x in boots[a]) if point[key] is not None else None,
                    "diff": diff,
                }
            n = filled.get((t, a), [0, 0])
            mature = [r for r in rows[t][a] if r.age >= PROFIT_HORIZON_S]
            arms[a] = {
                "n": len(rows[t][a]),
                "filled": n[0],
                "fills": n[1],
                "metrics": metrics,
                "profit_mature": len(mature),
                "profit_priced": sum(r.realised_6h is not None for r in mature),
            }
        out[t] = {"arms": arms, "paired": _paired(rows[t], rng)}
    return out


# --- reading the ledger ---------------------------------------------------------------------


def _realised_by(conn: sqlite3.Connection, offer_id: int, end: int, through: int) -> int | None:
    """Realised net GP from this order by the deadline, including zero for no recorded sales."""
    if (
        end > through
        or conn.execute(
            "SELECT 1 FROM event_decant_lots WHERE buy_offer_id = ? AND ts <= ? LIMIT 1",
            (offer_id, end),
        ).fetchone()
    ):
        return None  # transformed units may no longer link to their original order
    profit = 0
    for ts, gp, basis, low, placed in conn.execute(
        "SELECT t.sold_ts, t.profit_gp, f.basis, f.low_ts, s.placed_ts FROM event_trips t "
        "JOIN event_fills f ON f.fill_id = t.sell_fill_id "
        "JOIN event_fills b ON b.fill_id = t.lot_id AND b.offer_id = t.buy_offer_id "
        "JOIN event_offers s ON s.offer_id = t.sell_offer_id "
        "WHERE t.buy_offer_id = ? AND t.sold_ts <= ?",
        (offer_id, through),
    ):
        if ts <= end:
            if gp is None:
                return None
            profit += gp
        elif basis != "exact" and (low is None or low < end) and (placed is None or placed <= end):
            # The fill was strictly after its interval start but can coincide with placement.
            return None
    return profit


def load_buys(
    conn: sqlite3.Connection, now: int, picks: Iterable[tuple[int, str, float]]
) -> list[Buy]:
    """TestBuys for (offer_id, arm, reference price) of buy offers placed in the event log."""
    exempt = reference_data.load_tax_exempt()
    through = fill_record.observed_until(conn, now)
    if through is None:
        return []
    ends = fill_record.session_ends(conn, through)
    out = []
    for offer_id, arm, ref in picks:
        o = conn.execute(
            "SELECT item_id, total, placed_ts, ended, ended_ts, cleared_ts, unobserved "
            "FROM event_offers WHERE offer_id = ? AND side = 'buy' "
            "AND placed_ts IS NOT NULL AND placed_ts <= ?",
            (offer_id, through),
        ).fetchone()
        if o is None:
            continue
        cancelled = o["ended_ts"] if o["ended"] == "cancelled" else None
        stop = fill_record.clock_stop(o["placed_ts"], ends, through, o["cleared_ts"], cancelled)
        fills = conn.execute(
            "SELECT ts, qty, gp, gp_known, basis FROM event_fills WHERE offer_id = ? "
            "AND ts <= ? ORDER BY ts, fill_id",
            (offer_id, through),
        ).fetchall()
        seen = tuple(
            (f["ts"], f["qty"], f["gp"] if f["gp_known"] else None)
            for f in fills
            if f["basis"] == "exact" and f["ts"] <= stop
        )
        priced = [f for f in fills if f["gp_known"]]
        out.append(
            Buy(
                offer_id=offer_id,
                item_id=o["item_id"],
                arm=arm,
                ref=ref,
                total=o["total"],
                placed=o["placed_ts"],
                stop=stop,
                fills=seen,
                priced=(sum(f["qty"] for f in priced), sum(f["gp"] for f in priced)),
                sold=lead.original_lot_sales(conn, offer_id, through),
                exempt=o["item_id"] in exempt,
                realised_6h=None
                if o["unobserved"]
                else _realised_by(conn, offer_id, o["placed_ts"] + PROFIT_HORIZON_S, through),
            )
        )
    return out


def market(conn: sqlite3.Connection, buys: Sequence[Buy], now: int) -> dict[int, list[Bucket]]:
    """The 5m buckets the markouts read: from each item's first test buy to now, ascending."""
    out: dict[int, list[Bucket]] = {}
    since: dict[int, int] = {}
    for b in buys:
        since[b.item_id] = min(since.get(b.item_id, b.placed), b.placed)
    for item_id, start in since.items():
        out[item_id] = [
            Bucket(*row)
            for row in conn.execute(
                "SELECT ts, avg_high, high_vol, avg_low, low_vol FROM bucket_5m "
                "WHERE item_id = ? AND ts >= ? AND ts <= ? ORDER BY ts",
                (item_id, start - HOUR, now),
            )
        ]
    return out


_lock = threading.Lock()
_cached: tuple[tuple, dict] | None = None


def load(conn: sqlite3.Connection, now: int, cfg: Config) -> dict:
    """outcomes() of the test buys, kept until the event log grows or five minutes pass."""
    global _cached
    newest = conn.execute("SELECT max(event_id) FROM ge_bridge_events").fetchone()[0]
    through = fill_record.observed_until(conn, now)
    key = (str(db.account_path(cfg)), newest, through, now // BUCKET_5M)
    with _lock:
        if _cached is not None and _cached[0] == key:
            return _cached[1]
        picks = conn.execute(
            "SELECT offer_id, bid_arm, bid_ref FROM event_offer_links WHERE bid_test = 1 "
            "ORDER BY offer_id"
        ).fetchall()
        buys = load_buys(conn, now, [tuple(p) for p in picks])
        result = outcomes(buys, market(conn, buys, now), now, through=through)
        _cached = (key, result)
        return result


# --- what can be said ---------------------------------------------------------------------------

LABELS = {"plus1": "+1 gp", "join": "Join", "deep": "25 bp under"}
TIER_LABELS = {"under_1k": "Under 1,000 gp", "over_1k": "1,000 gp and over"}


def _clear(diff: dict | None) -> bool:
    """The difference's interval excludes zero."""
    return bool(diff and diff["ci"] and (diff["ci"][0] > 0 or diff["ci"][1] < 0))


def _compare(label: str, fill: dict | None, kept: dict | None) -> str:
    if not fill or fill["value"] is None or not fill["ci"]:
        first = f"{label}: no comparable first fills yet"
    else:
        lo, hi = (100 * x for x in fill["ci"])
        if _clear(fill):
            more = "more" if fill["value"] > 0 else "less"
            first = (
                f"{label} got a first fill within 15 min {abs(fill['value']) * 100:.0f} points "
                f"{more} often than +1 gp ({lo:+.0f} to {hi:+.0f})"
            )
        else:
            first = (
                f"{label} showed no measurable difference from +1 gp in first fills within "
                f"15 min ({lo:+.0f} to {hi:+.0f} points)"
            )
    if not kept or kept["value"] is None or not kept["ci"]:
        return f"{first}; no 60-min markouts to compare yet."
    lo, hi = kept["ci"]
    if _clear(kept):
        more = "more" if kept["value"] > 0 else "less"
        return (
            f"{first}, and kept {abs(kept['value']):,.1f} gp {more} per unit 60 min after the "
            f"fill ({lo:+,.1f} to {hi:+,.1f})."
        )
    return (
        f"{first}, and no measurable difference in the edge kept 60 min after the fill "
        f"({lo:+,.1f} to {hi:+,.1f} gp per unit)."
    )


def conclusions(result: Mapping[str, dict]) -> dict[str, list[str]]:
    """Per tier, what the outcomes allow saying: nothing before every arm has TARGET test buys;
    after that, a difference from +1 gp only where its 95% interval excludes zero."""
    out = {}
    for t in TIERS:
        arms = result[t]["arms"]
        fewest = min(arms[a]["n"] for a in ARMS)
        if fewest < TARGET:
            out[t] = [
                f"{fewest} of the {TARGET} test buys needed in the arm with the fewest: too few to "
                "conclude anything. The ranges show how wide the uncertainty still is."
            ]
            continue
        out[t] = [
            _compare(
                LABELS[a],
                arms[a]["metrics"]["first_15"]["diff"],
                arms[a]["metrics"]["mark_60_gp"]["diff"],
            )  # fmt: skip
            for a in ARMS[1:]
        ]
    return out
