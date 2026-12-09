"""Shadow scores (DECISIONS 140): two tables fitted offline in `ml/` and scored next to each shown
row, so real outcomes can judge them. Nothing here feeds a pick, an order, a quantity, a price or
a call; the ranking code never imports this module. Pure: tables, buckets and `t` come in.

Features follow R22's feat22, from stored buckets known at decision time `t`:

- a 5m bucket counts from FIVE_KNOWN_S after its start, an hourly one from HOUR_KNOWN_S, so the
  windows end at the newest bucket each rule allows and nothing later is ever read;
- the 5m window is the N_FIVE bucket starts ending there (the newest 12 for most features, 24 for
  sig5 and since_low, 72 for dev6h); the hourly window the N_HOURS starts ending there (24 for
  dev24h and turnover, 168 for trend24_7d). A start with no stored bucket, or a suspect one the
  caller left out, counts as no trades.

Tables (JSON, see ml/README.md): `points` (R22's A8: integer gp per feature bin plus a base) and
`logistic` (R22's fill5 LR8: standardised terms, clipped at 4 sd, missing = the mean).
"""

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ge_advisor.engine.features import BUCKET_5M, HOUR
from ge_advisor.engine.fill import touch_capture
from ge_advisor.engine.max_order import ep2
from ge_advisor.engine.model import Bucket

FIVE_KNOWN_S = BUCKET_5M + 15  # fetched about 15 s after it closes (R9)
HOUR_KNOWN_S = HOUR + 10 * 60
N_FIVE = 72
N_HOURS = 168
POS_NEW_CLIP_BP = 500.0
POS_MED_CLIP_BP = 1000.0
Z_CLIP = 4.0

Features = dict[str, float | None]


def five_starts(t: int) -> list[int]:
    """The N_FIVE 5m bucket starts known at `t`, oldest first."""
    newest = (t - FIVE_KNOWN_S) // BUCKET_5M * BUCKET_5M
    return [newest - BUCKET_5M * k for k in range(N_FIVE - 1, -1, -1)]


def hour_starts(t: int) -> list[int]:
    """The N_HOURS hourly bucket starts known at `t`, oldest first."""
    newest = (t - HOUR_KNOWN_S) // HOUR * HOUR
    return [newest - HOUR * k for k in range(N_HOURS - 1, -1, -1)]


def _median(xs: Sequence[float]) -> float | None:
    return statistics.median(xs) if xs else None


def _log_ratio(a: float | None, b: float | None) -> float | None:
    return math.log(a / b) if a is not None and b is not None and a > 0 and b > 0 else None


def _diff_std(prices: Sequence[float | None]) -> float | None:
    """Population std of log changes between consecutive slots that both traded, in bp."""
    d = [
        math.log(b) - math.log(a)
        for a, b in zip(prices, prices[1:], strict=False)
        if a is not None and b is not None
    ]
    return statistics.pstdev(d) * 1e4 if d else None


def _since(window: Sequence[Bucket | None], side: str) -> float:
    """Buckets since the newest one that traded on `side` (0: the newest did), len if none."""
    for k, b in enumerate(reversed(window)):
        if b is not None and getattr(b, side) > 0:
            return float(k)
    return float(len(window))


def market_features(t: int, five: Mapping[int, Bucket], hours: Mapping[int, Bucket]) -> Features:
    """Bid-independent features at `t` from 5m and hourly buckets keyed by start."""
    w = [five.get(s) for s in five_starts(t)]
    h = [hours.get(s) for s in hour_starts(t)]
    r12, r24, r3 = w[-12:], w[-24:], w[-3:]
    lows12 = [b.avg_low for b in r12 if b is not None and b.avg_low is not None]
    highs12 = [b.avg_high for b in r12 if b is not None and b.avg_high is not None]
    lv12 = sum(b.low_vol for b in r12 if b is not None)
    hv12 = sum(b.high_vol for b in r12 if b is not None)
    lv3 = sum(b.low_vol for b in r3 if b is not None)
    hv3 = sum(b.high_vol for b in r3 if b is not None)
    move15 = None
    if len(lows12) >= 3:
        logs = [math.log(x) for x in lows12]
        move15 = statistics.stdev(b - a for a, b in zip(logs, logs[1:], strict=False)) * 3**0.5
    med12 = _median(lows12)
    med72 = _median([b.avg_low for b in w if b is not None and b.avg_low is not None])
    h24 = h[-24:]
    med24 = _median([b.avg_low for b in h24 if b is not None and b.avg_low is not None])
    med7d = _median([b.avg_low for b in h if b is not None and b.avg_low is not None])
    turnover = math.fsum(
        b.low_vol * b.avg_low for b in h24 if b is not None and b.avg_low is not None
    ) + math.fsum(b.high_vol * b.avg_high for b in h24 if b is not None and b.avg_high is not None)
    min_vol = min(lv12, hv12)
    return {
        "lv12": float(lv12),
        "hv12": float(hv12),
        "ofi12": (hv12 - lv12) / max(lv12 + hv12, 1) if lv12 + hv12 > 0 else 0.0,
        "ofi3": (hv3 - lv3) / max(lv3 + hv3, 1) if lv3 + hv3 > 0 else 0.0,
        "since_low": _since(r24, "low_vol"),
        "since_high": _since(r24, "high_vol"),
        "nbuck_low12": float(sum(1 for b in r12 if b is not None and b.low_vol > 0)),
        "nbuck_high12": float(sum(1 for b in r12 if b is not None and b.high_vol > 0)),
        "persist12": sum(
            1
            for b in r12
            if b is not None
            and b.avg_low is not None
            and b.avg_high is not None
            and b.avg_high > b.avg_low
        )
        / 12,
        "sig5": _diff_std([None if b is None else b.avg_low for b in r24]),
        "sig5h": _diff_std([None if b is None else b.avg_high for b in r24]),
        "move15": move15,
        "newest_low": lows12[-1] if lows12 else None,
        "med_low": med12,
        "med_high": _median(highs12),
        "dev6h": _log_ratio(med12, med72),
        "dev24h": _log_ratio(med12, med24),
        "trend24_7d": _log_ratio(med24, med7d),
        "turn24h_gp": turnover,
        "log_turn24": math.log10(1 + turnover),
        "min_vol": float(min_vol),
        "liq": math.log10(1 + min_vol),
    }


def bid_features(
    t: int, five: Mapping[int, Bucket], market: Features, bid: int, qty: int | None = None
) -> Features:
    """Features of a bid at `bid` (and an order of `qty`) against the 12 newest known 5m buckets:
    the touch curve's and the crossing volume's units (engine/fill.py) and its distance from the
    newest and the median instant-sell price."""
    r12 = [b for b in (five.get(s) for s in five_starts(t)[-12:]) if b is not None]
    touch = math.fsum(
        touch_capture((bid - b.avg_low) / bid * 1e4) * b.low_vol
        for b in r12
        if b.avg_low is not None
    )
    cross = sum(b.low_vol for b in r12 if b.avg_low is not None and b.avg_low <= bid)
    newest, med = market["newest_low"], market["med_low"]

    def clip(x: float, c: float) -> float:
        return min(c, max(-c, x))

    return {
        "touch12": touch,
        "cross12": float(cross),
        "log_touch": math.log10(1 + touch),
        "log_cross": math.log10(1 + cross),
        "pos_new_bp": None if newest is None else clip((bid - newest) / bid * 1e4, POS_NEW_CLIP_BP),
        "pos_med_bp": None if med is None else clip((bid - med) / bid * 1e4, POS_MED_CLIP_BP),
        "q_rel": None if qty is None else math.log10((qty + 1) / (touch + 1)),
        "log_bid": math.log10(bid),
    }


# --- tables ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Points:
    """An additive points table: base + one integer gp per feature bin. A value x falls in bin
    bisect_left(edges, x), so bin k covers edges[k-1] < x <= edges[k]; None scores `missing`."""

    version: str
    base: int
    slot_cash: int
    kappa: float
    features: tuple[tuple[str, tuple[float, ...], tuple[int, ...], int], ...]


@dataclass(frozen=True)
class Logistic:
    """P = 1 / (1 + exp(-(intercept + sum coef x clip((x - mean) / sd, +-Z_CLIP)))), a missing x
    counting as its mean."""

    version: str
    intercept: float
    terms: tuple[tuple[str, float, float, float], ...]  # feature, mean, sd, coef


def _number(x: object, kind: type = float) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float) if kind is float else int):
        raise ValueError(f"not a {kind.__name__}: {x!r}")
    if not math.isfinite(x):
        raise ValueError(f"not finite: {x!r}")
    return x


def _version(doc: Mapping) -> str:
    v = doc.get("version")
    if not isinstance(v, str) or not v or len(v) > 64:
        raise ValueError("version must be a short string")
    return v


def parse_points(doc: Mapping) -> Points:
    """A `points` table from its JSON; ValueError when anything is off."""
    feats = []
    for f in doc["features"]:
        edges = tuple(float(_number(e)) for e in f["edges"])
        points = tuple(int(_number(p, int)) for p in f["points"])
        if not isinstance(f["feature"], str) or len(points) != len(edges) + 1:
            raise ValueError("a feature needs a name and one more point than edges")
        if any(b <= a for a, b in zip(edges, edges[1:], strict=False)):
            raise ValueError("edges must increase")
        feats.append((f["feature"], edges, points, int(_number(f["missing"], int))))
    if not feats:
        raise ValueError("no features")
    slot_cash = int(_number(doc["slot_cash_gp"], int))
    if slot_cash <= 0:
        raise ValueError("slot_cash_gp must be positive")
    return Points(
        _version(doc),
        int(_number(doc["base"], int)),
        slot_cash,
        float(_number(doc["kappa_item_default"])),
        tuple(feats),
    )


def parse_logistic(doc: Mapping) -> Logistic:
    """A `logistic` table from its JSON; ValueError when anything is off."""
    terms = []
    for t in doc["terms"]:
        sd = float(_number(t["sd"]))
        if not isinstance(t["feature"], str) or sd <= 0:
            raise ValueError("a term needs a name and a positive sd")
        terms.append((t["feature"], float(_number(t["mean"])), sd, float(_number(t["coef"]))))
    if not terms:
        raise ValueError("no terms")
    return Logistic(_version(doc), float(_number(doc["intercept"])), tuple(terms))


def points_score(table: Points, x: Mapping[str, float | None]) -> int | None:
    """The table's gp for features `x`; None if a feature the table reads is not in `x` at all."""
    total = table.base
    for name, edges, points, missing in table.features:
        if name not in x:
            return None
        v = x[name]
        if v is None or not math.isfinite(v):
            total += missing
            continue
        lo, hi = 0, len(edges)
        while lo < hi:  # bisect_left
            mid = (lo + hi) // 2
            if edges[mid] < v:
                lo = mid + 1
            else:
                hi = mid
        total += points[lo]
    return total


def probability(table: Logistic, x: Mapping[str, float | None]) -> float | None:
    """The table's probability for features `x`; None if a term's feature is not in `x` at all."""
    z = table.intercept
    for name, mean, sd, coef in table.terms:
        if name not in x:
            return None
        v = x[name]
        if v is not None and math.isfinite(v):
            z += coef * min(Z_CLIP, max(-Z_CLIP, (v - mean) / sd))
    return 1 / (1 + math.exp(-z)) if z > -700 else 0.0


def a8_features(
    table: Points,
    market: Features,
    *,
    bid: int,
    unit_profit: int,
    e_buy_rank: float,
    e_sell_rank: float,
    limit_remaining: int,
) -> Features | None:
    """R22's A8 inputs for one Buy now quote (the plus-1 gp fresh quote): the live rank score
    (max_order.ep2 at crossing-volume flow) and the order cash measured, as A8 was fitted, at one
    slot of the table's `slot_cash` capped by the remaining buy limit; the item record kappa at
    the table's no-record value. None outside the table's domain (no unit fits the slot)."""
    if bid <= 0:
        return None
    q = min(limit_remaining, table.slot_cash // bid)
    if q <= 0:
        return None
    rank_ep = ep2(q, unit_profit, e_buy_rank, e_sell_rank)["EP"]
    margin_bp = unit_profit / bid * 1e4
    sig5 = market["sig5"]
    return {
        "log_turn24": market["log_turn24"],
        "log_rank_ep": math.log10(1 + max(rank_ep, 0.0)),
        "margin_bp": margin_bp,
        "edge_sig": None if sig5 is None else margin_bp / max(sig5 * 3**0.5, 1.0),
        "log_up": math.log10(max(unit_profit, 1)),
        "log_bid": math.log10(bid),
        "kappa_item": table.kappa,
        "log_cash": math.log10(q * bid),
    }


@dataclass(frozen=True)
class Tables:
    a8: Points | None
    fill5: Logistic | None


@dataclass(frozen=True)
class Scores:
    a8: int | None
    a8_version: str | None
    fill5: float | None
    fill5_version: str | None


def _int(x: object) -> int | None:
    return x if type(x) is int else None


def _num(x: object) -> float | None:
    return float(x) if type(x) in (int, float) and math.isfinite(x) else None


def row_scores(
    tables: Tables,
    t: int,
    five: Mapping[int, Bucket],
    hours: Mapping[int, Bucket],
    *,
    mode: str,
    bid: int,
    numbers: Mapping,
) -> Scores:
    """Both shadow scores of one shown row at `t`: fill5 for the bid it shows, A8 (Buy now rows
    only) at the plus-1 gp quote the row was priced from (a bid placement test row keeps it in
    `control_bid`). A score whose inputs are missing is None, and so is its version."""
    m = market_features(t, five, hours)
    a8 = fill5 = None
    if tables.fill5 is not None:
        fill5 = probability(tables.fill5, m | bid_features(t, five, m, bid))
    if tables.a8 is not None and mode == "flip_now":
        control = _int(numbers.get("control_bid")) or _int(numbers.get("bid"))
        profit = _int(numbers.get("unit_profit"))
        shown = _int(numbers.get("bid"))
        e_buy, e_sell = _num(numbers.get("E_buy_rank")), _num(numbers.get("E_sell_rank"))
        remaining = _int(numbers.get("limit_remaining"))
        if None not in (control, profit, shown, e_buy, e_sell, remaining):
            x = a8_features(
                tables.a8,
                m,
                bid=control,
                unit_profit=profit + shown - control,  # net(ask) - bid, at the control's bid
                e_buy_rank=e_buy,
                e_sell_rank=e_sell,
                limit_remaining=remaining,
            )
            a8 = None if x is None else points_score(tables.a8, x)
    return Scores(
        a8,
        None if a8 is None else tables.a8.version,
        fill5,
        None if fill5 is None else tables.fill5.version,
    )
