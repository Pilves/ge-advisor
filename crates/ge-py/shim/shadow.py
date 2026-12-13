"""Argument and record conversions for ge_core::shadow."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ge_advisor.engine._bridge import call as _native

from ge_advisor.engine.features import BUCKET_5M, HOUR
from ge_advisor.engine.model import Bucket

FIVE_KNOWN_S = BUCKET_5M + 15

HOUR_KNOWN_S = HOUR + 10 * 60

N_FIVE = 72

N_HOURS = 168

POS_NEW_CLIP_BP = 500.0

POS_MED_CLIP_BP = 1000.0

Z_CLIP = 4.0

Features = dict[str, float | None]


def five_starts(t: int) -> list[int]:
    return _native("shadow.five_starts", t)


def hour_starts(t: int) -> list[int]:
    return _native("shadow.hour_starts", t)


def _diff_std(prices: Sequence[float | None]) -> float | None:
    return _native("shadow.diff_std", prices)


def market_features(t: int, five: Mapping[int, Bucket], hours: Mapping[int, Bucket]) -> Features:
    return _native("shadow.market_features", t, five, hours)


def bid_features(
    t: int, five: Mapping[int, Bucket], market: Features, bid: int, qty: int | None = None
) -> Features:
    return _native("shadow.bid_features", t, five, market, bid, qty)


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
    terms: tuple[tuple[str, float, float, float], ...]


def parse_points(doc: Mapping) -> Points:
    r = _native("shadow.parse_points", doc)
    r["features"] = tuple(
        (key, tuple(edges), tuple(bins), missing) for key, edges, bins, missing in r["features"]
    )
    return Points(**r)


def parse_logistic(doc: Mapping) -> Logistic:
    r = _native("shadow.parse_logistic", doc)
    r["terms"] = tuple(map(tuple, r["terms"]))
    return Logistic(**r)


def points_score(table: Points, x: Mapping[str, float | None]) -> int | None:
    return _native("shadow.points_score", table, x)


def probability(table: Logistic, x: Mapping[str, float | None]) -> float | None:
    return _native("shadow.probability", table, x)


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
    return _native(
        "shadow.a8_features",
        table,
        market,
        bid,
        unit_profit,
        e_buy_rank,
        e_sell_rank,
        limit_remaining,
    )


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
    return Scores(**_native("shadow.row_scores", tables, t, five, hours, mode, bid, numbers))
