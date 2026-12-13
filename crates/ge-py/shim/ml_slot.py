"""Argument and record conversions for ge_core::ml_slot."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ge_advisor.engine._bridge import call as _native
from ge_advisor.engine._bridge import candidate, numbers
from ge_advisor.engine._bridge import plan as _plan

from ge_advisor.engine.model import Candidate, Params

SCHEMA = "native-warm-ten-v1"

TREES = 40

FEATURES = 10

EXTRA = 4

NUMBERS = {
    "e_buy_rank": "E_buy_rank",
    "e_sell_rank": "E_sell_rank",
    "buy_limit": "buy_limit",
    "limit_remaining": "limit_remaining",
    "expected_sold_units": "expected_sold_units",
    "e_buy": "E_buy",
    "e_sell": "E_sell",
    "touch_rate_buy": "touch_rate_buy",
    "touch_rate_sell": "touch_rate_sell",
    "vol_ratio": "vol_ratio",
    "margin_fraction": "margin_fraction",
}

TERMS = ("item_id", "bid", "ask", "qty")

REQUIRED = (
    "qty",
    "bid",
    "unit_profit",
    "rank_ep",
    "e_buy_rank",
    "e_sell_rank",
    "touch_rate_buy",
    "touch_rate_sell",
    "margin_fraction",
    "vol_ratio",
)


@dataclass(frozen=True)
class Ranker:
    base: float
    trees: tuple[tuple[tuple, ...], ...] = field(repr=False)


def ranker(weights: Mapping) -> Ranker | None:
    r = _native("ml_slot.ranker", weights)
    if r is None:
        return None
    return Ranker(r["base"], tuple(tuple(map(tuple, tree)) for tree in r["trees"]))


def features(row: Mapping) -> tuple[float, ...]:
    return tuple(_native("ml_slot.features", row))


def prediction(model: Ranker, vector: Sequence[float]) -> float:
    return _native("ml_slot.prediction", model, vector)


def score(model: Ranker, ticket: Mapping) -> float | None:
    return _native("ml_slot.score", model, ticket)


def ticket(c: Candidate, ts: int) -> dict:
    r = numbers(_native("ml_slot.ticket", c, ts))
    r["family"] = tuple(r["family"])
    return r


def plan(
    model: Ranker, ranked: Sequence[Candidate], params: Params, cash: int, n: int, now: int
) -> tuple[list[Candidate], dict] | None:
    r = _native("ml_slot.plan", model, ranked, params, cash, n, now)
    return None if r is None else _plan(r)


def next_up(
    model: Ranker, ranked: Sequence[Candidate], shown: int, now: int
) -> tuple[list[Candidate], dict[int, float | None]]:
    rows, scores = _native("ml_slot.next_up", model, ranked, shown, now)
    by_id = {c.item_id: c for c in ranked}
    return [by_id[r["item_id"]] for r in rows], scores


def unselected(c: Candidate, params: Params) -> Candidate:
    return candidate(_native("ml_slot.unselected", c, params))
