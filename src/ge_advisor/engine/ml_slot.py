"""Buy now chosen by Codex's published ranker (DECISIONS 185, amending 182 and 183): among the
engine's own offers, the model's best for every free slot, at the engine's prices and sizing.
Pure: the weights arrive parsed and the clock as `now`; ml_live.py reads the published files.

Schema "native-warm-ten-v1" is the warm ranker of ml/ranker_refit.py: a base plus 40 regression
trees over ten features of the engine's one-slot ticket, forecasting after-tax GP per occupied
hour. `features`, `prediction` and `score` repeat ranker_refit.features, Ranker.prediction and
Ranker.score step for step (the app never imports ml/); tests/fixtures/ml_slot holds Codex's own
scores of real tickets to prove they agree. `ticket` is the scorer's account.ticket and `plan` its
ml_hooks.ranked_offers (scorer v1, engine program finalist 2); tests/fixtures/ml_slot/plans.json
holds ranked_offers' own output on real screens to prove `plan` equal.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from numbers import Real

from ge_advisor.engine import max_order
from ge_advisor.engine.model import Candidate, Context, Params

SCHEMA = "native-warm-ten-v1"
TREES = 40
FEATURES = 10
# The pool: the engine's first free-slots-plus-this-many distinct families (ranked_offers), or
# next-up-rows-plus-this-many while every slot is taken.
EXTRA = 4
# ml/native_candidates.py: ticket keys and the engine numbers they come from.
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


def _number(x) -> bool:
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


def _index(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def ranker(weights: Mapping) -> Ranker | None:
    """The schema's weights as a Ranker, or None unless they are a finite base and 40 trees whose
    splits name one of the ten features and point forward to nodes of the same tree (so every
    walk ends at a leaf). Codex's loader checks the count and the base; the rest keeps a damaged
    file from raising or looping here."""
    if not isinstance(weights, Mapping):
        return None
    base, trees = weights.get("base"), weights.get("trees")
    if not _number(base) or not isinstance(trees, list) or len(trees) != TREES:
        return None
    out = []
    for tree in trees:
        if not isinstance(tree, list) or not tree:
            return None
        nodes = []
        for i, node in enumerate(tree):
            if not isinstance(node, list):
                return None
            if len(node) == 1 and _number(node[0]):
                nodes.append((node[0],))
                continue
            if len(node) != 4:
                return None
            feature, threshold, left, right = node
            if not (
                _index(feature)
                and 0 <= feature < FEATURES
                and _number(threshold)
                and _index(left)
                and _index(right)
                and i < left < len(tree)
                and i < right < len(tree)
            ):
                return None
            nodes.append((feature, threshold, left, right))
        out.append(tuple(nodes))
    return Ranker(base, tuple(out))


def features(row: Mapping) -> tuple[float, ...]:
    """ranker_refit.features: the original ten features in training order."""
    qty = row["qty"]
    return (
        math.log1p(row["bid"]),
        math.log1p(qty * row["bid"]),
        math.log1p(qty * max(0, row["unit_profit"])),
        math.log1p(max(0, row["rank_ep"])),
        math.log1p(row["e_buy_rank"] / qty),
        math.log1p(row["e_sell_rank"] / qty),
        math.log1p(row["touch_rate_buy"] / qty),
        math.log1p(row["touch_rate_sell"] / qty),
        row["margin_fraction"],
        math.log1p(row["vol_ratio"]),
    )


def prediction(model: Ranker, vector: Sequence[float]) -> float:
    """Ranker.prediction: the base plus each tree's leaf, summed in tree order."""
    if len(vector) != FEATURES or not all(map(math.isfinite, vector)):
        raise ValueError("Expected ten finite issued features")
    score = model.base
    for tree in model.trees:
        index = 0
        while len(node := tree[index]) != 1:
            feature, threshold, left, right = node
            index = left if vector[feature] <= threshold else right
        score += node[0]
    return score


def score(model: Ranker, ticket: Mapping) -> float | None:
    """Ranker.score: expected after-tax GP per occupied hour; None (abstain) on a missing or
    non-finite input, or a quantity or bid of zero or less."""
    try:
        if not all(math.isfinite(ticket[k]) for k in REQUIRED):
            return None
        if ticket["qty"] <= 0 or ticket["bid"] <= 0:
            return None
        return prediction(model, features(ticket))
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return None


def ticket(c: Candidate, ts: int) -> dict:
    """An engine offer as the scorer records it (account.ticket)."""
    return {
        "ts": ts,
        **{k: getattr(c, k) for k in TERMS},
        "buy_limit_group": c.buy_limit_group,
        "family": max_order.selection_key(c),
        "rank_ep": max_order.rank_ep(c),
        "unit_profit": c.unit_profit,
        **{k: c.numbers.get(source) for k, source in NUMBERS.items()},
    }


def plan(
    model: Ranker, ranked: Sequence[Candidate], params: Params, cash: int, n: int, now: int
) -> tuple[list[Candidate], dict] | None:
    """ml_hooks.ranked_offers for `n` free slots and `cash`, step for step: the engine's first
    n + EXTRA distinct families of `ranked` (the screen's ranked candidates), each sized as the
    only offer in one slot of Context(now, cash, cash, n), scored (an abstention counts 0); the
    first n by max(0, score), ties in the engine's order, planned again by max_order.plan for n
    slots. Returns that plan (max_order.plan's ranked list and meta, with `ml_scores`: each pool
    item's score as the model gave it, None for an abstention), or None when no offer of the pool
    has a quantity."""
    own = Context(now=now, bankroll=cash, liquid=cash, slots=n)
    pool, scores, given = [], [], {}
    for c in max_order.top_offers(ranked, n + EXTRA):
        (sized,), _ = max_order.plan([c], params, own, slots=1)
        if sized.qty:
            pool.append(c)
            given[c.item_id] = score(model, ticket(sized, now))
            scores.append(given[c.item_id] or 0.0)
    if not pool:
        return None
    order = sorted(range(len(pool)), key=lambda j: -max(0.0, scores[j]))[:n]
    planned, meta = max_order.plan([pool[j] for j in order], params, own, slots=n)
    return planned, meta | {"ml_scores": given}


def next_up(
    model: Ranker, ranked: Sequence[Candidate], shown: int, now: int
) -> tuple[list[Candidate], dict[int, float | None]]:
    """Every slot taken: the `shown` next-up picks, chosen as `plan` chooses: the engine's first
    shown + EXTRA distinct families of `ranked`, each as screened (one slot of the next-up budget,
    as the next-up rows are), the first `shown` by max(0, score), ties in the engine's order. With
    each pool item's score as the model gave it (None for an abstention)."""
    pool = max_order.top_offers(ranked, shown + EXTRA)
    given = {c.item_id: score(model, ticket(c, now)) for c in pool}
    scores = [given[c.item_id] or 0.0 for c in pool]
    order = sorted(range(len(pool)), key=lambda j: -max(0.0, scores[j]))[:shown]
    return [pool[j] for j in order], given


def unselected(c: Candidate, params: Params) -> Candidate:
    """An offer the screen's own plan had selected and sized, back as screened for one slot
    (score.evaluate's q_slot and its bound) and not selected: what More ideas shows."""
    qty = c.numbers["q_slot"]
    bound = "buy limit" if qty == c.numbers["limit_remaining"] else "cash"
    return replace(max_order.resize(c, qty, bound, params), selected=False)
