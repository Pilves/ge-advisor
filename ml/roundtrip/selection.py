"""Wallet-dependent sizing and choice of resting session offers."""

from dataclasses import dataclass

import numpy as np

from ge_advisor import reference_data
from ge_advisor.engine import max_order
from ge_advisor.engine.model import Candidate, Params

PARAMS = Params()
GROUP = {i: -g.group_id for g in reference_data.load_buy_limit_groups() for i in g.item_ids}


def family(item):
    return GROUP.get(item, item)


@dataclass(frozen=True)
class Offer:
    item_id: int
    family: int
    bid: int
    ask: int
    qty: int
    remaining: int

    @property
    def cost(self):
        return self.qty * self.bid


def allowances(frame, excluded, used):
    """Deduct purchases from one counter per family. Group keys are negative."""
    return np.fromiter(
        (
            0 if f in excluded else max(0, lim - used.get(f, 0))
            for f, lim in zip(frame.family, frame.buy_limit, strict=True)
        ),
        dtype=np.int64,
        count=len(frame),
    )


def native_ranks(frame, remaining, share):
    """Vector form of score._max_order_session and max_order.rank_key.

    Candidate generation has already applied the item and market filters. Here quantities
    change with free cash and remaining limits. The five-percent sales floor must be
    reapplied *before* letting max_order.water_fill redistribute unused cash.
    """
    bid = frame.bid.to_numpy()
    qty = np.minimum(remaining, share // bid)
    sold = np.floor(
        max_order.ALPHA
        * np.minimum.reduce(
            [
                qty,
                max_order.BETA * frame.E_buy.to_numpy(),
                frame.E_sell.to_numpy(),
            ]
        )
    )
    good = (sold >= 1) & (sold * max_order.MAX_ORDER_PER_SOLD_UNIT >= qty)
    ranked = max_order.ALPHA * np.minimum.reduce(
        [
            qty,
            max_order.BETA * frame.E_buy_rank.to_numpy(),
            frame.E_sell_rank.to_numpy(),
        ]
    )
    cycle = (
        qty / (max_order.BETA * frame.touch_rate_buy.to_numpy())
        + PARAMS.reaction_minutes / 60
        + qty / (max_order.BETA * frame.touch_rate_sell.to_numpy())
    )
    rate = ranked * frame.unit_profit.to_numpy() / np.maximum(PARAMS.rank_hold_floor_h, cycle)
    return np.where(good, rate, 0)


def baseline(frame, cash, slots, excluded, used, frequency=None):
    """Native ordering or historical win frequency, both with native allocation."""
    if not slots or cash <= 0 or frame.empty:
        return []
    remaining = allowances(frame, excluded, used)
    share = cash // slots
    rates = native_ranks(frame, remaining, share)
    order = np.lexsort((frame.item_id.to_numpy(), -rates))
    order = order[rates[order] > 0]
    if frequency is not None:
        freq = frame.item_id.map(frequency).fillna(frequency[0]).to_numpy()
        order = order[np.argsort(-freq[order], kind="stable")]
    chosen, taken = [], set()
    for j in order:
        key = int(frame.family.iat[j])
        if key in taken:
            continue
        taken.add(key)
        chosen.append(int(j))
        if len(chosen) == slots:
            break
    candidates = [
        Candidate(
            int(frame.item_id.iat[j]),
            "",
            True,
            (),
            (),
            bid=int(frame.bid.iat[j]),
            unit_profit=int(frame.unit_profit.iat[j]),
            numbers={
                "E_buy": frame.E_buy.iat[j],
                "E_sell": frame.E_sell.iat[j],
                "limit_remaining": int(remaining[j]),
            },
        )
        for j in chosen
    ]
    sizes = max_order.water_fill(candidates, share * len(chosen))
    return [
        Offer(
            c.item_id,
            int(frame.family.iat[j]),
            c.bid,
            int(frame.ask.iat[j]),
            qty,
            int(remaining[j]),
        )
        for c, j, qty in zip(candidates, chosen, sizes, strict=True)
    ]


def _feasible_score(ranked, families, costs, rates, cash, slots):
    """Use a greedy, fully funded board only to establish a lower bound."""
    used, left, lower = set(), cash, 0.0
    for i in ranked:
        if families[i] in used or not 0 < costs[i] <= left or rates[i] <= 0:
            continue
        left -= int(costs[i])
        lower += float(rates[i])
        used.add(families[i])
        if len(used) == slots:
            break
    return lower


def _remaining_scores(candidates, rates, slots):
    """Best possible continuation at each number of free slots, ignoring cash."""
    future = []
    tail = [0.0] * slots
    for options in reversed(candidates):
        future.append([0.0, *np.cumsum(tail)])
        tail = sorted([*tail, float(rates[options[0]])], reverse=True)[:slots]
    return future[::-1]


def optimize(families, costs, rates, cash, slots):
    """Multiple-choice knapsack with integer GP costs and one order per family.

    Each frontier stores nondominated (cash spent, value, chosen indices) combinations.
    A cheaper combination of the same size with at least the same value dominates
    regardless of the remaining items. Process families as a unit and size in reverse
    order, so an earlier state can never include a sibling of the current order.
    """
    if not 0 <= slots <= 8 or cash < 0:
        raise ValueError("Invalid cash or slot count")
    if len(families) != len(costs) or len(rates) != len(costs) or not np.isfinite(rates).all():
        raise ValueError("Invalid offer values")
    if not slots or not cash:
        return ()
    ranked = np.argsort(-rates, kind="stable").tolist()
    groups = {}
    leaders = []
    cheapest = {}
    ceiling = cash
    for i in ranked:
        if not (0 < costs[i] <= cash and rates[i] > 0):
            continue
        key = families[i]
        if key not in groups:
            groups[key] = []
            if len(leaders) < slots:
                leaders.append(i)
        # If a whole board of distinct, higher-ranked families costs less per
        # order, at least one must still be free to replace this option. Count
        # families, never sizes, and keep equal-cost options for stable ties.
        if costs[i] > ceiling:
            continue
        options = groups[key]
        if not options or costs[i] < costs[options[-1]]:
            options.append(i)
            cheapest[key] = costs[i]
            if len(cheapest) > slots:
                del cheapest[max(cheapest, key=cheapest.get)]
            if len(cheapest) == slots:
                ceiling = max(cheapest.values())
    if sum(int(costs[i]) for i in leaders) <= cash:
        return tuple(leaders)
    candidates = [g for g in groups.values() if g]
    lower = _feasible_score(ranked, families, costs, rates, cash, slots)
    future = _remaining_scores(candidates, rates, slots)
    # Keep ties and allow for rounding in the sum of at most eight model scores.
    tolerance = max(1.0, sum(float(rates[i]) for i in leaders)) * 1.0e-12
    fronts = [[(0, 0.0, ())]] + [[] for _ in range(slots)]
    for count, options in enumerate(candidates, 1):
        for size in range(min(count, slots), 0, -1):
            combined = fronts[size].copy()
            for i in options:
                cost, rate = int(costs[i]), float(rates[i])
                for spent, value, picks in fronts[size - 1]:
                    if spent + cost > cash:
                        break
                    combined.append((spent + cost, value + rate, (*picks, i)))
            # Even with free funding for all later families, this partial
            # portfolio must still have a chance of matching a feasible one.
            minimum = lower - future[count - 1][slots - size] - tolerance
            if minimum > 0:
                combined = [p for p in combined if p[1] >= minimum]
            combined.sort(key=lambda t: (t[0], -t[1]))
            front = []
            for state in combined:
                if not front or front[-1][1] < state[1]:
                    front.append(state)
            fronts[size] = front
            if front:
                lower = max(lower, front[-1][1])
    winner = max((f[-1] for f in fronts if f), key=lambda t: (t[1], -t[0]))
    return tuple(sorted(winner[2], key=lambda i: -rates[i]))


def sizes(frame, capital, slots):
    """Eligible quote rows, row indices and the distinct size choices for each."""
    from ml.roundtrip import features

    if capital < 1 or not 1 <= slots <= 8:
        raise ValueError("Expected positive capital and one to eight slots")
    per_slot = capital // slots
    cap = np.minimum(
        features.capacity(frame),
        min(capital, 2 * per_slot) // frame.bid.to_numpy(),
    )
    good = cap >= 2
    raw = frame.loc[good].reset_index(drop=True)
    cap = cap[good]
    equal = np.minimum(cap, per_slot // raw.bid.to_numpy())
    ladder = np.maximum(2, np.stack((cap // 16, cap // 4, equal, cap), axis=1))
    take = np.column_stack((np.ones(len(cap), dtype=bool), np.diff(ladder, axis=1) > 0))
    indices, levels = np.nonzero(take)
    return raw, indices, ladder[indices, levels]


def evaluate(frame, prior, qty, model):
    """Score exact orders identically in a replay, a plan and a historical check."""
    import pandas as pd

    from ml.roundtrip.model import predict, value

    predictions = predict(model, frame, prior, qty)
    cols = ["ts", "item_id", "family", "buy_limit", "bid", "ask", "unit_profit"]
    actions = frame[cols].reset_index(drop=True)
    actions["qty"] = qty
    actions["cost"] = qty * actions.bid.to_numpy()
    actions["gp"] = value(frame, qty, predictions)
    actions["rate"] = actions.gp.to_numpy() / predictions.hours.to_numpy()
    actions["rule"] = native_ranks(frame, qty, np.iinfo(np.int64).max)
    return pd.concat([actions, predictions], axis=1)


def rank(actions, extra_minutes):
    """Reserve time for sales still outstanding after the price forecast expires."""
    if extra_minutes == 0:
        return actions.rate
    if not 0 < extra_minutes <= 120 or "p_pending" not in actions:
        raise ValueError("Invalid terminal inventory allowance")
    return actions.gp / (actions.hours + (extra_minutes / 60) * actions.p_pending)


def prioritize(market, actions, model, fills=None):
    """Apply the same arrival and inventory assumptions to every eligible order."""
    minutes = model["fit"].get("carry_minutes", 0)
    if fills is not None:
        from ml.roundtrip.owner import personalize

        if model["fit"]["execution"] != "queue":
            raise ValueError("Personalization requires the ten-minute conditional purchase model")
        original = rank(actions, minutes)
        actions = personalize(market, actions, fills)
        actions["public_priority"] = original
    actions["priority"] = rank(actions, minutes)
    return actions


def options(market, frame, model, capital, slots, *, fills=None):
    """Score sizes relative to both the market and one starting slot of capital."""
    import pandas as pd

    from ml.roundtrip import features

    raw, indices, qty = sizes(frame, capital, slots)
    if raw.empty:
        return pd.DataFrame()
    prior = features.evidence(market, raw)
    actions = evaluate(raw.iloc[indices], prior.iloc[indices], qty, model)
    return prioritize(market, actions, model, fills)


def choices(actions, cash, slots, excluded, used, score="rate"):
    """Keep row positions so the advisory command can report the exact sizing predictions."""
    if actions.empty or not slots or cash <= 0:
        return []
    remaining = allowances(actions, excluded, used)
    rates = np.where(actions.qty.to_numpy() <= remaining, actions[score].to_numpy(), 0.0)
    picks = optimize(actions.family.to_numpy(), actions.cost.to_numpy(), rates, cash, slots)
    return [(i, int(remaining[i])) for i in picks]


def choose(actions, cash, slots, excluded, used, score="rate"):
    """Return only the terms needed to place orders in the paper account."""
    return [
        Offer(
            int(actions.item_id.iat[i]),
            int(actions.family.iat[i]),
            int(actions.bid.iat[i]),
            int(actions.ask.iat[i]),
            int(actions.qty.iat[i]),
            remaining,
        )
        for i, remaining in choices(actions, cash, slots, excluded, used, score)
    ]
