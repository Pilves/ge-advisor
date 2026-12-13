"""Use the live ranker while changing only the choice of funded candidates."""

from dataclasses import dataclass
from math import fsum

from ge_advisor.engine import visit_rank, visit_sizes
from ml.checkin_allocation.packing import Option, select
from ml.checkin_allocation.proof import independent
from ml.checkin_study.wallet import Bid

POLICIES = ("greedy", "joint", "resets")


@dataclass(frozen=True, slots=True)
class Proposal:
    choice: visit_rank.Choice
    quantity: int
    maximum: int
    score: float

    @property
    def ticket(self):
        return self.choice.ticket

    @property
    def cost(self):
        return self.quantity * self.ticket.bid


def extra_score(offer, qty, score):
    """Scale by past two-sided volume without evaluating a tree above one allowance."""
    limit = offer.limit
    if not limit < qty <= 3 * limit or offer.limit_qty != limit:
        raise ValueError("Invalid extension")
    available = [min(p.demand, p.supply) // 10 for p in offer.passages]
    original = sum(min(n, limit) for n in available)
    larger = sum(min(n, qty) for n in available)
    return score * (larger / original) if original else score


def candidates(rows, listings, bounds, remaining, policy):
    for row in rows:
        x = row.ticket
        limit, ceiling = bounds[x.item_id, x.recipe]
        extend = x.qty == limit and remaining[x.item_id] == limit
        maximum = ceiling if extend else x.qty
        yield Proposal(row, x.qty, maximum, row.score)
        if policy == "resets" and maximum > limit:
            offer = listings[x.item_id]
            for n in sorted({min(maximum, 2 * limit), maximum}):
                yield Proposal(row, n, maximum, extra_score(offer, n, row.score))


def extend(choices, cash):
    spare = cash - sum(x.cost for x in choices)
    if spare < 0:
        raise ValueError("Unfunded purchases")
    orders = []
    for x in choices:
        o = x.ticket
        n = min(x.maximum, x.quantity + spare // o.bid)
        spare -= (n - x.quantity) * o.bid
        orders.append(Bid(o.item_id, o.family, o.bid, o.ask, n, o.recipe))
    return orders


def fund(board, capital, cash, free, blocked, policy):
    """All candidates and prices are known now. There is no input for a fill scenario."""
    if policy not in POLICIES or not 0 <= cash <= capital:
        raise ValueError("Unexpected policy or capital")
    limits = board.limits
    active = [
        row
        for row in board.tables[capital]
        if row.ticket.family not in blocked
        and 0 < row.ticket.cost <= cash
        and 0 < row.ticket.qty <= limits.get(row.ticket.item_id, 0)
    ]
    listings = board.listings
    ordinary = visit_rank.fund(active, cash, free, blocked, limits)
    required = active if policy == "resets" else ordinary
    if policy == "joint":
        options = [Option(r.ticket.family, r.ticket.cost, r.score) for r in active]
        indices = select(options, cash, free)
        required = [*ordinary, *(active[i] for i in indices)]
    items = {x.ticket.item_id for x in required}
    bounds = visit_sizes.capacities([listings[i] for i in items], capital, board.seconds, "spare")
    baseline = list(candidates(ordinary, listings, bounds, limits, "greedy"))
    before = extend(baseline, cash)
    if policy == "resets":
        # Value the greedy board on the same discrete menu, including any
        # full extension it could already pay for, before comparing scores.
        original_sizes = {o.item_id: o.qty for o in before}
        best = {}
        for b in candidates(ordinary, listings, bounds, limits, policy):
            key = b.ticket.item_id
            if b.quantity <= original_sizes[key] and (key not in best or b.score > best[key].score):
                best[key] = b
        baseline = list(best.values())
    if policy == "greedy":
        chosen = baseline
    elif policy == "joint":
        chosen = list(candidates([active[i] for i in indices], listings, bounds, limits, policy))
    else:
        proposals = list(candidates(active, listings, bounds, limits, policy))
        options = [Option(r.ticket.family, r.cost, r.score) for r in proposals]
        indices = select(options, cash, free)
        chosen = [proposals[i] for i in indices]
    after = extend(chosen, cash)
    changed = chosen != baseline
    if changed and independent(options, cash, free) != indices:
        raise ValueError("Exact optimizers disagree")
    old = {x.item_id: x.qty for x in before}
    new = {x.item_id: x.qty for x in after}
    paid = sum(o.qty * o.bid for o in after)
    original = sum(o.qty * o.bid for o in before)
    benchmark = fsum(x.score for x in baseline)
    value = fsum(x.score for x in chosen)
    if (
        len(after) != len(new)
        or len(after) > free
        or len({o.family for o in after} | set(blocked)) != len(after) + len(set(blocked))
        or paid > cash
        or any(o.bid * o.qty > capital // 4 for o in after)
        or value < benchmark
    ):
        raise ValueError("Invalid or dominated funding")
    return after, dict(
        revised=changed,
        different=old != new,
        items=old.keys() != new.keys(),
        resized=any(new[k] != old[k] for k in old.keys() & new.keys()),
        paid=paid,
        greedy=original,
        score=value,
        available=benchmark,
    )
