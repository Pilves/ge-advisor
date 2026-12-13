"""Select one positive candidate per family with an exact shared spending limit."""

from bisect import insort
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Option:
    family: int
    cost: int
    score: float


def _values(options):
    """Compare sums of binary scores exactly, including ties on different-sized boards."""
    parts = [o.score.as_integer_ratio() for o in options]
    denominator = max((d for _, d in parts), default=1)
    return [n * (denominator // d) for n, d in parts]


def _families(options, sorted_ids, free):
    """A ticket is unnecessary when an affordable preferred replacement always exists."""
    families = defaultdict(list)
    cheapest = {}
    first = []
    for i in sorted_ids:
        option = options[i]
        key, cost = option.family, option.cost
        # All earlier choices score at least as well. If a board contains i,
        # at most free - 1 of the cheaper families can occupy its other slots.
        if len(first) == free and first[-1][0] <= cost:
            continue
        if key in cheapest:
            if cheapest[key] <= cost:
                continue
            previous = (cheapest[key], key)
            if previous in first:
                first.remove(previous)
        cheapest[key] = cost
        insort(first, (cost, key))
        if len(first) > free:
            first.pop()
        families[key].append(i)
    return families.values()


def _frontier(points):
    """For a fixed number of occupied slots, more cost must buy a higher score."""
    best = -1
    kept = {}
    for cost in sorted(points):
        score, board = points[cost]
        if score > best:
            kept[cost] = score, board
            best = score
    return kept


def select(options, cash, free):
    """Return original option indices, with lower cost and then earlier indices winning ties."""
    if type(cash) is not int or cash < 0 or type(free) is not int or not 0 <= free <= 8:
        raise ValueError("Invalid cash or number of open slots")
    if any(
        type(o.family) is not int
        or type(o.cost) is not int
        or o.cost < 1
        or type(o.score) not in (int, float)
        or not isfinite(o.score)
        or o.score <= 0
        for o in options
    ):
        raise ValueError("Positive scores and whole GP costs are required")
    if not cash or not free or not options:
        return ()
    ordered = sorted(
        (i for i, o in enumerate(options) if o.cost <= cash),
        key=lambda i: (-options[i].score, options[i].cost, i),
    )
    # When all preferred families fit, their total is the unconstrained optimum.
    top = {}
    for i in ordered:
        top.setdefault(options[i].family, i)
        if len(top) == free:
            break
    if sum(options[i].cost for i in top.values()) <= cash:
        return tuple(sorted(top.values()))

    values = _values(options)
    levels = [{0: (0, ())}] + [{} for _ in range(free)]
    for n, group in enumerate(_families(options, ordered, free), 1):
        # Descending iteration prevents a second selection from the same family.
        for count in range(min(n, free), 0, -1):
            points = levels[count]
            for i in group:
                cap = cash - options[i].cost
                for spent, (value, board) in levels[count - 1].items():
                    if spent > cap:
                        break
                    cost = spent + options[i].cost
                    score = value + values[i]
                    old = points.get(cost)
                    if old is not None and old[0] > score:
                        continue
                    candidate = tuple(sorted((*board, i)))
                    if old is None or old[0] < score or candidate < old[1]:
                        points[cost] = score, candidate
            levels[count] = _frontier(points)
    return min(
        (-value, cost, board) for points in levels for cost, (value, board) in points.items()
    )[2]
