"""Portable check-in ranking. Inputs, spending and allowance checks are shared with replay."""

import math
from dataclasses import dataclass

from ge_advisor.engine import checkins

SCHEMA = "visit-return-v1"
HEADS = ("upside", "downside", "stock")
METHODS = ("rule", "flow", "learned", "agreement")
LEARNED = ("learned", "agreement")


@dataclass(frozen=True, slots=True)
class Forecast:
    upside: float
    downside: float
    stock: float


@dataclass(frozen=True, slots=True)
class Choice:
    ticket: checkins.Ticket
    score: float
    forecast: Forecast | None


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate(model):
    """Reject partial, non-finite, cyclic and incompatible weights before prediction."""
    if (
        model.get("schema") != SCHEMA
        or model["features"] != list(checkins.FEATURES)
        or set(model["heads"]) != set(HEADS)
        or type(model["fit"]["cutoff"]) is not int
        or not 0 < model["fit"]["last_target"] < model["fit"]["cutoff"]
    ):
        raise ValueError("Incompatible check-in model")
    for head in model["heads"].values():
        if not number(head["base"]) or len(head["trees"]) != 96:
            raise ValueError("Invalid tree ensemble")
        for tree in head["trees"]:
            if not 1 <= len(tree) <= 29:
                raise ValueError("Invalid tree length")
            for i, node in enumerate(tree):
                if len(node) == 1 and number(node[0]):
                    continue
                if len(node) == 4:
                    feature, cut, left, right = node
                    if (
                        type(feature) is int
                        and 0 <= feature < len(checkins.FEATURES)
                        and type(left) is int
                        and type(right) is int
                        and i < left < len(tree)
                        and i < right < len(tree)
                        and number(cut)
                    ):
                        continue
                raise ValueError("Invalid tree node")


def predict(head, features):
    score = head["base"]
    for tree in head["trees"]:
        node = tree[0]
        while len(node) != 1:
            k, cut, left, right = node
            node = tree[left if features[k] <= cut else right]
        score += node[0]
    return score


def estimate(ticket, model):
    return Forecast(*(predict(model["heads"][name], ticket.features) for name in HEADS))


def rate(ticket, method, prediction):
    if method == "rule":
        return ticket.rule
    if method == "flow":
        return ticket.flow
    if method not in LEARNED or prediction is None:
        raise ValueError("Expected a compatible policy and forecast")
    gain = ticket.net * ticket.qty * min(1.5, max(0.0, prediction.upside))
    damage = ticket.cost * min(1.0, max(0.0, prediction.downside))
    buy, sell = ticket.features[:2]
    duration = buy + sell * (1 + min(1.0, max(0.0, prediction.stock)))
    learned = (gain - damage) / duration
    return min(learned, ticket.rule) if method == "agreement" else learned


def tickets(offers, capital):
    """One stack at each viable budget, capped at a quarter of working capital."""
    if type(capital) is not int or capital < 1:
        raise ValueError("Use positive capital")
    for o in offers:
        previous = 0
        for divisor in (32, 8, 4):
            qty = min(o.limit_qty, capital // divisor // o.bid)
            if qty > previous:
                yield checkins.ticket(o, qty)
                previous = qty


def ordering(row):
    x = row.ticket
    return (-row.score, x.cost, x.item_id, x.recipe, x.qty)


def ranked(orders, method, model=None):
    if method not in METHODS:
        raise ValueError("Unknown check-in ranking")
    if method in LEARNED:
        validate(model)
    result = []
    for ticket in orders:
        forecast = estimate(ticket, model) if method in LEARNED else None
        score = rate(ticket, method, forecast)
        if score > 0 and math.isfinite(score):
            result.append(Choice(ticket, score, forecast))
    return sorted(result, key=ordering)


def fund(ranking, cash, free, blocked, allowances):
    """Select funded, distinct families. A missing allowance never confers permission."""
    if type(cash) is not int or cash < 0 or type(free) is not int or not 0 <= free <= 8:
        raise ValueError("Invalid cash or slot count")
    chosen = []
    used = set(blocked)
    for row in ranking:
        if len(chosen) == free or cash == 0:
            break
        item = row.ticket
        if (
            row.score <= 0
            or not math.isfinite(row.score)
            or item.family in used
            or not 0 < item.cost <= cash
            or not 0 < item.qty <= allowances.get(item.item_id, 0)
        ):
            continue
        chosen.append(row)
        cash -= item.cost
        used.add(item.family)
    return chosen
