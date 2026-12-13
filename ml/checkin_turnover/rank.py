"""Reorder existing tickets with a blind forecast of both legs of a flip."""

import json
from dataclasses import dataclass, replace
from math import sqrt

import numpy as np

from ge_advisor.engine import visit_rank
from ml.checkin_turnover import features as f
from ml.checkin_turnover import train
from ml.exported_trees import raw_score
from ml.roundtrip.market import digest

PRIMARY = "blend"
METHODS = ("auto", PRIMARY, "size", "past", "joint", "crowded", "chance")


def read(path):
    model = json.loads(path.read_bytes())
    proof = json.loads(path.with_suffix(".receipt.json").read_bytes())
    if (
        model["schema"] != train.SCHEMA
        or model["features"] != list(f.COLUMNS)
        or set(model["heads"]) != set(f.HEADS)
        or model["fit"]["options"] != train.OPTIONS
        or model["fit"]["cutoff"] != train.sample.CUTOFF
        or not 0 < model["fit"]["last_target"] < model["fit"]["cutoff"]
        or proof["model"] != digest(path)
        or proof["code"] != train.dependencies()
    ):
        raise ValueError("Check tree receipt, features, fit date and dependencies")
    return model


def geometric(a, b):
    return sqrt(max(0.0, a) * max(0.0, b))


@dataclass(frozen=True, slots=True)
class Forecast:
    empirical: tuple
    frequency: tuple
    time: tuple
    net: tuple
    probability: tuple

    def rates(self, profit):
        return tuple(v * profit / (h * 12) for v, h in zip(self.net, self.time, strict=True))

    def score(self, method, prior, base, quantity, margin):
        if not (prior > 0 and quantity >= base > 0 and margin > 0):
            raise ValueError("Only positive tickets are eligible")
        potential = quantity * margin
        if method == "size":
            return prior * quantity / base
        if method == "past":
            return geometric(*self.empirical)
        if method == "chance":
            return geometric(*self.probability) * potential / 24
        main, crowded = self.rates(potential)
        if method == "joint":
            return geometric(main, crowded)
        if method == "crowded":
            return crowded
        if method == PRIMARY:
            return geometric(prior, geometric(main, crowded))
        raise ValueError("Unknown selector")


def predict(model, snapshot, pairs):
    """No wallet rate or future settlement can enter this function."""
    if snapshot.t < model["fit"]["cutoff"] or snapshot.latest >= snapshot.t + f.OFFSET:
        raise ValueError("Features or model not available at decision")
    if not pairs:
        return {}
    keys = sorted(set(pairs))
    positions = {i: j for j, i in enumerate(snapshot.items)}
    index = np.asarray([positions[i] for i, q in keys])
    qty = np.asarray([q for i, q in keys])
    design = f.design(snapshot, index, qty)
    x = design.features
    net, ticks, chance = [raw_score(model["heads"][name], x) for name in f.HEADS]
    for j in (0, len(qty) - 1, len(qty), len(x) - 1):
        for name, output in zip(f.HEADS, (net, ticks, chance), strict=True):
            if visit_rank.predict(model["heads"][name], x[j]) != output[j]:
                raise ValueError("Scalar and batch forecasts differ")
    vectors = [
        design.empirical,
        design.frequency,
        np.clip(ticks, 1, 3).reshape(2, -1),
        np.clip(net, -2, 2).reshape(2, -1),
        np.clip(chance, 0, 1).reshape(2, -1),
    ]
    if not all(np.isfinite(v).all() for v in vectors):
        raise ValueError("Invalid prediction")
    return {
        key: Forecast(*(tuple(a[:, j].tolist()) for a in vectors)) for j, key in enumerate(keys)
    }


def estimate_size(ticket, capital, limits):
    limit, maximum = limits[ticket.item_id]
    if ticket.qty > limit or ticket.cost > capital // 4:
        raise ValueError("Ticket cannot be funded")
    if ticket.qty == limit:
        return min(maximum, capital // 4 // ticket.bid)
    return ticket.qty


class Ranking:
    def __init__(self, model, snapshot, board):
        menu = snapshot.menu
        self.limits = {
            o.item_id: (o.limit, int(maximum))
            for o, maximum in zip(menu.offers, menu.maximum, strict=True)
        }
        self.board = board
        self.cache = {}
        queries = {
            (r.ticket.item_id, estimate_size(r.ticket, n, self.limits))
            for n, rows in board.tables.items()
            for r in rows
        }
        self.forecasts = predict(model, snapshot, queries)

    def revise(self, capital, method):
        key = (capital, method)
        if key in self.cache:
            return self.cache[key]
        rows = self.board.tables[capital]
        if method != "auto":
            updated = []
            for row in rows:
                t = row.ticket
                q = estimate_size(t, capital, self.limits)
                forecast = self.forecasts[t.item_id, q]
                score = forecast.score(method, row.score, t.qty, q, t.net)
                if score > 0:
                    updated.append(replace(row, score=score))
            rows = sorted(updated, key=visit_rank.ordering)
        result = replace(self.board, tables={capital: rows})
        self.cache[key] = result
        return result
