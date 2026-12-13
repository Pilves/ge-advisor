"""Python records and argument adapters for ge_core::visit_rank."""

from dataclasses import dataclass

from ge_advisor.engine._bridge import call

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


def _choice(row):
    forecast = row["forecast"]
    return Choice(
        checkins._ticket(row["ticket"]), row["score"], Forecast(**forecast) if forecast else None
    )


def number(value):
    return call("visit_rank.number", value)


def validate(model):
    return call("visit_rank.validate", model)


def predict(head, features):
    return call("visit_rank.predict", head, features)


def estimate(ticket, model):
    return Forecast(**call("visit_rank.estimate", ticket, model))


def rate(ticket, method, prediction):
    return call("visit_rank.rate", ticket, method, prediction)


def tickets(offers, capital):
    yield from map(checkins._ticket, call("visit_rank.tickets", list(offers), capital))


def ordering(row):
    return call("visit_rank.ordering", row)


def ranked(orders, method, model=None):
    return list(map(_choice, call("visit_rank.ranked", list(orders), method, model)))


def fund(ranking, cash, free, blocked, allowances):
    return list(
        map(_choice, call("visit_rank.fund", list(ranking), cash, free, set(blocked), allowances))
    )
