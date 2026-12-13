"""Python records and argument adapters for ge_core::visit_sizes."""

from dataclasses import dataclass

from ge_advisor.engine._bridge import call

from ge_advisor.engine import checkins, visit_rank

MODES = ("single", "spare", "priority", "guarded")

WINDOW = 4 * checkins.HOUR


@dataclass(frozen=True, slots=True)
class Order:
    choice: visit_rank.Choice
    qty: int
    limit: int

    @property
    def ticket(self):
        return self.choice.ticket

    @property
    def cost(self):
        return self.ticket.bid * self.qty


@dataclass(frozen=True, slots=True)
class Funding:
    item_id: int
    family: int
    qty: int
    cost: int


@dataclass(frozen=True, slots=True)
class Sized:
    """Expose the cost used by funding without modifying the model's training inputs."""

    ticket: Funding
    score: float
    order: Order


def windows(seconds):
    return call("visit_sizes.windows", seconds)


def capacities(offers, capital, seconds, mode):
    return call("visit_sizes.capacities", list(offers), capital, seconds, mode)


def allocate(ranking, cash, free, blocked, allowances, bounds, mode):
    result = call(
        "visit_sizes.allocate", list(ranking), cash, free, set(blocked), allowances, bounds, mode
    )
    return [Order(visit_rank._choice(row["choice"]), row["qty"], row["limit"]) for row in result]
