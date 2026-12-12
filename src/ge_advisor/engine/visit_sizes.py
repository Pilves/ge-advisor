"""Price and rank once at a single GE limit. Size a longer standing order separately."""

from dataclasses import dataclass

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


def windows(seconds):
    """Allow a second or third stack only when there is time to wait for the reset."""
    if type(seconds) is not int or seconds <= 0:
        raise ValueError("A future visit is required")
    return min(3, max(1, seconds // WINDOW))


def capacities(offers, capital, seconds, mode):
    if mode not in MODES or type(capital) is not int or capital <= 0:
        raise ValueError("Invalid sizing policy")
    count = windows(seconds)
    out = {}
    for offer in offers:
        limit = offer.limit
        ceiling = limit
        if mode != "single" and count > 1 and offer.limit_qty == limit:
            depth = checkins.percentile(sorted(p.demand for p in offer.passages), 25)
            if mode == "guarded":
                supply = checkins.percentile(sorted(p.supply for p in offer.passages), 50)
                depth = min(supply, depth) // 2
            ceiling = max(limit, min(limit * count, capital // 4 // offer.bid, depth // 10))
        out[offer.item_id, offer.recipe] = (limit, ceiling)
    return out


def allocate(ranking, cash, free, blocked, allowances, bounds, mode):
    """Use only the original score and fully fund every coin in a standing order."""
    if mode not in MODES:
        raise ValueError("Unknown visit sizing rule")
    if mode in ("single", "spare"):
        rows = visit_rank.fund(ranking, cash, free, blocked, allowances)
        spare = cash - sum(row.ticket.cost for row in rows)
        result = []
        for row in rows:
            ticket = row.ticket
            limit, maximum = bounds[ticket.item_id, ticket.recipe]
            qty = ticket.qty
            if mode == "spare" and qty == limit and allowances[ticket.item_id] == limit:
                qty = min(maximum, qty + spare // ticket.bid)
                spare -= (qty - ticket.qty) * ticket.bid
            result.append(Order(row, qty, limit))
        return result

    # Extend the cap only for an item with its entire current allowance available.
    caps = dict(allowances)
    for (item, _), (limit, maximum) in bounds.items():
        if allowances.get(item) == limit:
            caps[item] = max(caps[item], maximum)

    # Larger bids can displace lower-ranked rows. Include the original amount as
    # a fallback when a later row fits only at the original size.
    def sized():
        for row in ranking:
            ticket = row.ticket
            limit, maximum = bounds[ticket.item_id, ticket.recipe]
            if ticket.qty == limit and maximum > limit and allowances.get(ticket.item_id) == limit:
                yield Sized(
                    Funding(ticket.item_id, ticket.family, maximum, ticket.bid * maximum),
                    row.score,
                    Order(row, maximum, limit),
                )
            yield Sized(
                Funding(ticket.item_id, ticket.family, ticket.qty, ticket.cost),
                row.score,
                Order(row, ticket.qty, limit),
            )

    return [v.order for v in visit_rank.fund(sized(), cash, free, blocked, caps)]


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
