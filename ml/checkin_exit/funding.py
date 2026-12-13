"""Re-use identical production tickets across accounts with different working capital."""

from dataclasses import dataclass

from ge_advisor.engine import checkins, visit_sizes
from ml.checkin_study import replay as standard
from ml.checkin_study.wallet import Bid

METHOD = "quartile.agreement"
MODE = "spare"


def indexes(offers, capital):
    for o in offers:
        previous = 0
        for divisor in (32, 8, 4):
            qty = min(o.limit_qty, capital // divisor // o.bid)
            if qty > previous:
                yield o.item_id, qty
                previous = qty


@dataclass(frozen=True)
class Bids:
    listings: dict
    limits: dict
    caps: dict
    seconds: int
    tables: dict

    def choose(self, account, working, cash, free, blocked):
        ranking = self.tables[working]
        basic = standard.rank.fund(ranking, cash, free, blocked, self.limits)
        subset = [self.listings[x.ticket.item_id] for x in basic]
        bounds = visit_sizes.capacities(subset, working, self.seconds, MODE)
        stack = visit_sizes.allocate(ranking, cash, free, blocked, self.limits, bounds, MODE)
        out = []
        for x in stack:
            o = x.ticket
            if x.cost > working // 4:
                raise ValueError("Exceeded the per-item cap")
            if x.qty > x.limit:
                if x.ticket.qty != x.limit:
                    raise ValueError("Extended a partial GE limit")
                account.cnt["extended"] += 1
            out.append(Bid(o.item_id, o.family, o.bid, o.ask, x.qty, o.recipe))
        return out


def prepare(offers, working_balances, hours, t, model):
    """Deduplicate by exact quantity. Prices, features and weights agree at this clock."""
    listings = {o.item_id: o for o in offers}
    limits = {o.item_id: o.limit for o in offers}
    if len(listings) != len(offers) or any(o.recipe != "quartile" for o in offers):
        raise ValueError("Require one original offer per item")
    keys = {cash: list(indexes(offers, cash)) for cash in sorted(set(working_balances))}
    pairs = sorted(set().union(*keys.values()))
    tickets = [checkins.ticket(listings[i], n) for i, n in pairs]
    ranked = standard.rankings(tickets, t, [METHOD], model)[METHOD]
    cache = {(x.ticket.item_id, x.ticket.qty): x for x in ranked}
    tables = {}
    for cash, board in keys.items():
        tables[cash] = sorted(
            (cache[key] for key in board if key in cache), key=standard.rank.ordering
        )
    seconds = hours * standard.HOUR
    caps = {i: limit * visit_sizes.windows(seconds) for i, limit in limits.items()}
    return Bids(listings, limits, caps, seconds, tables)
