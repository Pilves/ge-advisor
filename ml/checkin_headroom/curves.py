"""Trace an eligible bid and its future sale capacity at ordinary visit prices."""

from dataclasses import dataclass

from ge_advisor.engine import checkins
from ge_advisor.engine.tax import net_proceeds
from ml.checkin_cycle.replay import GAP
from ml.roundtrip.wallet import EXEMPT


@dataclass(frozen=True, slots=True)
class Lot:
    end: int
    qty: int
    margin: int


@dataclass(frozen=True, slots=True)
class Curve:
    start: int
    item: int
    family: int
    bid: int
    capacity: int
    sales: tuple[Lot, ...]

    def value(self, requested, end, terminal):
        """Return marked GP and occupied intervals. The first interval is the bid."""
        if end <= self.start or requested < 0:
            raise ValueError("Check holding period and quantity")
        left = min(self.capacity, requested)
        if not left:
            return 0, 1
        total = 0
        for lot in self.sales:
            if lot.end > end:
                break
            q = min(left, lot.qty)
            total += q * lot.margin
            left -= q
            if left == 0:
                return total, (lot.end - self.start) // GAP
        return total + left * min(0, terminal(end, self.item) - self.bid), (end - self.start) // GAP


def limit(offer):
    """The upper quantity before knowing the account or its available GP."""
    depth = checkins.percentile(sorted(p.demand for p in offer.passages), 25)
    if (
        offer.limit_qty != min(offer.limit, depth // 10)
        or (offer.item_id in EXEMPT) != offer.exempt
    ):
        raise ValueError("Unrecognized depth cap or tax regime")
    return min(3 * offer.limit, depth // 10)


def curve(offer, t, stop, exchange, setting):
    """Look up future volume independently of any requested size or ranking."""
    if stop <= t or (stop - t) % GAP or offer.recipe != "quartile":
        raise ValueError("Check period and price rule")
    item = offer.item_id
    available = exchange.capacity(t, item, offer.bid, offer.limit, setting.side(True))
    left = quantity = min(available, limit(offer))
    asks = []
    ask = 0
    for posted in range(t + GAP, stop, GAP):
        if not left:
            break
        ask = exchange.market(posted).prices(posted, item).get("quartile") or ask
        if ask:
            n = min(left, exchange.capacity(posted, item, ask, 0, setting.side(False)))
            if n:
                asks.append(Lot(posted + GAP, n, net_proceeds(ask, offer.exempt) - offer.bid))
                left -= n
    return Curve(t, item, offer.family, offer.bid, quantity, tuple(asks))
