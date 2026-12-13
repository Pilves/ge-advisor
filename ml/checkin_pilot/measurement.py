"""Only fully observed, linked buy and sale windows can inform the next bid."""

from dataclasses import asdict, dataclass

from ge_advisor.engine.tax import unit_profit
from ml.roundtrip.market import DAY, HOUR
from ml.roundtrip.wallet import EXEMPT

LIMIT = 10
GAP = HOUR * 12


@dataclass
class Entry:
    at: int
    family: int
    item: int
    bid: int
    requested: int
    bought: int | None = None
    ask: int | None = None
    sold: int | None = None

    @property
    def gp(self):
        if self.sold:
            return self.sold * unit_profit(self.bid, self.ask, self.item in EXEMPT)
        return 0


class Tracker:
    """One hypothetical player entering the entire displayed board, with exact links."""

    def __init__(self, reverse=False):
        self.reverse = reverse
        self.entries = []
        self.last = None
        self.when = None

    def observe(self, t, orders, fills):
        if self.last is not None and t != self.last + GAP:
            raise ValueError("Missing or repeated decision clock")
        self.last = t
        for e in self.entries:
            if e.sold is not None:
                continue
            order = orders.get(e.family)
            n = fills.get(e.family)
            if t == e.at + GAP:
                if (
                    not order
                    or not order.buying
                    or order.at != e.at
                    or order.item != e.item
                    or order.qty != e.requested
                    or order.bid != e.bid
                    or e.bought is not None
                    or type(n) is not int
                    or not 0 <= n <= e.requested
                ):
                    raise ValueError("Wrong linked purchase")
                e.bought = n
            elif t == e.at + DAY:
                if not e.bought:
                    if e.bought is None:
                        raise ValueError("No buy observation")
                    e.sold = 0
                else:
                    if (
                        not order
                        or order.buying
                        or order.item != e.item
                        or order.at != t - GAP
                        or order.age
                        or order.bid != e.bid
                        or order.qty != e.bought
                        or type(n) is not int
                        or not 0 <= n <= e.bought
                        or n
                        and not order.ask
                    ):
                        raise ValueError("Wrong linked sale")
                    e.sold = n
                    e.ask = order.ask
            else:
                raise ValueError("Offer cannot be linked to this window")
        if self.when is None and len(self.entries) == LIMIT and self.entries[-1].sold is not None:
            if any(e.sold is None for e in self.entries):
                raise ValueError("An earlier bid is pending")
            self.when = t

    def place(self, t, orders, menu):
        if self.last != t:
            raise ValueError("Measure earlier trades before placing new bids")
        bids = [o for o in orders.values() if o.buying and o.at == t]
        for o in reversed(bids) if self.reverse else bids:
            if len(self.entries) == LIMIT:
                return
            market = menu[o.item]
            if o.bid != market.bid or o.family != market.family:
                raise ValueError("Placement differs from suggestion")
            if unit_profit(o.bid, market.ask, market.exempt) == 1:
                if any(e.at == t and e.family == o.family for e in self.entries):
                    raise ValueError("Duplicate placement")
                self.entries.append(Entry(t, o.family, o.item, o.bid, o.qty))

    @property
    def switch(self):
        if self.when is None:
            return False
        return 5 * sum(e.sold for e in self.entries) < sum(e.requested for e in self.entries)

    def report(self):
        complete = [e for e in self.entries if e.sold is not None]
        return dict(
            at=self.when,
            step_down=self.switch,
            count=len(complete),
            requested=sum(e.requested for e in complete),
            bought=sum(e.bought for e in complete),
            sold=sum(e.sold for e in complete),
            profit=sum(e.gp for e in complete),
            entries=[asdict(e) for e in self.entries],
        )
