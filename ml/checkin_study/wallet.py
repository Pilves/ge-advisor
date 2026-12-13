"""One self-financing GE account across visits. No order changes while away."""

from collections import Counter
from dataclasses import dataclass

from ge_advisor.engine.tax import break_even_ask, net_proceeds
from ml.roundtrip.market import HOUR
from ml.roundtrip.wallet import EXEMPT


@dataclass(frozen=True, slots=True)
class Bid:
    item_id: int
    family: int
    bid: int
    ask: int
    qty: int
    recipe: str


@dataclass(frozen=True, slots=True)
class Stock:
    order: Bid
    units: int
    age: int = 0
    listed: int = 0


class Account:
    def __init__(self, capital, capture, strict, floor=0, stale=False):
        if not (type(capital) is int and capital > 0 and 1 <= capture <= 100 and floor >= 0):
            raise ValueError("Invalid account")
        self.capital = self.cash = capital
        self.capture = capture
        self.strict = strict
        self.floor = floor
        self.stale = stale
        self.hold = {}
        self.last_buy = {}
        self.pnl = Counter()
        self.cnt = Counter()
        self.visits = []
        self.peak = capital
        self.drawdown = 0
        self.expected = None

    def snapshot(self, tape, t):
        """Mark unsold units without ever recycling them as cash."""
        if self.expected is not None and t != self.expected:
            raise ValueError("Unexpected visit or missed collection")
        marked = basis = 0
        gains = self.pnl.copy()
        for stock in self.hold.values():
            order = stock.order
            cost = order.bid * stock.units
            liquidation = stock.units * min(order.bid, tape.mark(t, order.item_id))
            basis += cost
            marked += liquidation
            gains[order.item_id] += liquidation - cost
        value = self.cash + marked
        realized = sum(self.pnl.values())
        if self.cash + basis != self.capital + realized or value != self.capital + sum(
            gains.values()
        ):
            raise ValueError("Cash, units and tax-adjusted gains disagree")
        self.peak = max(self.peak, value)
        self.drawdown = max(self.drawdown, self.peak - value)
        return dict(
            t=t,
            gp=value - self.capital,
            realized=realized,
            cash=self.cash,
            basis=basis,
            marked=marked,
            slots=len(self.hold),
            unsold=sum(x.units for x in self.hold.values()),
            aged=sum(x.age > 0 for x in self.hold.values()),
            old=sum(x.age > 1 for x in self.hold.values()),
        ), gains

    def step(self, tape, t, end, choose, limits):
        """Collect at the start of a visit, fund bids, then settle to the *next* visit."""
        if end - t < 4 * HOUR:
            raise ValueError("This study uses at least four-hour intervals")
        before, _ = self.snapshot(tape, t)
        self.visits.append(before)
        blocked = set(self.hold) | {f for f, u in self.last_buy.items() if u + 4 * HOUR > t}
        free = 8 - len(self.hold)
        orders = choose(self.cash, free, blocked) if free and self.cash else []
        if (
            len(orders) > free
            or len({o.family for o in orders}) != len(orders)
            or sum(o.bid * o.qty for o in orders) > self.cash
        ):
            raise ValueError("Infeasible offers")
        asks = {}
        for f, stock in self.hold.items():
            o = stock.order
            base = tape.prices(t, o.item_id).get(o.recipe) if not self.stale else o.ask
            ask = base or stock.listed
            if ask and stock.age < self.floor:
                ask = max(ask, break_even_ask(o.bid, o.item_id in EXEMPT))
            asks[f] = ask
        # The complete decision is above. Only now may any future trades be read.
        self.cnt["bids"] += len(orders)
        self.cnt["visits"] += 1
        self.cnt["offers"] += len(orders) + len(asks)
        self.cnt["occupied_hours"] += (len(orders) + len(asks)) * ((end - t) // HOUR)
        waiting = {}
        for o in orders:
            if (
                o.family in blocked
                or o.bid < 1
                or o.ask <= o.bid
                or not 1 <= o.qty <= limits[o.item_id]
                or o.family in self.last_buy
                and self.last_buy[o.family] + 4 * HOUR > t
            ):
                raise ValueError("Order violates price or family constraints")
            available = tape.volume(t, end, o.item_id, o.bid, True, self.strict)
            units = min(o.qty, available * self.capture // 100)
            if units:
                self.cnt["filled"] += 1
                self.cash -= units * o.bid
                self.cnt["purchase_gp"] += units * o.bid
                waiting[o.family] = Stock(o, units)
                # Even a fill on the last tick of this visit's open interval expires by
                # the visit AFTER the sale. Never share that interval with another sibling.
                self.last_buy[o.family] = end
        if self.cash < 0:
            raise ValueError("A purchase would require later proceeds")
        for family, stock in self.hold.items():
            o = stock.order
            ask = asks[family]
            volume = tape.volume(t, end, o.item_id, ask, False, self.strict) if ask else 0
            sold = min(stock.units, volume * self.capture // 100)
            credit = net_proceeds(ask, o.item_id in EXEMPT) * sold if sold else 0
            self.cash += credit
            self.pnl[o.item_id] += credit - sold * o.bid
            if sold < stock.units:
                waiting[family] = Stock(o, stock.units - sold, stock.age + 1, ask or 0)
                if stock.age <= 1:
                    self.cnt[f"remained_{stock.age + 1}"] += 1
            else:
                self.cnt["completed"] += 1
        self.hold = waiting
        self.expected = end
        if len(waiting) > 8 or self.cnt["completed"] + len(waiting) != self.cnt["filled"]:
            raise ValueError("Lost a placed lot")

    def finish(self, tape, t):
        final, gains = self.snapshot(tape, t)
        days = [
            v["gp"] for v in [*self.visits, final] if v["t"] % 86400 == self.visits[0]["t"] % 86400
        ]
        changes = [b - a for a, b in zip(days, days[1:], strict=False)]
        if sum(changes) != final["gp"]:
            raise ValueError("Expected complete days")
        spot, average = tape.bond(t)
        return dict(
            **final,
            drawdown=self.drawdown,
            days=len(changes),
            daily_gp=changes,
            by_item=dict(gains),
            bond=spot,
            vwap=average,
            counts=dict(self.cnt),
            cash_covers=self.cash >= spot,
            covers=final["gp"] >= spot and self.cash >= spot,
            after_bond=self.cash - spot + final["marked"],
            visit_history=self.visits,
        )
