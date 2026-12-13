"""Self-financing custody for passive round trips on five-minute public bars.

The bid occupies the slot even if it never fills. After two hours any residual stays
in the slot until a volume-limited instant sale can actually absorb the stock.
"""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from ge_advisor import reference_data
from ge_advisor.engine.tax import net_proceeds
from ml.roundtrip.market import DAY, HOUR, STEP
from ml.roundtrip.outcomes import BID_BARS, HORIZON
from ml.roundtrip.selection import Offer

EXEMPT = reference_data.load_tax_exempt()


def mark_price(market, ts, item):
    """Last received low price within a day, floored and taxed. Missing means zero."""
    grid = market.five
    latest = grid.index(ts) - 1
    floor = max(-1, latest - DAY // STEP)
    j = market.index[item]
    for i in range(latest, floor, -1):
        if 0 < grid.seen[i] < ts and grid.bars[i, j]["lv"] > 0:
            return net_proceeds(int(grid.bars[i, j]["low"]), item in EXEMPT)
    return 0


@dataclass
class Position:
    offer: Offer
    issued: int
    bought: int = 0
    sold: int = 0
    first_sale: int = 0
    flow: int = 0

    @property
    def remaining(self):
        return self.bought - self.sold

    @property
    def escrow(self):
        return 0 if self.first_sale else (self.offer.qty - self.bought) * self.offer.bid

    def take(self, volume, percentage, limit):
        amount, self.flow = divmod(self.flow + volume * percentage, 100)
        return min(amount, limit)


class Accounting:
    """Shared cash, drawdown and by-item accounting for both execution simulators."""

    def balance(self, gain, escrow, basis, marked):
        total = self.cash + escrow + marked
        if (
            total != self.capital + sum(gain.values())
            or min(self.cash, escrow, basis, marked) < 0
            or marked > basis
        ):
            raise ValueError("Cash, inventory and attributed P&L disagree")
        self.peak = max(self.peak, total)
        self.drawdown = max(self.drawdown, self.peak - total)
        return {
            "cash": self.cash,
            "escrow": escrow,
            "basis": basis,
            "marked": marked,
            "realized": self.cash + escrow + basis - self.capital,
            "gp": total - self.capital,
            "occupied_s": self.occupied,
            "by_item": dict(gain),
        }

    def result(self, daily):
        latest = daily[-1]
        hours = self.slots * 24 * len(daily)
        occupied = self.occupied / HOUR
        return {
            **latest,
            "bids": self.count["bids"],
            "filled_bids": self.count["filled_bids"],
            "bought_gp": self.count["bought_gp"],
            **self.count,
            "daily_gp": np.diff([0, *(d["gp"] for d in daily)]).tolist(),
            "drawdown": self.drawdown,
            "available_hours": hours,
            "per_available": latest["gp"] / hours,
            "per_occupied": latest["gp"] / occupied if occupied else None,
        }


class Wallet(Accounting):
    def __init__(self, capital, slots, capture):
        if capital <= 0 or not 1 <= slots <= 8 or not 1 <= capture <= 100:
            raise ValueError("Invalid wallet or participation")
        self.capital = self.cash = capital
        self.slots, self.capture = slots, capture
        self.positions = {}
        self.used, self.gain, self.count = Counter(), Counter(), Counter()
        self.expiry = deque()
        self.peak, self.drawdown = capital, 0
        self.occupied = 0

    @property
    def free(self):
        return self.slots - len(self.positions)

    def place(self, ts, orders):
        families = {o.family for o in orders}
        if (
            len(orders) > self.free
            or len(families) < len(orders)
            or families.intersection(self.positions)
            or any(not 0 < o.qty <= o.remaining or o.bid <= 0 for o in orders)
            or sum(o.cost for o in orders) > self.cash
        ):
            raise ValueError("Infeasible order set")
        for o in orders:
            self.cash -= o.cost
            self.positions[o.family] = Position(o, ts)
            self.count["bids"] += 1

    def _buy(self, p, ts, low, lv):
        o = p.offer
        if low and low <= o.bid:
            bought = p.take(lv, self.capture, o.qty - p.bought)
            if bought:
                if not p.bought:
                    self.count["filled_bids"] += 1
                self.expiry.append((ts + 4 * HOUR, o.family, bought))
                self.used[o.family] += bought
                self.count["bought_gp"] += bought * o.bid
                p.bought += bought
        if p.bought == o.qty or ts - p.issued >= (1 + BID_BARS) * STEP:
            self.cash += p.escrow
            p.first_sale = ts + 2 * STEP
            p.flow = 0

    def _sell(self, p, ts, low, lv, high, hv):
        o = p.offer
        if ts - p.issued <= HORIZON:
            if high < o.ask:
                return
            sold = p.take(hv, self.capture, p.remaining)
            price = o.ask
        else:
            if ts - p.issued == HORIZON + STEP:
                p.flow = 0
            if not low:
                return
            sold = p.take(lv, min(10, self.capture), p.remaining)
            price = min(o.ask, int(low))
            self.count["liquidated_basis_gp"] += o.bid * sold
        gp = sold * net_proceeds(price, o.item_id in EXEMPT)
        p.sold += sold
        self.cash += gp
        self.gain[o.item_id] += gp - sold * o.bid

    def advance(self, market, ts, *, final=False):
        """Use only the last closed interval if it has arrived. A late bar gives no fills."""
        while self.expiry and self.expiry[0][0] <= ts:
            _, key, qty = self.expiry.popleft()
            self.used[key] -= qty
        self.occupied += len(self.positions) * STEP
        i = market.five.index(ts) - 1
        arrived = 0 <= i < len(market.five.seen) and 0 < market.five.seen[i] < ts
        for key, p in list(self.positions.items()):
            if ts - p.issued <= STEP:  # no credit for the bucket already in progress
                continue
            j = market.index[p.offer.item_id]
            low, lv, high, hv = market.five.bars[i, j].item() if arrived else (0, 0, 0, 0)
            if not p.first_sale:
                self._buy(p, ts, low, lv)
            elif ts >= p.first_sale:
                self._sell(p, ts, low, lv, high, hv)
            if p.first_sale and not p.remaining:
                self.count["completed"] += int(p.bought > 0)
                del self.positions[key]

    def equity(self, market, ts):
        gain = self.gain.copy()
        escrow = basis = marked = 0
        for p in self.positions.values():
            escrow += p.escrow
            if not p.remaining:
                continue
            o = p.offer
            price = mark_price(market, ts, o.item_id)
            value = p.remaining * min(o.bid, price)
            marked += value
            basis += p.remaining * o.bid
            gain[o.item_id] += value - p.remaining * o.bid
        return self.balance(gain, escrow, basis, marked)

    def holdings(self):
        return {
            p.offer.item_id: {"units": p.remaining, "cost_gp": p.remaining * p.offer.bid}
            for p in self.positions.values()
            if p.remaining
        }
