"""Recompute exact quote choices separately, directly from historical bars."""

from functools import lru_cache
from math import sqrt

from ml.checkin_cycle.audit import GAP, credit, require
from ml.roundtrip.market import DAY


def statistic(deltas, blend):
    estimates = []
    for group in deltas:
        n = len(group)
        require(n == 14, "Missing history")
        total = sum(group)
        error = sqrt((n * sum(x * x for x in group) - total**2) / (n - 1))
        estimates.append((total - (0 if blend else error)) / n)
    return sum(estimates) / 2 if blend else min(estimates)


class Judge:
    def __init__(self, reader):
        self.reader = reader
        self.raw = reader.raw
        self.adjust = lru_cache(maxsize=150000)(self.adjust)
        self.live = lru_cache(maxsize=100000)(self.live)

    def live(self, t, i):
        bid, ask = self.raw.prices(t, i)
        return (bid, ask) if ask else (0, 0)

    def adjust(self, t, mode, i, bid, q, base, limit, floor):
        buy = limit > 0
        if mode == "off" or not base or (not buy and credit(i, base) <= bid):
            return base, q
        slot = self.raw.bond(t)[0]
        best = (0, 0, 0)
        chosen = base, q
        for offset in (-1, 1):
            px = base + offset
            if buy:
                ask = self.raw.menu(t)[i][3]
                if px < floor or credit(i, ask) <= px:
                    continue
                qty = min(q, base * q // px)
                if qty < 1:
                    continue
            else:
                if credit(i, px) <= bid or (px > base and credit(i, px) == credit(i, base)):
                    continue
                qty = q
            if mode == "inside":
                if offset == (1 if buy else -1):
                    return px, qty
                continue
            pairs = []
            for level in (10, 100):
                changes = []
                for at in range(t - DAY, t - 15 * DAY, -DAY):
                    old = self.live(at, i)[0 if buy else 1]
                    difference = 0
                    for sign, move, quantity in ((-1, 0, q), (1, offset, qty)):
                        historical = old + move if old else 0
                        available = (
                            self.reader.available(at, i, historical, limit, "original", 100, level)
                            if historical > 0
                            else 0
                        )
                        units = min(quantity, available)
                        if buy:
                            sell = self.live(at + GAP, i)[1]
                            demand = self.reader.available(
                                at + GAP, i, sell, 0, "original", 100, level
                            )
                            successful = min(units, demand)
                            remainder = units - successful
                            mark = min(historical, self.raw.mark(at + DAY, i))
                            income = (
                                credit(i, sell) * successful + mark * remainder - historical * units
                            )
                            duration = 1 + int(units > 0) + int(remainder > 0)
                        else:
                            income = (credit(i, base + move) - bid) * units
                            duration = 1 + int(quantity > units)
                        difference += sign * (224 * income - slot * duration)
                    changes.append(difference)
                pairs.append(changes)
            proposal = (statistic(pairs, mode == "average"), -1, -offset)
            if proposal > best:
                best = proposal
                chosen = px, qty
        return chosen


def trial(source, wallet):
    ticks = [*wallet["orders"], dict(fills=wallet["result"]["last_fills"])]
    seen = []
    for j, tick in enumerate(wallet["orders"]):
        for f, i, b, _, q, t, ask, _ in tick["orders"]:
            if ask is not None or len(seen) >= 10 or credit(i, source.menu(t)[i][3]) - b != 1:
                continue
            bought = dict(ticks[j + 1]["fills"])[f]
            sold = listed = None
            if j + 2 < len(ticks):
                sold = 0
                if bought:
                    (stock,) = [v for v in ticks[j + 1]["orders"] if v[0] == f]
                    require(
                        stock[1] == i and stock[2] == b and stock[4] == bought,
                        "Unlinked trial sale",
                    )
                    listed = stock[6]
                    sold = dict(ticks[j + 2]["fills"])[f]
            seen.append(
                dict(
                    at=t, item=i, family=f, bid=b, requested=q, bought=bought, ask=listed, sold=sold
                )
            )
    done = [r for r in seen if r["sold"] is not None]
    request = sum(r["requested"] for r in done)
    sold = sum(r["sold"] for r in done)
    point = done[-1]["at"] + DAY if len(done) == 10 else None
    gate = point is not None and 5 * sold < request
    expected = dict(
        at=point,
        step_down=gate,
        entries=seen,
        count=len(done),
        requested=request,
        bought=sum(r["bought"] for r in done),
        sold=sold,
        profit=sum(r["sold"] * (credit(r["item"], r["ask"]) - r["bid"]) for r in done if r["sold"]),
    )
    require(wallet["result"]["observed"] == expected, "Wrong actual first ten")
    return point if gate else None
