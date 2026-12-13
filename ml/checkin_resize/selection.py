"""Trade off a further listing against lost margin on fewer units."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite

from ml.checkin_queue import paths
from ml.checkin_turnover.rank import predict

PRIMARY = "probability"
MODES = (PRIMARY, "frequency", "double", "sold", "slow")
POLICIES = ("auto", *MODES, "perfect")
SLOTS = 8 * 2 * 14


def quantities(funded, limit, sold):
    if min(funded, limit) < 1:
        raise ValueError("Check positive quantities")
    grid = {(funded * n + 7) // 8 for n in range(1, 9)}
    grid.add(limit)
    for history in sold:
        if len(history) != 14:
            raise ValueError("Require fourteen observations")
        ordered = sorted(history)
        grid.update(ordered[13 * k // 4] for k in (1, 2, 3))
    return sorted(int(q) for q in grid if 0 < q <= funded)


def decreasing(values):
    """Least-squares projection onto nonincreasing completion probability."""
    blocks = []
    for p in values:
        if not isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Invalid probability")
        blocks.append((p, 1))
        while len(blocks) > 1:
            (a, n), (b, m) = blocks[-2:]
            if a * m >= b * n:
                break
            blocks[-2:] = [(a + b, n + m)]
    return [s / n for s, n in blocks for _ in range(n)]


@dataclass(frozen=True)
class Samples:
    sizes: list
    buy: list
    sold: list
    forecast: list
    prior: list
    margin: int

    def choose(self, mode, spot):
        if mode not in MODES or min(self.margin, spot) <= 0:
            raise ValueError("Unknown selector, quote or bond price")
        raw = self.prior if mode == "frequency" else self.forecast
        slow = mode == "slow"
        rates = decreasing([pair[1] if slow else sum(pair) / 2 for pair in raw])
        estimates = self.sold if mode == "sold" else self.buy
        reward = spot * (2 if mode == "double" else 1) / SLOTS
        options = []
        for q, p, units in zip(self.sizes, rates, estimates, strict=True):
            volume = units[1] / 14 if slow else sum(units) / 28
            options.append((self.margin * volume + reward * p, q))
        return max(options)[1]


def candidates(snapshot, model, orders):
    index = {o.item_id: j for j, o in enumerate(snapshot.menu.offers)}
    curves = {}
    for i, full in sorted(orders):
        j = index[i]
        m = snapshot.menu
        d = m.data[j]
        buys = [d[:, paths.BUY_MAIN + c].tolist() for c in range(2)]
        sales = [d[:, paths.SELL_MAIN + c].tolist() for c in range(2)]
        sizes = quantities(full, int(m.limit[j]), sales)
        buy = []
        sold = []
        for n in sizes:
            buy.append([sum(min(n, k) for k in history) for history in buys])
            sold.append(
                [
                    sum(min(n, b, s) for b, s in zip(buyflow, sellflow, strict=True))
                    for buyflow, sellflow in zip(buys, sales, strict=True)
                ]
            )
        curves[i, full] = (sizes, buy, sold, int(m.edge[j]))
    outputs = predict(model, snapshot, {(i, q) for (i, _), v in curves.items() for q in v[0]})
    return {
        (i, full): Samples(
            sizes,
            buy,
            sold,
            [outputs[i, n].probability for n in sizes],
            [outputs[i, n].frequency for n in sizes],
            margin,
        )
        for (i, full), (sizes, buy, sold, margin) in curves.items()
    }


def hindsight(profile, full, stop, mark):
    """Upper and lower points on every linear piece of the realized payoff."""
    if full <= 0 or stop <= profile.start:
        raise ValueError("Check quantity and clock")
    options = {1, full}
    total = 0
    for lot in profile.sales:
        if lot.end > stop or total >= full:
            break
        total += lot.qty
        if total <= full:
            options.add(total)
        if total < full:
            options.add(total + 1)
    if 0 < profile.capacity <= full:
        options.add(profile.capacity)
    return max((Fraction(*profile.value(n, stop, mark)), n) for n in options)[1]
