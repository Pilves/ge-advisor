"""Sellable prefixes and a resource relaxation for an optimistic gain ceiling."""

from collections import defaultdict
from dataclasses import dataclass

from ml.checkin_headroom.curves import GAP, Curve, Lot
from ml.checkin_headroom.resources import bound

SLOTS = 8
SCALE = 1_000_000
DENOMINATOR = 1_000_000_000


@dataclass(frozen=True, slots=True)
class Trade:
    curve: Curve
    sales: tuple[Lot, ...]
    qty: int
    profit: int

    @property
    def end(self):
        return self.sales[-1].end

    @property
    def cost(self):
        return self.curve.bid * self.qty


def prefixes(c, stop, capital):
    """Emit the endpoints that improve on all shorter prefixes, including abstention.

    If a cumulative gain has already been attained, the earlier endpoint holds
    less stock, ties up no later slot and has at least as much realized gain at
    every later visit up to this endpoint. For a quantity between endpoints,
    linear interpolation preserves both cash and profit at every collection.
    """
    cap = min(c.capacity, capital // 4 // c.bid)
    total = profit = peak = 0
    history = []
    for sale in c.sales:
        if sale.end > stop or total == cap:
            break
        qty = min(cap - total, sale.qty)
        history.append(Lot(sale.end, qty, sale.margin))
        total += qty
        profit += qty * sale.margin
        if profit > peak:
            yield Trade(c, tuple(history), total, profit)
            peak = profit


def jobs(panels, start, stop, seed):
    """An induction on dates first bounds the capital available to each bid.

    By each visit, replace each position with its most profitable sale
    prefix so far and relax cash and family constraints. The eight occupied
    slots still limit how much realized gain can have been collected.
    """
    if seed < 1 or stop <= start or (stop - start) % GAP:
        raise ValueError("Check seed and sale horizon")
    possible = defaultdict(list)
    out = []
    caps = {}
    upper = seed
    for t in range(start, stop, GAP):
        upper = seed + bound(possible, (t - start) // GAP, SLOTS)
        caps[t] = upper
        for item, c in sorted(panels[t].items()):
            if c.start != t or item != c.item or c.capacity < 0 or c.bid <= 0:
                raise ValueError("Incorrect profile")
            prior = t + GAP
            for s in c.sales:
                if s.end > stop:
                    break
                if s.end <= prior or (s.end - t) % GAP or s.qty <= 0:
                    raise ValueError("Missing or repeated sale clock")
                prior = s.end
            for trade in prefixes(c, stop, upper):
                out.append(trade)
                possible[(t - start) // GAP, (trade.end - start) // GAP].append(trade.profit)
    return out, caps


@dataclass
class Program:
    offers: list[Trade]
    capital: dict[int, int]
    coeff: list[int]
    rhs: list[int]
    weights: list[int]
    rows: list[list[tuple[int, int]]]

    def certificate(self, dual):
        """For 0<=x<=1 and Ax<=b, c'x <= b'u + sum(max(0,c-A'u)), u>=0.

        Compute the right side exactly with Python integers. This works even
        with an imperfect solver. The final GP amount is a whole number.
        """
        if len(dual) != len(self.rhs) or any(type(v) is not int or v < 0 for v in dual):
            raise ValueError("A nonnegative integer multiplier is required for every row")
        extra = [v * DENOMINATOR for v in self.coeff]
        total = 0
        for row, b, d in zip(self.rows, self.rhs, dual, strict=True):
            if d:
                total += b * d
                for j, a in row:
                    extra[j] -= a * d
        return (total + sum(w for w in extra if w > 0)) // DENOMINATOR


def formulate(panels, start, stop, seed):
    """Construct exact integer constraints. The last columns represent balance / cap."""
    offers, caps = jobs(panels, start, stop, seed)
    index = {t: len(offers) + i for i, t in enumerate(caps)}
    slots = {t: [] for t in caps}
    cash = {t: [(index[t], -amount)] for t, amount in caps.items()}
    realized = {t: [(index[t], amount)] for t, amount in caps.items()}
    families = defaultdict(list)
    exposure = defaultdict(list)
    for t in caps:
        if t != start:
            realized[t].append((index[t - GAP], -caps[t - GAP]))
    for j, trade in enumerate(offers):
        c = trade.curve
        exposure[c.start, c.family].append((j, 4 * trade.cost))
        left = trade.qty
        posted = c.start
        for sale in trade.sales:
            if sale.end < stop and sale.margin:
                realized[sale.end].append((j, -sale.margin * sale.qty))
            for t in range(posted, sale.end, GAP):
                slots[t].append((j, 1))
                families[t, c.family].append((j, 1))
                cash[t].append((j, c.bid * left))
            posted = sale.end
            left -= sale.qty
        if left:
            raise ValueError("Cannot count unsold inventory")

    coeff = [o.profit for o in offers] + [0] * len(caps)
    program = Program(offers, caps, coeff, [], [], [])

    def add(row, b, weight):
        program.rows.append(row)
        program.rhs.append(b)
        program.weights.append(weight)

    for t in caps:
        add(slots[t], SLOTS, 1)
        add(realized[t], seed if t == start else 0, SCALE)
        add(cash[t], 0, SCALE)
    for row in families.values():
        if len(row) > 1:
            add(row, 1, 1)
    for (t, _), row in exposure.items():
        add(row + [(index[t], -caps[t])], 0, SCALE)
    return program
