"""Consider moving the bid or ask by one GP at the current clock."""

from functools import lru_cache
from math import sqrt

from ge_advisor.engine.tax import net_proceeds
from ml.checkin_fraction.settlement import Setting
from ml.checkin_queue.paths import Archive
from ml.roundtrip.market import DAY, HOUR
from ml.roundtrip.wallet import EXEMPT

GAP = 12 * HOUR
INTERVALS = 224
DAYS = 14
PRIOR = (Setting(100, 10, 10, "original"), Setting(100, 100, 100, "original"))
PRIMARY = "paired"
MODES = {
    "auto": ("off", "off"),
    PRIMARY: ("paired", "paired"),
    "purchase": ("paired", "off"),
    "listing": ("off", "paired"),
    "average": ("average", "average"),
    "inside": ("inside", "inside"),
    "raise": ("inside", "off"),
    "lower": ("off", "inside"),
}


def value(differences, guard):
    """Use paired changes within each historical window. Keep rates separate."""
    means = []
    for group in differences:
        if len(group) != DAYS:
            raise ValueError("Check prior windows")
        center = sum(group) / DAYS
        if guard:
            stderr = sqrt(sum((v - center) ** 2 for v in group) / (DAYS * (DAYS - 1)))
            center -= stderr
        means.append(center)
    if len(means) != 2:
        raise ValueError("Use both scenarios")
    return min(means) if guard else sum(means) / 2


def select(mode, offsets, buy, simulate):
    if mode == "off" or not offsets:
        return 0
    if mode == "inside":
        step = 1 if buy else -1
        return step if step in offsets else 0
    if mode not in ("average", "paired"):
        raise ValueError("Unknown offset policy")
    base = simulate(0)
    top = (0, 0, 0)
    for step in offsets:
        delta = [
            [a - b for a, b in zip(proposal, control, strict=True)]
            for proposal, control in zip(simulate(step), base, strict=True)
        ]
        top = max(top, (value(delta, mode == "paired"), -abs(step), -step))
    return -top[2]


def bid_options(item, bid, ask, qty, restricted):
    result = {0: qty}
    if qty <= 0 or bid < 1 or net_proceeds(ask, item in EXEMPT) <= bid:
        raise ValueError("Unprofitable or empty initial ticket")
    for step in (-1, 1):
        p = bid + step
        if p >= (50 if restricted else 1) and p < net_proceeds(ask, item in EXEMPT):
            n = min(qty, bid * qty // p)
            if n:
                result[step] = n
    return result


def ask_options(item, bid, ask):
    current = net_proceeds(ask, item in EXEMPT)
    if current <= bid:
        return ()
    return tuple(
        step
        for step in (-1, 1)
        if net_proceeds(ask + step, item in EXEMPT) > bid
        and (step < 0 or net_proceeds(ask + step, item in EXEMPT) > current)
    )


def historical_sale(sold, qty, margin, spot):
    return min(sold, qty) * margin * INTERVALS - int(sold < qty) * spot


def historical_bid(bought, sold, qty, bid, credit, mark, spot):
    bought = min(bought, qty)
    sold = min(bought, sold)
    held = bought - sold
    gp = sold * (credit - bid) - held * max(0, bid - mark)
    return gp * INTERVALS - (1 + int(bought > 0) + int(held > 0)) * spot


class Evidence:
    def __init__(self, exchange):
        self.exchange = exchange
        self.archive = Archive(exchange.early.market, exchange.later.market)
        for name in ("historical", "listing", "bid", "ask"):
            setattr(self, name, lru_cache(maxsize=60000)(getattr(self, name)))

    def quotes(self, t, i):
        values, _ = self.archive.quotes(t)
        return tuple(int(q) for q in values[:, self.archive.columns[i]])

    def historical(self, t, i, limit, offset, scenario):
        bid = self.quotes(t, i)[0]
        ask = self.quotes(t + GAP, i)[1]
        offer = bid + offset if bid else 0
        bought = self.exchange.capacity(t, i, offer, limit, scenario.side(True)) if offer > 0 else 0
        sold = self.exchange.capacity(t + GAP, i, ask, 0, scenario.side(False)) if ask else 0
        mark = self.exchange.market(t + DAY).mark(t + DAY, i)
        return bought, sold, offer, net_proceeds(ask, i in EXEMPT), mark

    def listing(self, t, i, offset, scenario):
        ask = self.quotes(t, i)[1]
        if not ask or ask + offset <= 0:
            return 0
        return self.exchange.capacity(t, i, ask + offset, 0, scenario.side(False))

    def bid(self, t, mode, i, limit, bid, ask, qty, restricted, spot):
        choices = bid_options(i, bid, ask, qty, restricted)

        def simulate(step):
            groups = []
            for scenario in PRIOR:
                series = []
                for days in range(1, DAYS + 1):
                    a, b, price, credit, mark = self.historical(
                        t - days * DAY, i, limit, step, scenario
                    )
                    series.append(historical_bid(a, b, choices[step], price, credit, mark, spot))
                groups.append(series)
            return groups

        offset = select(mode, tuple(k for k in choices if k), True, simulate)
        return bid + offset, choices[offset]

    def ask(self, t, mode, i, bid, ask, qty, spot):
        if not ask or self.quotes(t, i)[1] == 0:
            return ask
        if self.quotes(t, i)[1] != ask:
            raise ValueError("Expected the refreshed ask")

        def simulate(step):
            gain = net_proceeds(ask + step, i in EXEMPT) - bid
            return [
                [
                    historical_sale(self.listing(t - d * DAY, i, step, v), qty, gain, spot)
                    for d in range(1, DAYS + 1)
                ]
                for v in PRIOR
            ]

        return ask + select(mode, ask_options(i, bid, ask), False, simulate)
