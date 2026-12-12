"""A manual GE strategy for visits separated by several hours.

The caller supplies closed hourly observations in chronological order. Each earlier
example quotes the item from the prices known at that earlier decision. Nothing can
turn a purchase into a sale until the next visit.
"""

from dataclasses import dataclass
from math import sqrt
from typing import NamedTuple

from ge_advisor.engine.filters import resale_supported
from ge_advisor.engine.tax import break_even_ask, net_proceeds, off_round_ask, unit_profit

HOUR = 3600
DAYS = 14
HISTORY = 17 * 24
RECIPES = ("quartile", "middle", "steady", "discount")
FULL = 100


class Bar(NamedTuple):
    low: int
    ceiling: int
    supply: int
    high: int
    demand: int


EMPTY = Bar(0, 0, 0, 0, 0)


class Passage(NamedTuple):
    bid: int
    ask: int
    supply: int
    demand: int
    mark: int


@dataclass(frozen=True, slots=True)
class Market:
    item_id: int
    family: int
    limit: int
    exempt: bool
    bid: int
    ask: int
    recipe: str
    buy_hours: int
    sell_hours: int
    limit_qty: int
    passages: tuple[Passage, ...]
    chart: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Ticket:
    item_id: int
    family: int
    bid: int
    ask: int
    qty: int
    recipe: str
    net: int
    rule: float
    flow: float
    completed: int
    bought: int
    features: tuple[float, ...]

    @property
    def cost(self):
        return self.qty * self.bid


def percentile(ordered, n):
    """Integer nearest lower order statistic of an already sorted, nonempty sequence."""
    return ordered[(len(ordered) - 1) * n // FULL]


def middle(values):
    return percentile(sorted(values), 50)


def prices(rows, exempt, recipe):
    """Quote an entry and an indicative exit. Both use integer prices and the legal tax."""
    lows = sorted(b.low for b in rows if b.low > 0 and b.supply > 0)
    highs = sorted(b.high for b in rows if b.high > 0 and b.demand > 0)
    if min(len(lows), len(highs)) < 12:
        return 0, 0
    if recipe == "quartile":
        return percentile(lows, 25), off_round_ask(percentile(highs, 75), exempt)
    if recipe == "middle":
        return percentile(lows, 50), off_round_ask(percentile(highs, 50), exempt)
    if recipe not in RECIPES:
        raise ValueError("Unknown price rule")
    fresh_l = [b.low for b in rows[-6:] if b.low > 0 and b.supply > 0]
    fresh_h = [b.high for b in rows[-6:] if b.high > 0 and b.demand > 0]
    if min(len(fresh_l), len(fresh_h)) < 3:
        return 0, 0
    bid = min(middle(fresh_l), percentile(lows, 50))
    if recipe == "discount":
        bid = min(bid, percentile(lows, 25)) * 97 // FULL
    else:
        bid += 1
    ask = min(middle(fresh_h), percentile(highs, 60))
    return bid, off_round_ask(max(1, ask - 1), exempt)


def reprice(rows, exempt, recipe, cost, age, floor_visits):
    """An initial listing has age zero. Missing price evidence never creates an offer."""
    if cost < 1 or age < 0 or floor_visits < 0:
        raise ValueError("Check cost basis and listing age")
    _, ask = prices(rows[-24:], exempt, recipe)
    if not ask:
        return None
    if age < floor_visits:
        ask = max(ask, break_even_ask(cost, exempt))
    return ask


def passage(bars, t, buy_hours, sell_hours, exempt, recipe):
    bid, _ = prices(bars[t - 24 : t], exempt, recipe)
    entry_end = t + buy_hours
    stop = entry_end + sell_hours
    _, ask = prices(bars[entry_end - 24 : entry_end], exempt, recipe)
    if not bid or not ask:
        return Passage(0, 0, 0, 0, 0)
    supply = sum(b.supply for b in bars[t:entry_end] if 0 < b.ceiling <= bid)
    demand = sum(b.demand for b in bars[entry_end:stop] if b.high >= ask)
    last = next((b.low for b in reversed(bars[stop - 24 : stop]) if b.supply and b.low > 0), 0)
    return Passage(bid, ask, supply, demand, net_proceeds(last, exempt))


def screen(item, family, limit, exempt, bars, buy_hours, sell_hours, recipes=RECIPES):
    """Build the same 14 prior start times, excluding an incomplete final outcome."""
    if len(bars) != HISTORY or not 1 <= buy_hours <= 24 or not 1 <= sell_hours <= 24:
        raise ValueError("Expected complete hours and a 17-day chart")
    if item <= 0 or not limit or limit < 1 or resale_supported(item):
        return ()
    recent = bars[-24:]
    week = bars[-168:]
    if sum(bool(b.low and b.high) for b in recent[-6:]) < 3:
        return ()
    traded = sum(bool(b.low and b.high) for b in week)
    if traded < 84:
        return ()
    low = sorted(b.low for b in recent if b.low and b.supply)
    high = sorted(b.high for b in recent if b.high and b.demand)
    if min(len(low), len(high)) < 12:
        return ()
    week_l = sorted(b.low for b in week if b.low and b.supply)
    week_h = sorted(b.high for b in week if b.high and b.demand)
    mid = percentile(low, 50)
    ref = percentile(week_l, 50)
    recent_l = middle([b.low for b in recent[-6:] if b.low])
    recent_h = middle([b.high for b in recent[-6:] if b.high])
    # Reject large price dislocations, stale sides and a single burst of activity.
    if (
        not ref
        or not mid
        or not recent_l
        or not recent_h
        or not week_h
        or not 70 * ref <= 100 * recent_l <= 130 * ref
        or not 80 * mid <= 100 * recent_l <= 120 * mid
        or sum(b.supply + b.demand for b in recent) * 7 > 3 * sum(b.supply + b.demand for b in week)
    ):
        return ()
    buy_vol = sum(b.supply for b in recent)
    sell_vol = sum(b.demand for b in recent)
    if min(buy_vol, sell_vol) < 10:
        return ()
    chart = (
        buy_hours,
        sell_hours,
        traded / 168,
        mid / ref - 1,
        recent_l / mid - 1,
        recent_h / recent_l - 1,
        percentile(high, 50) / mid - 1,
        percentile(week_h, 50) / ref - 1,
        (percentile(low, 90) - percentile(low, 10)) / mid,
        (percentile(high, 90) - percentile(high, 10)) / mid,
        (percentile(week_l, 90) - percentile(week_l, 10)) / ref,
        buy_vol,
        sell_vol,
        (buy_vol - sell_vol) / (buy_vol + sell_vol),
        max(b.supply for b in recent) / buy_vol,
        max(b.demand for b in recent) / sell_vol,
    )
    gap_days = (buy_hours + sell_hours + 23) // 24
    starts = [HISTORY - 24 * (gap_days + d) for d in range(DAYS)]
    options = []
    for recipe in recipes:
        bid, ask = prices(recent, exempt, recipe)
        if bid <= 0 or unit_profit(bid, ask, exempt) < 1 or ask * 10 > bid * 16:
            continue
        paths = tuple(passage(bars, t, buy_hours, sell_hours, exempt, recipe) for t in starts)
        if sum(p.bid > 0 for p in paths) < 10:
            continue
        # Require recurrent demand at the proposed style of ask, not just total volume.
        depth = percentile(sorted(p.demand for p in paths), 25 if recipe == "quartile" else 50)
        size = min(limit, depth // 10)
        if not size:
            continue
        options.append(
            Market(
                item,
                family,
                limit,
                exempt,
                bid,
                ask,
                recipe,
                buy_hours,
                sell_hours,
                size,
                paths,
                chart,
            )
        )
    return tuple(options)


FEATURES = (
    "buy_hours",
    "sell_hours",
    "two_sided",
    "day_week",
    "recent_day",
    "recent_spread",
    "day_spread",
    "week_spread",
    "day_low_range",
    "day_high_range",
    "week_low_range",
    "supply",
    "demand",
    "imbalance",
    "supply_peak",
    "demand_peak",
    "bid",
    "margin",
    "quantity",
    "limit_share",
    "depth_share",
    "load_buy",
    "load_sell",
    "entry_hits",
    "completed",
    "sold_share",
    "stock_share",
    "mean_return",
    "error",
    "worst",
    "without_best",
    "recent_return",
    "quartile",
    "middle",
    "discount",
)


def ticket(offer, qty):
    """Replay exact quantity at past visits and retain only observable ranking inputs."""
    if not 0 < qty <= offer.limit_qty:
        raise ValueError("Quantity exceeds available chart depth")
    bought = sold = entries = completed = 0
    returns = []
    for p in offer.passages:
        take = min(qty, p.supply // 10)
        exit_qty = min(take, p.demand // 10)
        entries += int(take > 0)
        completed += int(take > 0 and exit_qty == take)
        bought += take
        sold += exit_qty
        realized = exit_qty * unit_profit(p.bid, p.ask, offer.exempt)
        loss = (take - exit_qty) * max(0, p.bid - p.mark)
        returns.append((realized - loss) / (p.bid * qty) if p.bid else 0)
    mean = sum(returns) / DAYS
    stderr = sqrt(sum((r - mean) ** 2 for r in returns) / (DAYS * (DAYS - 1)))
    spent = qty * offer.bid
    edge = unit_profit(offer.bid, offer.ask, offer.exempt)
    span = offer.buy_hours + offer.sell_hours
    rule = spent * (mean - stderr) / span
    capacity = DAYS * qty
    buy_flow, sell_flow = offer.chart[11:13]
    flow = (
        edge * min(qty, buy_flow * offer.buy_hours / 240, sell_flow * offer.sell_hours / 240) / span
    )
    values = (
        *offer.chart,
        offer.bid,
        edge / offer.bid,
        qty,
        qty / offer.limit,
        qty / offer.limit_qty,
        qty / buy_flow,
        qty / sell_flow,
        entries / DAYS,
        completed / DAYS,
        sold / capacity,
        (bought - sold) / capacity,
        mean,
        stderr,
        min(returns),
        (sum(returns) - max(returns)) / (DAYS - 1),
        sum(returns[:3]) / 3,
        int(offer.recipe == "quartile"),
        int(offer.recipe == "middle"),
        int(offer.recipe == "discount"),
    )
    return Ticket(
        offer.item_id,
        offer.family,
        offer.bid,
        offer.ask,
        qty,
        offer.recipe,
        edge,
        rule,
        flow,
        completed,
        entries,
        values,
    )
