"""Python records and argument adapters for ge_core::checkins."""

from dataclasses import dataclass
from typing import NamedTuple

from ge_advisor.engine._bridge import call

from ge_advisor.engine.tax import unit_profit as unit_profit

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


def _market(data):
    data["passages"] = tuple(Passage(*row) for row in data["passages"])
    data["chart"] = _features(data["chart"])
    return Market(**data)


def _features(values):
    # Integer input columns are exposed as ints in the Python record.
    integers = (0, 1, 11, 12, 16, 18, 32, 33, 34)
    return tuple(int(v) if i in integers else v for i, v in enumerate(values))


def _ticket(data):
    data["features"] = _features(data["features"])
    return Ticket(**data)


def percentile(ordered, n):
    return call("checkins.percentile", ordered, n)


def middle(values):
    return call("checkins.middle", list(values))


def prices(rows, exempt, recipe):
    return call("checkins.prices", rows, exempt, recipe)


def reprice(rows, exempt, recipe, cost, age, floor_visits):
    return call("checkins.reprice", rows, exempt, recipe, cost, age, floor_visits)


def passage(bars, t, buy_hours, sell_hours, exempt, recipe):
    return Passage(*call("checkins.passage", bars, t, buy_hours, sell_hours, exempt, recipe))


def screen(item, family, limit, exempt, bars, buy_hours, sell_hours, recipes=RECIPES):
    result = call(
        "checkins.screen", item, family, limit, exempt, bars, buy_hours, sell_hours, tuple(recipes)
    )
    return tuple(map(_market, result))


def ticket(offer, qty):
    return _ticket(call("checkins.ticket", offer, qty))
