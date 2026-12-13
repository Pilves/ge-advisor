"""Score the actual funded quantities rather than extrapolating one allowance."""

from dataclasses import dataclass

import numpy as np

from ge_advisor.engine import checkins, visit_sizes
from ge_advisor.engine.tax import unit_profit
from ml.checkin_queue import paths as p
from ml.roundtrip.market import HOUR

STATS = (
    "hit",
    "bought",
    "sold",
    "closed",
    "held",
    "negative",
    "mean",
    "stderr",
    "worst",
    "without_best",
    "latest_three",
    "buy_depth",
    "sell_depth",
)
BASE = checkins.FEATURES[:16] + (
    "bid",
    "margin",
    "quantity",
    "limit_share",
    "depth_share",
    "load_buy",
    "load_sell",
    "through_buy",
    "through_sell",
    "same_price_purchase_volume",
    "same_price_sale_volume",
)
FEATURES = BASE + tuple(f"{name}_{label}" for label in ("main", "crowded") for name in STATS)
TARGETS = ("upside", "downside", "stock")
HEADS = tuple(f"{name}_{label}" for label in ("main", "crowded") for name in TARGETS)


@dataclass(frozen=True)
class Menu:
    offers: list
    data: np.ndarray
    chart: np.ndarray
    limit: np.ndarray
    basic: np.ndarray
    maximum: np.ndarray
    smaller: np.ndarray
    bid: np.ndarray
    edge: np.ndarray

    @classmethod
    def create(cls, offers, history):
        data = history.data
        if data.shape != (len(offers), checkins.DAYS, p.FIELDS) or not offers:
            raise ValueError("Check bid history dimensions")
        if any(o.recipe != "quartile" for o in offers) or len({o.item_id for o in offers}) != len(
            offers
        ):
            raise ValueError("Each offered item needs a single quote")
        edge = np.array([unit_profit(o.bid, o.ask, o.exempt) for o in offers])
        if (edge < 1).any():
            raise ValueError("No current margin")
        limit = np.array([o.limit for o in offers])
        basic = np.array([o.limit_qty for o in offers])
        maximum = []
        for o in offers:
            count = visit_sizes.windows(o.buy_hours * HOUR)
            depth = checkins.percentile(sorted(h.demand for h in o.passages), 25)
            capacity = min(count * o.limit, depth // 10)
            maximum.append(capacity if o.limit_qty == o.limit else o.limit_qty)
        if np.any(np.array(maximum) < basic):
            raise ValueError("An existing ticket exceeds depth")
        return cls(
            offers,
            data,
            np.asarray([o.chart for o in offers], dtype=np.float64),
            limit,
            basic,
            np.array(maximum),
            np.sort(data[:, :, p.SELL_CROWDED], axis=1)[:, (checkins.DAYS - 1) // 2],
            np.array([o.bid for o in offers]),
            edge,
        )

    def sizes(self, capital):
        """One column for each sizing rule. Zero quantities and duplicates are removed later."""
        budgets = np.asarray(capital)
        if budgets.dtype.kind not in "iu" or np.any(budgets < 1):
            raise ValueError("Use funded integer GP")
        size = budgets // self.bid
        maximum = np.minimum(self.maximum, size // 4)
        return np.column_stack(
            [np.minimum(self.basic, size // d) for d in (32, 8, 4)]
            + [maximum, np.minimum(maximum, self.smaller)]
        )

    def actions(self, capital):
        sizes = np.sort(self.sizes(capital), axis=1)
        distinct = np.diff(sizes, axis=1, prepend=0) > 0
        item, col = np.nonzero(distinct)
        return item, sizes[item, col]


def outcome(records, qty, case):
    """Same first buy and first listing at any quantity. Return signed marked profit."""
    bought = np.minimum(qty, records[..., p.BUY_MAIN + case])
    sold = np.minimum(bought, records[..., p.SELL_MAIN + case])
    held = bought - sold
    cost = records[..., p.BID]
    loss = np.maximum(0, cost - records[..., p.MARK])
    gp = sold * (records[..., p.CREDIT] - cost) - held * loss
    return bought, sold, held, gp


def labels(menu, item, qty, future):
    if not np.array_equal(future[:, p.BID], menu.bid[item]):
        raise ValueError("Historical execution price differs from the original bid")
    values = []
    for case in range(len(p.SHARES)):
        _, _, held, gp = outcome(future, qty, case)
        values.extend(
            (
                np.clip(gp / (qty * menu.edge[item]), 0, 1.5),
                np.clip(-gp / (qty * menu.bid[item]), 0, 1),
                held / qty,
            )
        )
    return np.column_stack(values)


def _measures(data, qty, case):
    stack = qty[:, None]
    bought, sold, held, gp = outcome(data, stack, case)
    exposure = data[:, :, p.BID] * stack
    returns = gp / np.maximum(exposure, 1)
    rate = np.mean(returns, axis=1)
    stderr = np.std(returns, axis=1, ddof=1) / np.sqrt(checkins.DAYS)
    return (
        (bought > 0).mean(axis=1),
        bought.mean(axis=1) / qty,
        sold.mean(axis=1) / qty,
        ((bought > 0) & (held == 0)).mean(axis=1),
        held.mean(axis=1) / qty,
        (gp < 0).mean(axis=1),
        rate,
        stderr,
        np.min(returns, axis=1),
        (returns.sum(axis=1) - returns.max(axis=1)) / (checkins.DAYS - 1),
        np.mean(returns[:, :3], axis=1),
        data[:, :, p.BUY_MAIN + case].mean(axis=1) / qty,
        data[:, :, p.SELL_MAIN + case].mean(axis=1) / qty,
    )


def features(menu, item, qty):
    """Extract one feature row per distinct order from completed pairs only."""
    if np.any(qty <= 0) or np.any(qty > menu.maximum[item]):
        raise ValueError("Proposed size outside the standing bid limit")
    chart = menu.chart[item]
    bid = menu.bid[item]
    d = menu.data[item]
    totals = d[:, :, p.CHEAPER : p.SAME_ASK + 1].sum(axis=1)
    lower, same, higher, equal = totals.T
    parts = [
        chart,
        bid,
        menu.edge[item] / bid,
        qty,
        qty / menu.limit[item],
        qty / menu.basic[item],
        qty / chart[:, 11],
        qty / chart[:, 12],
        lower / np.maximum(1, lower + same),
        higher / np.maximum(1, higher + equal),
        same / (qty * checkins.DAYS),
        equal / (qty * checkins.DAYS),
    ]
    for case in range(len(p.SHARES)):
        parts.extend(_measures(d, qty, case))
    result = np.column_stack(parts)
    if result.shape != (len(item), len(FEATURES)) or not np.isfinite(result).all():
        raise ValueError("Invalid features")
    return result
