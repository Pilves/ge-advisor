"""Observations at the instant a manager proposes a higher price on a standing bid."""

from copy import copy
from functools import partial
from types import SimpleNamespace

import numpy as np

from ge_advisor.engine.tax import break_even_ask, unit_profit
from ge_advisor.engine.verdict import floor_gp
from ml.roundtrip import managed
from ml.roundtrip.market import HOUR, STEP

EVIDENCE = (
    "known",
    "supply_bars",
    "demand_bars",
    "supply",
    "demand",
    "touches",
    "near_bid",
    "profitable",
    "repeat_demand",
    "at_ask",
    "middle_margin",
    "recent_margin",
    "fallback_margin",
    "buyer_range",
    "seller_move",
    "buyer_move",
    "imbalance",
)
FIELDS = (
    "age",
    "since_move",
    "bought_share",
    "raises",
    "initial",
    "new",
    "remaining",
    "initial_qty",
    "new_stake",
    "proposed_stake",
    "retained_size",
    "jump",
    "above_initial",
    "quoted_margin",
    "remaining_margin",
    "floor",
    "tick",
    "entry_supported",
    "fraction_spent",
    *(f"{period}_{name}" for period in ("entry", "now", "during") for name in EVIDENCE),
)


def _window(rows, price, ask, qty, exempt, required):
    """Only received trades. Remove the largest profitable demand bar for repeat support."""
    supply = rows[rows["lv"] > 0]
    demand = rows[rows["hv"] > 0]
    highs = np.floor(demand["high"]).astype(np.int64)
    lows = supply["low"]
    low_vol = int(supply["lv"].sum())
    high_vol = int(demand["hv"].sum())
    near_bid = lows <= price
    profits = demand["hv"][highs >= required]
    if len(highs):
        middle = int(np.sort(highs)[(len(highs) - 1) // 2])
        middle_margin = unit_profit(price, middle, exempt) / price
        recent_margin = unit_profit(price, int(highs[-1]), exempt) / price
        spread = (int(highs.max()) - int(highs.min())) / price
    else:
        middle = 0
        middle_margin = recent_margin = -1
        spread = 0
    values = (
        len(rows),
        len(supply),
        len(demand),
        low_vol / qty,
        high_vol / qty,
        int(near_bid.sum()),
        int(supply["lv"][near_bid].sum()) / qty,
        len(profits),
        int(profits.sum() - profits.max(initial=0)) / qty,
        int(demand["hv"][highs >= ask].sum()) / qty,
        middle_margin,
        recent_margin,
        unit_profit(price, int(lows[-1]), exempt) / price if len(lows) else -1,
        spread,
        (float(lows[-1]) - float(lows[0])) / price if len(lows) > 1 else 0,
        (int(highs[-1]) - int(highs[0])) / price if len(highs) > 1 else 0,
        (high_vol - low_vol) / max(1, high_vol + low_vol),
    )
    return values, middle


def evidence(market, before, proposal, at, params):
    """Initial, recent and newly received evidence through the current decision."""
    price = proposal.buy_price
    qty = proposal.buy_qty
    if price <= before.buy_price or at <= before.ts or qty <= 0 or proposal.buy_filled:
        raise ValueError("Expected a newly proposed increase")
    grid = market.five
    j = market.index[before.item_id]
    previous = grid.known(before.ts, HOUR)
    known = grid.known(at, HOUR)
    since = known[grid.seen[known] >= before.ts]
    required = break_even_ask(price + 1, before.exempt)
    args = (price, before.ask, qty, before.exempt, required)
    start, median = _window(grid.bars[previous, j], *args)
    recent, _ = _window(grid.bars[known, j], *args)
    during, _ = _window(grid.bars[since, j], *args)
    minimum = floor_gp(price, params)
    support = (
        start[2] >= 3 and unit_profit(price, min(median, before.ask), before.exempt) >= minimum
    )
    stake = before.spent + price * qty
    x = (
        (at - before.ts) / STEP,
        (at - before.buy_at) / STEP,
        before.bought / before.qty,
        before.raises,
        before.bid,
        price,
        qty,
        before.qty,
        stake,
        price * qty,
        qty / (before.buy_qty - before.buy_filled),
        price / before.buy_price - 1,
        price / before.bid - 1,
        unit_profit(before.bid, before.ask, before.exempt) / before.bid,
        unit_profit(price, before.ask, before.exempt) / price,
        minimum / price,
        int(price < 1000),
        int(support),
        before.spent / stake,
        *start,
        *recent,
        *during,
    )
    if len(x) != len(FIELDS) or not np.isfinite(x).all():
        raise ValueError("Invalid bid revision evidence")
    return x


def factory(market, stop, accept):
    """Intercept the proposal before a trade can occur. A refusal refunds cash once."""
    make = managed.wrapper(market, stop)
    if make.func is not managed.Managed or make.args:
        raise ValueError("Unexpected account adapter")
    options = make.keywords.copy()
    source = options["live"]

    class Conditional(source.Account):
        refused = partial_refused = proposed = 0

        def _manage_buy(self, slot, t, d, recent, history, stale, params):
            old, cash = copy(t), self.cash
            super()._manage_buy(slot, t, d, recent, history, stale, params)
            if t.buy_price <= old.buy_price:
                return
            if (
                t.buy_done
                or self.open[slot] is not t
                or t.spent != old.spent
                or t.bought != old.bought
                or self.cash + t.unspent != cash + old.unspent
            ):
                raise ValueError("Repricing changed more than unspent cash")
            self.proposed += 1
            if accept(old, t, d, params):
                return
            self.refused += 1
            self.partial_refused += int(old.bought > 0)
            refund = old.unspent
            self.open[slot], self.cash = old, cash
            self.cancel_buy(slot, d)
            if self.cash != cash + refund or old.held != old.bought:
                raise ValueError("A cancelled offer failed to reconcile")

    return partial(managed.Managed, **{**options, "live": SimpleNamespace(Account=Conditional)})
