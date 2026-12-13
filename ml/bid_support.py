"""Offline diagnostic for a higher bid on the unfilled portion of an existing offer."""

from copy import copy
from functools import partial
from types import SimpleNamespace

from ge_advisor.engine.tax import unit_profit
from ge_advisor.engine.verdict import floor_gp
from ml.roundtrip import managed
from ml.roundtrip.market import HOUR

POLICIES = ("standard", "decline", "supported")


def support(market, at, item, planned):
    """The lower median of known buyer prices, capped by the entry plan."""
    grid = market.five
    idx = grid.known(at, HOUR)
    bars = grid.bars[idx, market.index[item]]
    prices = sorted(int(p) for p in bars["high"][bars["hv"] > 0])
    if len(prices) < 3:
        return None
    return min(planned, prices[(len(prices) - 1) // 2])


def keep(market, order, proposed, params, policy):
    if policy not in POLICIES:
        raise ValueError("Unknown bid policy")
    if proposed <= order.buy_price or policy == "standard":
        return True
    if policy == "decline":
        return False
    target = support(market, order.ts, order.item_id, order.ask)
    return target is not None and unit_profit(proposed, target, order.exempt) >= floor_gp(
        proposed, params
    )


def factory(market, stop, policy):
    """Use a local subclass. The original, content-checked account stays unchanged."""
    if policy not in POLICIES:
        raise ValueError("Unknown bid policy")
    make = managed.wrapper(market, stop)
    if make.func is not managed.Managed or make.args:
        raise ValueError("Unexpected account adapter")
    options = make.keywords.copy()
    source = options["live"]

    class Conditional(source.Account):
        refused = 0
        partial_refused = 0

        def _manage_buy(self, slot, t, d, recent, history, stale, params):
            # The manager proposes a change in cash and ticket terms. There is no
            # market settlement between the proposal and this accept/cancel choice.
            before = copy(t)
            cash = self.cash
            super()._manage_buy(slot, t, d, recent, history, stale, params)
            if t.buy_price <= before.buy_price or keep(market, before, t.buy_price, params, policy):
                return
            if (
                t.buy_done
                or self.open[slot] is not t
                or t.spent != before.spent
                or t.bought != before.bought
                or self.cash + t.unspent != cash + before.unspent
            ):
                raise ValueError(
                    "A proposed price change moved more than the remaining reservation"
                )
            self.refused += 1
            self.partial_refused += int(before.bought > 0)
            refund = before.unspent
            self.open[slot] = before
            self.cash = cash
            self.cancel_buy(slot, d)
            if self.cash != cash + refund or before.bought != before.held:
                raise ValueError("Declining a raise failed to reconcile")

    options["live"] = SimpleNamespace(Account=Conditional)
    return partial(managed.Managed, **options)
