"""Pay from collected cash and earned gains, including the first missed renewal."""

from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml.checkin_cycle import early  # noqa: E402
from ml.checkin_cycle.replay import (  # noqa: E402
    DAY,
    GAP,
    HOUR,
    Case,
    Cycle,
    Scenario,
    charts_at,
    choices,
    cost,
)

START = early.STARTS[0]


@pytest.mark.parametrize(
    "cash,gp,paid,success",
    [(30, 60, 30, True), (29, 100, 0, False), (100, 59, 30, False), (40, -1, 0, False)],
)
def test_bill_cannot_double_count_profits_or_sell_held_items(cash, gp, paid, success):
    row = cost(dict(t=START, cash=cash, gp=gp), paid, price=10, number=3, vwap=9)
    assert bool(row["debit"]) == success
    assert row["margin"] == min(cash, gp - paid) - 30


def test_stressed_unit_price_is_rounded_before_multiplication():
    result = cost(dict(t=START, cash=32, gp=32), 0, price=10, number=3, vwap=11)
    assert result["debit"] == 30
    assert not result["stress_covers"] and not result["vwap_covers"]
    with pytest.raises(ValueError):
        cost(dict(t=START, cash=32, gp=32), 0, price=0, number=3, vwap=10)


class Example:
    """One filled round trip earns exactly 100 GP. No further bids are available."""

    caps = {4150: 10}
    limits = caps
    listings = {4150: SimpleNamespace(bid=7, ask=17, family=4150, exempt=False)}

    def __init__(self, price):
        self.price = price

    def choose(self, bank, *_):
        if bank.last == START:
            return [SimpleNamespace(family=4150, item_id=4150, qty=10, bid=7, ask=17)]
        return []

    def units(self, order, *args):
        return order.qty

    def bond(self, t):
        return self.price, self.price

    def mark(self, *args):
        return 7

    def market(self, t):
        return self

    def prices(self, *args):
        return {"quartile": 17}


def execute(which, price):
    state = Cycle(300, Case(START, Scenario(100, 100, 100), "auto", which))
    exchange = Example(price)
    for t in range(START, START + 45 * DAY + GAP, GAP):
        result = state.advance(exchange, t)
        if result is not None:
            return state, result
        state.place(exchange)
    pytest.fail("No closing result")


@pytest.mark.parametrize("cycle", ["bundle", "single"])
def test_account_keeps_capital_and_charges_the_right_clock(cycle):
    state, result = execute(cycle, 33)
    assert result["successful"] and result["paid"] == 99 and result["saved"] == 1
    assert result["cash"] == 301 and result["gp"] == 100
    assert result["t"] == START + 45 * DAY
    assert [b["debit"] for b in result["bills"]] == ([33] * 3 if cycle == "single" else [99])
    for step in state.bank.log[2:]:
        amount = 400 if cycle == "bundle" else 400 - 33 * ((step["t"] - START) // (14 * DAY))
        assert step["capital"] == step["cash"] == amount


def test_first_miss_stops_trading_and_preserves_earlier_debit():
    state, result = execute("single", 55)
    assert result["t"] == START + 28 * DAY
    assert not result["successful"] and len(state.bank.log) == 56
    assert [b["debit"] for b in result["bills"]] == [55, 0]
    assert result["cash"] == 345 and result["saved"] == 45


def test_unsupported_catalogue_means_no_new_buys_and_no_read_of_the_future():
    offers, proof = charts_at(None, None, early.MISSING, "none")
    assert not offers and proof["omitted"] and not proof["projected"]


def test_training_cut_and_sensitivity_scope():
    assert len(early.windows()) == 31
    assert max(t + (b + s) * HOUR + 120 for t, b, s in early.windows()) < early.CUT < START
    assert len(choices(28_000_000)) == 9
    assert len(choices(100_000_000)) == 7
    with pytest.raises(ValueError):
        choices(29_000_000)


def test_missed_deadline_counts_only_submitted_sale_orders():
    class Unsold(Example):
        def units(self, order, *args):
            return order.qty if order.buying else 0

    state = Cycle(300, Case(START, Scenario(100, 100, 100), "auto", "single"))
    market = Unsold(33)
    for t in range(START, START + 14 * DAY + GAP, GAP):
        result = state.advance(market, t)
        if result is None:
            state.place(market)
    assert not result["successful"] and result["slots"] == 1
    assert result["counts"]["visits"] == len(state.bank.log) == 28
    assert result["counts"]["offers"] == 28
    assert result["counts"]["listings"] == 27 and result["counts"]["bids"] == 1
