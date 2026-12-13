"""Account, time, tax, inventory and availability checks for manual lunch returns."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml.checkin_exit import execution  # noqa: E402
from ml.checkin_lunch.replay import Exchange, gap  # noqa: E402
from ml.checkin_lunch.wallet import RULES, Order, Wallet, visits  # noqa: E402
from ml.checkin_study.wallet import Bid  # noqa: E402
from ml.roundtrip.market import BAR, DAY, HOUR  # noqa: E402

START = 3 * DAY + 8 * HOUR
NOON = START + 4 * HOUR
LATE = START + 8 * HOUR
NIGHT = START + 12 * HOUR
ITEM = 4151
PRICE = 90
SALE = 110
COINS = 3600


class Tape:
    @staticmethod
    def mark(t, item):
        return 80

    @staticmethod
    def prices(t, item):
        return {"quartile": SALE}

    @staticmethod
    def bond(t):
        return 100, 110


def place(family=1, qty=10):
    bid = Bid(ITEM, family, PRICE, SALE, qty, "quartile")
    return SimpleNamespace(choose=lambda *args: [bid], caps={ITEM: 30}, limits={ITEM: 10})


EMPTY = SimpleNamespace(choose=lambda *args: [])


def initial(mode="four", days=1, payment=False):
    a = Wallet(COINS, mode, START, START + days * DAY, payment)
    a.arrive(START, Tape, lambda *_: 0)
    a.place(place())
    return a


def test_policy_clocks_and_primary_alternation():
    expected = dict(twice=28, optional=35, opposite=35, daily=42, four=56, list=35)
    for policy in RULES:
        count = sum(visits(policy, START + k * HOUR) for k in range(14 * 24))
        assert count == expected[policy]
    assert visits("optional", NOON) and not visits("optional", NOON + DAY)
    assert visits("opposite", NOON + DAY) and not visits("opposite", NOON)
    assert [gap(t) for t in (START, NOON, LATE, NIGHT)] == [12, 8, 4, 12]
    with pytest.raises(ValueError):
        visits("optional", START + 1)


def test_partial_bid_retains_clock_and_escrow_at_both_optional_visits():
    a = initial()
    for t, n in [(NOON, 2), (LATE, 7)]:
        a.arrive(t, Tape, lambda o, at: n if o.at == START else 0)  # noqa: B023
        assert a.cash == 2700 and a.pending["capital"] == COINS - n * 90
        assert a.orders[1].at == START and a.pending["free"] == 0
        assert a.progress[1] == n
        a.place(None)
    a.arrive(NIGHT, Tape, lambda o, _: 7)
    assert a.cash == 2970 and a.orders[1].qty == 7
    assert a.history[-1]["gp"] == -70
    a.place(EMPTY)
    final = a.arrive(START + DAY, Tape, lambda o, _: 6)
    assert final["realized"] == 108 and final["gp"] == 98 and final["marked"] == 80
    assert final["cash"] == 3618 and final["counts"]["occupied_hours"] == 24


def test_a_partial_sale_cannot_fund_a_purchase_or_pay_tax_twice():
    a = initial()
    a.arrive(NOON, Tape, lambda *_: 10)
    assert a.orders[1].ask == SALE and a.orders[1].at == NOON and a.cash == 2700
    a.place(None)
    a.arrive(LATE, Tape, lambda *_: 4)
    assert a.cash == 2700 and not a.pnl
    assert a.pending["capital"] == COINS - 4 * PRICE
    assert a.orders[1].at == NOON and a.orders[1].qty == 10
    a.place(None)
    a.arrive(NIGHT, Tape, lambda *_: 7)
    assert a.cash == 2700 + 7 * 108
    assert a.pnl[ITEM] == 126 and a.orders[1].qty == 3
    a.place(EMPTY)
    result = a.arrive(START + DAY, Tape, lambda *_: 3)
    assert result["gp"] == 180 and result["slots"] == 0 and result["counts"]["completed"] == 1


def test_completed_sale_releases_one_slot_and_only_collected_cash():
    a = initial()
    a.arrive(NOON, Tape, lambda *_: 10)
    a.place(None)
    a.arrive(LATE, Tape, lambda *_: 10)
    assert a.pending["free"] == 1 and a.cash == 3780
    a.place(place())
    assert a.orders[1].at == LATE
    a.arrive(NIGHT, Tape, lambda *_: 0)
    assert a.cash == 3780 and not a.orders
    assert a.cnt["extra_bids"] == 1 and a.cnt["extra_active"] == 2


def test_list_only_cannot_spend_collected_cash_until_evening():
    for policy, free in (("optional", 1), ("list", 0)):
        a = Wallet(COINS, policy, START - DAY, START + DAY)
        a.arrive(START - DAY, Tape, lambda *_: 0)
        a.place(EMPTY)
        a.arrive(NIGHT - DAY, Tape, lambda *_: 0)
        a.place(place())
        a.arrive(START, Tape, lambda *_: 10)
        a.place(EMPTY)
        a.arrive(NOON, Tape, lambda *_: 10)
        assert a.pending["free"] == free and a.cash == 3780
        a.place(place())
        assert len(a.orders) == free


def test_four_hour_reset_and_fraction_survive_a_peek():
    # A full first allowance at 10:05 opens again at 14:10. The intervening 14:05
    # volume cannot be counted. A lunch visit leaves the outstanding bid in place.
    rows = np.zeros(48 * 2 - 1, dtype=BAR)
    rows["low"] = PRICE
    rows["lv"][[0, 48, 49]] = [100, 200, 39]
    view = SimpleNamespace(
        market=SimpleNamespace(five=SimpleNamespace(bars=rows[:, None]), index={ITEM: 0}),
        slice=lambda start, stop: (
            slice(0, (stop - start) // 300 - 1),
            np.ones((stop - start) // 300 - 1, dtype=bool),
        ),
    )
    o = Order(ITEM, 1, PRICE, 10, 20, START)
    ex = Exchange(view, view)
    assert ex.units(o, NOON, execution.MAIN) == 10
    assert ex.units(o, LATE, execution.MAIN) == 13
    assert ex.units(o, LATE, execution.CROWDED) == 3
    with pytest.raises(ValueError):
        ex.units(o, NIGHT + HOUR, execution.MAIN)


def test_declining_cumulative_units_and_overlarge_orders_are_errors():
    a = initial()
    a.arrive(NOON, Tape, lambda *_: 6)
    a.place(None)
    with pytest.raises(ValueError):
        a.arrive(LATE, Tape, lambda *_: 5)
    b = Wallet(COINS, "twice", START, START + DAY)
    b.arrive(START, Tape, lambda *_: 0)
    with pytest.raises(ValueError):
        b.place(place(qty=11))


def test_paid_once_only_when_affordable_and_never_part_of_profit():
    for bought, expected in ((10, 100), (1, 0), (0, 0)):
        a = initial("twice", 16, True)
        result = None
        for step in range(1, 33):
            result = a.arrive(START + step * 12 * HOUR, Tape, lambda o, _: min(o.qty, bought))  # noqa: B023
            if result is None:
                a.place(EMPTY)
        assert result["withdrawn"] == expected
        assert result["gp"] == 18 * bought
        assert result["saved"] == 18 * bought - expected
        assert result["cash"] == result["saved"] + COINS
