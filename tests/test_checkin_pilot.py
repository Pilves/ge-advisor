"""Exact observation clocks and the first-ten check on simulated positions."""

from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml.checkin_lunch.wallet import Order  # noqa: E402
from ml.checkin_pilot.measurement import GAP, Tracker  # noqa: E402
from ml.checkin_pilot.replay import GRID  # noqa: E402

T = GAP * 100


def offers(t, lo=1, count=5, qty=10):
    orders = {f: Order(4150 + f, f, 4, 50, qty, t) for f in range(lo, lo + count)}
    menu = {
        x.item: SimpleNamespace(family=x.family, bid=4, ask=5, exempt=False)
        for x in orders.values()
    }
    return orders, menu


def initial(reverse=False):
    a = Tracker(reverse)
    orders, menu = offers(T)
    a.observe(T, {}, {})
    a.place(T, orders, menu)
    return a, orders


def measure(sold):
    a, one = initial()
    two, menu = offers(T + GAP, 6)
    a.observe(T + GAP, one, dict.fromkeys(one, 10))
    a.place(T + GAP, two, menu)
    assert a.when is None and not a.switch
    sales = {f: o.listed(T + GAP, 5, 10, 0) for f, o in one.items()}
    a.observe(T + 2 * GAP, sales | two, dict.fromkeys(one, 0) | dict.fromkeys(two, 10))
    assert a.when is None and not a.switch and a.report()["count"] == 5
    later = {f: o.listed(T + 2 * GAP, 5, 10, 0) for f, o in two.items()}
    a.observe(T + 3 * GAP, later, {6: 10, 7: min(sold - 10, 10), 8: max(0, sold - 20), 9: 0, 10: 0})
    return a


@pytest.mark.parametrize("s,expected", [(19, True), (20, False), (21, False)])
def test_exact_one_in_five_guard_and_late_credit(s, expected):
    a = measure(s)
    assert a.switch is expected
    assert a.when == T + 3 * GAP
    assert a.report()["requested"] == 100
    assert a.report()["profit"] == s
    a.observe(T + 4 * GAP, {}, {})
    assert a.switch is expected and a.report()["sold"] == s


def test_a_failed_purchase_is_not_replaced_by_a_different_bid_in_the_same_family():
    a, one = initial()
    a.observe(T + GAP, one, dict.fromkeys(one, 0))
    next_orders, menu = offers(T + GAP)
    a.place(T + GAP, next_orders, menu)
    a.observe(T + 2 * GAP, next_orders, dict.fromkeys(one, 10))
    assert a.report()["count"] == 5 and a.report()["sold"] == 0
    assert not a.switch
    a.observe(
        T + 3 * GAP,
        {f: o.listed(T + 2 * GAP, 5, 10, 0) for f, o in next_orders.items()},
        dict.fromkeys(one, 3),
    )
    assert a.report()["sold"] == 15 and a.switch


def test_filters_one_gp_and_counts_only_first_ten_in_order():
    for rev, kept in ((False, [11, 12, 13, 14, 15]), (True, [16, 15, 14, 13, 12])):
        a, one = initial(rev)
        a.observe(T + GAP, one, dict.fromkeys(one, 0))
        second, menu = offers(T + GAP, 10, 7)
        menu[4160].ask = 6
        a.place(T + GAP, second, menu)
        assert [o.family for o in a.entries[5:]] == kept


def test_weights_by_requested_amount_and_real_sale_loss():
    a, one = initial()
    a.observe(T + GAP, one, dict.fromkeys(one, 10))
    two, menu = offers(T + GAP, 10, qty=100)
    a.place(T + GAP, two, menu)
    first = {f: o.listed(T + GAP, 3, 10, 0) for f, o in one.items()}
    a.observe(T + 2 * GAP, first | two, dict.fromkeys(one, 10) | dict.fromkeys(two, 0))
    a.observe(T + 3 * GAP, {}, {})
    assert a.report()["profit"] == -50 and a.report()["sold"] == 50
    assert a.report()["requested"] == 550 and a.switch


def test_missing_clock_and_link_are_rejected():
    a, one = initial()
    with pytest.raises(ValueError):
        a.observe(T + 2 * GAP, one, dict.fromkeys(one, 1))
    with pytest.raises(ValueError):
        a.observe(T + GAP, {}, {})


def test_all_distinct_scenarios():
    cases = [x for values in GRID.values() for x in values]
    assert len(set(cases)) == len(cases) == 24
    assert len([x for x in cases if x.side(True) != x.side(False)]) == 8
