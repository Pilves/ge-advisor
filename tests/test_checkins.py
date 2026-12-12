"""Small constructed charts for the manual visit planner."""

import pytest

from ge_advisor.engine import checkins as rules
from ge_advisor.engine import visit_rank as rank
from ge_advisor.engine import visit_sizes as sizes
from ge_advisor.engine.filters import TRADEABLE_BOND
from ge_advisor.engine.tax import unit_profit


def chart():
    return [rules.Bar(90, 90, 100, 110, 150)] * rules.HISTORY


def menus(item=9001, family=None):
    return rules.screen(item, family or item, 1000, False, chart(), 12, 12)


def test_quartile_uses_previous_clock_sales_and_integer_tax():
    offer = menus()[0]
    assert (offer.recipe, offer.bid, offer.ask, offer.limit_qty) == ("quartile", 90, 110, 180)
    assert len(offer.passages) == 14
    assert all(p.supply == 1200 and p.demand == 1800 and p.mark == 89 for p in offer.passages)
    ticket = rules.ticket(offer, 120)
    assert ticket.net == unit_profit(90, 110) == 18
    assert ticket.completed == ticket.bought == 14
    assert ticket.rule == pytest.approx(120 * 18 / 24)
    assert len(ticket.features) == len(rules.FEATURES)
    assert rules.ticket(offer, 180).rule == pytest.approx(ticket.rule)
    with pytest.raises(ValueError):
        rules.ticket(offer, 181)


def test_fractional_price_does_not_grant_an_unavailable_fill():
    b = chart()
    b[24:36] = [rules.Bar(90, 91, 100, 110, 150)] * 12
    path = rules.passage(b, 24, 12, 12, False, "quartile")
    assert path.bid == 90 and path.supply == 0
    b[36:48] = [rules.Bar(89, 89, 100, 109, 90000)] * 12
    assert not rules.passage(b, 24, 12, 12, False, "quartile").demand


def test_requote_cannot_use_its_own_later_demand_or_newer_chart():
    b = chart()
    original = rules.passage(b, 34, 4, 8, False, "middle")
    b[38:46] = [rules.Bar(64, 65, 800, 400, 20)] * 8
    changed = rules.passage(b, 34, 4, 8, False, "middle")
    assert changed.ask == original.ask
    assert changed.bid == original.bid
    assert changed.supply == original.supply
    assert changed.demand == 160 and changed.mark < original.mark
    b[46:] = [rules.EMPTY] * (len(b) - 46)
    assert rules.passage(b, 34, 4, 8, False, "middle") == changed


def test_safety_gates_dispersion_and_missing_hours():
    assert not rules.screen(TRADEABLE_BOND, TRADEABLE_BOND, 100, False, chart(), 4, 12)
    assert not rules.screen(2, 2, None, False, chart(), 4, 12)
    for count in (4, 24, 168):
        b = chart()
        b[-count:] = [rules.EMPTY] * count
        assert not rules.screen(2, 2, 100, False, b, 4, 12)
    b = chart()
    b[-6:] = [rules.Bar(500, 500, 500, 600, 500)] * 6
    assert not rules.screen(2, 2, 1000, False, b, 12, 12)
    with pytest.raises(ValueError):
        rules.screen(2, 2, 1000, True, b[:-1], 12, 12)


def test_after_tax_exit_floor_can_expire():
    assert rules.reprice(chart(), False, "middle", 130, 0, 1) == 132
    assert rules.reprice(chart(), False, "middle", 130, 1, 1) == 110
    assert rules.reprice(chart(), True, "middle", 130, 0, 1) == 130
    assert rules.reprice([], False, "middle", 130, 0, 1) is None


def test_funding_never_uses_occupied_slots_or_pending_cash():
    tickets = list(rank.tickets([*menus(101, -1), *menus(102, -1), *menus(103)], 24000))
    assert tickets and all(t.cost <= 6000 for t in tickets)
    ordered = rank.ranked(tickets, "rule")
    caps = {101: 999, 102: 999, 103: 999}
    assert not rank.fund(ordered, 0, 8, set(), caps)
    assert not rank.fund(ordered, 100000, 0, set(), caps)
    assert not rank.fund(ordered, 100000, 8, set(), {})
    assert not rank.fund(ordered, 100000, 8, {-1, 103}, caps)
    board = rank.fund(ordered, 9000, 8, set(), caps)
    assert len(board) == 2 and len({x.ticket.family for x in board}) == 2
    assert sum(x.ticket.cost for x in board) <= 9000
    assert all(x.ticket.item_id == 102 for x in rank.fund(ordered, 9000, 1, {103}, {102: 999}))


def model():
    return {
        "schema": rank.SCHEMA,
        "features": list(rules.FEATURES),
        "heads": {
            k: {"base": 0, "trees": [[[0, 12, 1, 2], [0.001], [0.003]] for _ in range(96)]}
            for k in rank.HEADS
        },
        "fit": {"cutoff": 20, "last_target": 19},
    }


def test_bad_weights_and_negative_rate_cannot_get_orders():
    data = model()
    rank.validate(data)
    offer = rules.ticket(menus()[0], 25)
    assert rank.estimate(offer, data).stock == pytest.approx(0.096)
    assert rank.ranked([offer], "agreement", data) == []
    for bad in (
        [[0, 0, 1, 0], [1]],
        [[0, float("inf"), 1, 2], [1], [2]],
        [[False]],
        [[0, 0, 1, 5], [2]],
    ):
        invalid = model()
        invalid["heads"]["upside"]["trees"][0] = bad
        with pytest.raises(ValueError):
            rank.validate(invalid)


def full_limit(item, family, limit=50):
    (market,) = rules.screen(item, family, limit, False, chart(), 12, 12, ("quartile",))
    return market


def test_long_bids_only_use_spare_cash_after_other_orders_are_funded():
    pool = [full_limit(101, -1), full_limit(102, -1), full_limit(103, 103)]
    capital = 100_000
    ranking = rank.ranked(rank.tickets(pool, capital), "rule")
    caps = sizes.capacities(pool, capital, 12 * rules.HOUR, "spare")
    limits = {o.item_id: o.limit for o in pool}

    def fund(cash, mode="spare", blocked=None):
        return sizes.allocate(ranking, cash, 8, blocked or set(), limits, caps, mode)

    for cash in range(0, 30_001, 191):
        ordinary = fund(cash, "single")
        expanded = fund(cash)
        assert [o.ticket for o in ordinary] == [o.ticket for o in expanded]
        assert sum(o.cost for o in expanded) <= cash
        assert all(o.qty <= 150 and o.cost <= capital // 4 for o in expanded)
        assert len({o.ticket.family for o in expanded}) == len(expanded)
    assert [(o.ticket.item_id, o.qty) for o in fund(90 * 170)] == [(101, 120), (103, 50)]
    assert [(o.ticket.item_id, o.qty) for o in fund(capital, blocked={-1})] == [(103, 150)]
    # Only an intact allowance may be extended. A partial allowance can still fund a small bid.
    limits[101] = 40
    limits[102] = 40
    assert all(o.qty <= 40 for o in fund(capital) if o.ticket.family == -1)
    assert [(o.ticket.item_id, o.qty) for o in fund(capital)] == [(103, 150), (101, 34)]


@pytest.mark.parametrize(
    "hours, expected", [(4, 50), (7, 50), (8, 100), (11, 100), (12, 150), (24, 150)]
)
def test_resets_bounded_by_exit_flow_and_clock(hours, expected):
    offer = full_limit(123, 123)
    key = 123, "quartile"

    def bound(capital=100_000, mode="spare"):
        return sizes.capacities((offer,), capital, hours * rules.HOUR, mode)[key][1]

    assert bound() == expected
    assert bound(28_800) == min(80, expected)
    assert bound(mode="guarded") == min(60, expected)
    assert bound(mode="single") == 50
    offer = full_limit(123, 123, limit=115)
    assert bound() == (115 if hours < 8 else 180)
    for bad in (-1, 0, True):
        with pytest.raises(ValueError):
            sizes.windows(bad)


def test_allocation_requires_a_valid_clock_and_a_whole_current_allowance():
    offer = full_limit(123, 123)
    for mode in sizes.MODES:
        caps = sizes.capacities([offer], 100_000, 12 * rules.HOUR, mode)
        ranking = rank.ranked(rank.tickets([offer], 100_000), "rule")
        for allowed in (0, 10, 49, 50):
            for cash in (0, 3070, 4499, 4500, 10_000, 19_999):
                orders = sizes.allocate(ranking, cash, 1, {}, {123: allowed}, caps, mode)
                assert len(orders) <= 1
                assert sum(o.cost for o in orders) <= cash
                if allowed < 50:
                    assert all(o.qty <= allowed for o in orders)
    with pytest.raises(ValueError):
        sizes.capacities([offer], 100_000, 3600, "unbounded")
