"""Restricted budgets include occupied sale slots and incomplete fill tests."""

from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml.checkin_slots import audit, replay


def bid(i, t, qty=100):
    return [i, i, 4, 100, qty, t, None, 0]


def test_sale_reserves_space_first():
    pending = dict(free=6, capital=1000, spendable=500)
    replay.reserve(pending, 3)
    assert pending == dict(free=1, capital=1000, spendable=500)
    sale = [1, 1, 4, 100, 100, 0, 5, 0]
    tick = dict(orders=[sale, bid(2, 0)], bids=1, free=1, hidden=0)
    assert audit.capacity(tick, 2)["free"] == 7
    assert tick["free"] == 1
    with pytest.raises(ValueError):
        audit.capacity(tick, 1)
    with pytest.raises(ValueError):
        audit.capacity(dict(tick, free=2), 2)


@pytest.mark.parametrize("slots", [True, -1, 0, 9, 1.0, 1])
def test_cannot_displace_existing_inventory(slots):
    state = {"free": 6}
    with pytest.raises(ValueError):
        replay.reserve(state, slots)
    assert state == {"free": 6}


def test_zero_new_slots_is_valid():
    state = {"free": 3}
    replay.reserve(state, 5)
    assert state["free"] == 0
    with pytest.raises(ValueError):
        replay.reserve({"free": 9}, 8)


def test_unobserved_sale_stays_pending():
    raw = SimpleNamespace(menu=lambda t: {1: (1, 100, 4, 5)})
    tick = dict(orders=[bid(1, 0)], fills=[])
    r = audit.observe(raw, [tick], [[1, 93]])
    assert r["count"] == r["sold"] == r["requested"] == 0 and not r["step_down"]
    assert r["entries"][0]["bought"] == 93
    assert r["entries"][0]["sold"] is None


@pytest.mark.parametrize("last,triggers", [(19, True), (20, False)])
def test_trial_flips_only_after_the_tenth_sale_and_strictly_below_20_percent(last, triggers):
    raw = SimpleNamespace(menu=lambda t: {1: (1, 100, 4, 5)})
    ticks = []
    prev = []
    for j in range(10):
        t = j * 86400
        ticks.append(dict(orders=[bid(1, t)], fills=prev))
        sale = [1, 1, 4, 100, 50, t + 43200, 5, 0]
        ticks.append(dict(orders=[sale], fills=[[1, 50]]))
        prev = [[1, 20]]
    early = audit.observe(raw, ticks[:-1], [[1, 50]])
    assert early["count"] == 9 and early["at"] is None and not early["step_down"]
    result = audit.observe(raw, ticks, [[1, last]])
    assert result["count"] == 10 and result["at"] == 10 * 86400
    assert result["step_down"] is triggers
    assert result["requested"] == 1000 and result["sold"] == 180 + last == result["profit"]


def test_expand_the_selected_bids_after_reserving_the_other_slots():
    menu = {i: (i, 100, 4, 5, 100, 3000) for i in (1, 2)}
    ranking = [
        SimpleNamespace(score=5, ticket=SimpleNamespace(family=i, item_id=i, bid=4, ask=5, qty=100))
        for i in (1, 2)
    ]
    visit = dict(free=2, cash=1200, capital=4800, orders=[bid(1, 0, 200), bid(2, 0)])
    audit.choices(visit, False, ranking, menu)
    audit.choices(dict(visit, free=1, orders=[bid(1, 0, 300)]), False, ranking, menu)
    with pytest.raises(ValueError):
        audit.choices(dict(visit, free=1, orders=[bid(1, 0, 200)]), False, ranking, menu)
    with pytest.raises(ValueError):
        audit.choices(visit, True, ranking, menu)
