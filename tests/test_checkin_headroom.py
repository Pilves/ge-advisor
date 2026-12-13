"""Small instances solve independently of archived market panels."""

from itertools import product
from random import Random

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("scipy.optimize")

from ml.checkin_headroom.curves import GAP, Curve, Lot
from ml.checkin_headroom.packing import DENOMINATOR, Program, formulate, jobs, prefixes
from ml.checkin_headroom.solve import optimize, schedule


def item(at, i, bid, sales, family=None):
    return Curve(
        at * GAP,
        i,
        family or i,
        bid,
        sum(q for _, q, _ in sales),
        tuple(Lot(end * GAP, qty, margin) for end, qty, margin in sales),
    )


def test_held_stock_has_no_speculative_upside():
    c = item(1, 2, 20, [(3, 2, -1), (6, 3, 7)])
    assert c.value(99, 4 * GAP, lambda t, i: 777) == (-2, 3)
    assert c.value(4, 4 * GAP, lambda t, i: 12) == (-18, 3)
    assert c.value(4, 6 * GAP, None) == (12, 5)
    assert c.value(2, 7 * GAP, None) == (-2, 2)


def test_partial_last_sale_clipped_to_available_quarter():
    c = item(0, 2, 20, [(2, 2, -1), (5, 5, 4)])
    options = list(prefixes(c, 5 * GAP, 320))
    assert [(o.profit, o.qty, o.end) for o in options] == [(6, 4, 5 * GAP)]
    assert [s.margin for s in options[0].sales] == [-1, 4]
    assert not list(prefixes(c, 4 * GAP, 1500))


def test_later_positive_increment_can_still_be_dominated():
    c = item(0, 2, 20, [(2, 1, 7), (3, 2, -3), (4, 1, 2), (5, 1, 4), (7, 1, 2)])
    assert [(o.profit, o.qty) for o in prefixes(c, 8 * GAP, 1000)] == [(7, 1), (9, 6)]


def test_certificate_charges_all_positive_residuals_and_avoids_overflow():
    unit = 10**30
    p = Program([], {}, [unit, 7, -4], [2], [1], [[(0, 1), (1, 3)]])
    assert p.certificate([DENOMINATOR]) == unit + 5
    assert p.certificate([0]) == unit + 7
    assert p.certificate([DENOMINATOR * unit]) == unit * 2
    for invalid in ([], [-DENOMINATOR], [1.0], [False]):
        with pytest.raises(ValueError):
            p.certificate(invalid)


def test_realized_gains_can_only_fund_new_orders_after_collection():
    a = item(0, 1, 4, [(2, 2, 8)])
    b = item(1, 2, 12, [(3, 1, 22)])
    c = item(2, 3, 12, [(4, 1, 8)])
    p = {0: {1: a}, GAP: {2: b}, GAP * 2: {3: c}, GAP * 3: {}}
    rows, caps = jobs(p, 0, GAP * 4, 32)
    assert list(caps.values()) == [32, 32, 48, 48]
    assert [z.curve.item for z in rows] == [1, 3]
    detailed = optimize(formulate(p, 0, 4 * GAP, 32))
    assert detailed["planned"] == detailed["upper"] == 24


def test_eight_distinct_families_cash_and_shared_limits():
    a = {i: item(0, i, 4, [(2, 1, 10 + i)], 1 if i == 10 else i) for i in range(1, 11)}
    p = {0: a, GAP: {}}
    model = formulate(p, 0, 2 * GAP, 100)
    z = optimize(model)
    assert z["upper"] == z["planned"] == sum(range(13, 21))
    with pytest.raises(ValueError):
        schedule(model, [0, 9])
    z = optimize(formulate(p, 0, 2 * GAP, 16))
    assert z["upper"] == z["planned"] == sum(range(17, 21))


def test_no_eligible_sales():
    p = {0: {1: item(0, 1, 2, [(2, 10, -7)])}, GAP: {}}
    z = optimize(formulate(p, 0, 2 * GAP, 100))
    assert z["upper"] == z["planned"] == 0


def brute(panels, seed):
    """Enumerate all quantities including those between sale endpoints."""

    def walk(t, holdings, cash):
        outstanding = []
        for c, q in holdings:
            for lot in c.sales:
                if lot.end == t:
                    sold = min(lot.qty, q)
                    q -= sold
                    cash += sold * (lot.margin + c.bid)
            if q:
                outstanding.append((c, q))
        capital = cash + sum(o.bid * q for o, q in outstanding)
        if t not in panels:
            return capital - seed
        best = -seed
        candidates = list(panels[t].values())
        for sizes in product(
            *(range(1 + min(c.capacity, (capital // 4) // c.bid)) for c in candidates)
        ):
            new = [(c, n) for c, n in zip(candidates, sizes, strict=True) if n]
            cost = sum(c.bid * q for c, q in new)
            all_orders = outstanding + new
            if (
                cost <= cash
                and len(all_orders) <= 8
                and len({c.family for c, q in all_orders}) == len(all_orders)
            ):
                best = max(best, walk(t + GAP, all_orders, cash - cost))
        return best

    return walk(0, [], seed)


@pytest.mark.parametrize("replicate", range(16))
def test_certificate_sandwiches_brute_force(replicate):
    rng = Random(replicate)
    cap = rng.randint(35, 100)
    panels = {t * GAP: {} for t in range(5)}
    for t in range(4):
        for i in range(2):
            events = [(j, 1, rng.randint(-2, 8)) for j in range(t + 2, 6) if rng.random() < 0.78]
            c = item(t, i + 1, rng.randint(3, 14), events, rng.randint(1, 3))
            panels[t * GAP][c.item] = c
    best = brute(panels, cap)
    program = formulate(panels, 0, 5 * GAP, cap)
    z = optimize(program)
    assert 0 <= z["planned"] <= best <= z["upper"]
    dual = dict(z["multipliers"])
    assert z["upper"] == program.certificate([dual.get(i, 0) for i in range(z["rows"])])


def test_slot_price_dual_matches_every_tiny_schedule():
    from ml.checkin_headroom.resources import bound

    rng = Random(81)
    for _ in range(50):
        jobs = []
        pairs = {}
        for _trial in range(8):
            start = rng.randint(0, 3)
            end = rng.randint(start + 2, 6)
            value = rng.randint(1, 1000)
            jobs.append((start, end, value))
            pairs.setdefault((start, end), []).append(value)
        slots = rng.randint(1, 3)
        best = 0
        for choices in product((False, True), repeat=len(jobs)):
            chosen = [job for job, keep in zip(jobs, choices, strict=True) if keep]
            if all(sum(s <= t < e for s, e, w in chosen) <= slots for t in range(6)):
                best = max(best, sum(w for s, e, w in chosen))
        assert bound(pairs, 6, slots) == best


def test_partial_trial_cannot_activate_auto_or_lose_pending_entries():
    from types import SimpleNamespace

    from ml.checkin_headroom.audit import short_trial

    raw = SimpleNamespace(menu=lambda t: {77: (77, 1000, 3, 4, 1000, 10000)})
    obs = dict(
        at=None,
        step_down=False,
        count=0,
        requested=0,
        bought=0,
        sold=0,
        profit=0,
        entries=[
            dict(at=0, bid=3, family=77, item=77, requested=50, bought=7, sold=None, ask=None)
        ],
    )
    row = dict(
        result=dict(observed=obs, last_fills=[[77, 7]]),
        orders=[dict(orders=[[77, 77, 3, 1000, 50, 0, None, 0]])],
    )
    assert short_trial(raw, row)["result"]["observed"] is None
    assert row["result"]["observed"] is obs
    obs["step_down"] = True
    with pytest.raises(ValueError):
        short_trial(raw, row)


def test_one_gp_clocks_remain_empty_without_qualifying_orders():
    from types import SimpleNamespace

    from ml.checkin_headroom.audit import short_trial

    raw = SimpleNamespace(menu=lambda t: {77: (77, 1000, 3, 5, 1000, 10000)})
    obs = dict(
        at=None, step_down=False, count=0, requested=0, bought=0, sold=0, profit=0, entries=[]
    )
    row = dict(
        result=dict(observed=obs, last_fills=[[77, 7]]),
        orders=[dict(orders=[[77, 77, 3, 1000, 50, 0, None, 0]])],
    )
    assert short_trial(raw, row)["result"]["observed"] is None
    obs["count"] = 1
    with pytest.raises(ValueError):
        short_trial(raw, row)


def test_future_reordering_estimates_extended_size_only_at_full_limit():
    from types import SimpleNamespace

    from ml.checkin_headroom.picker import value

    c = item(1, 2, 20, [(3, 10, 2), (4, 5, 4)])
    x = SimpleNamespace(item_id=2, bid=20, net=3, qty=10)
    assert value("ticket", x, c, 2000, 10, 4 * GAP, None) == 10
    assert value("extended", x, c, 2000, 10, 4 * GAP, None) == 40 / 3
    assert value("extended", x, c, 2000, 11, 4 * GAP, None) == 10
    assert value("first", x, c, 2000, 10, 4 * GAP, lambda t, i: 18) == 5
    assert value("buy", x, c, 2000, 10, 4 * GAP, None) == 45
