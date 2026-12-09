"""Flip now plan: top free slots by EP2, slot sizing with water-filling, the touch-curve
display, and the volume-flip list."""

import math
import random
from dataclasses import replace

import pytest
from test_engine_score import CTX, flat_item, make_item, recent_window

from ge_advisor.engine import score
from ge_advisor.engine.max_order import plan, session_qty_cap, volume_flips, water_fill
from ge_advisor.engine.model import Candidate, Context, Params

MAX = Params()


def offer(item_id, rank_ep, *, bid=1000, qty=100, limit=10_000, group=None, profit=100):
    numbers = {
        "rank_ep": rank_ep,
        "limit_remaining": limit,
        "E_buy": 1_000_000.0,
        "E_sell": 1_000_000.0,
        "touch_rate_buy": 5000.0,
        "touch_rate_sell": 5000.0,
    }
    return Candidate(
        item_id,
        str(item_id),
        True,
        (),
        (),
        bid=bid,
        ask=bid + profit + 3,
        unit_profit=profit,
        qty=qty,
        capital_tied=bid * qty,
        ep=rank_ep,
        numbers=numbers,
        buy_limit_group=group,
    )


def ctx_for(budget, slots):
    return Context(now=CTX.now, bankroll=budget, liquid=budget, slots=slots)


def picked(out):
    return [c.item_id for c in out if c.selected]


def test_top_free_slots_by_rank_with_one_offer_per_family_and_ties_to_lower_ids():
    cands = [
        offer(5, 900),
        offer(3, 900),
        offer(8, 1200, group=139),
        offer(9, 1100, group=139),
        offer(2, 50),
        offer(4, -1),
        replace(offer(6, 5000), passed=False, reasons=("x",)),
    ]
    out, meta = plan(cands, MAX, ctx_for(800_000, 3), 3)
    assert picked(out) == [8, 3, 5]
    assert [c.item_id for c in out] == [8, 9, 3, 5, 2, 4, 6]
    assert meta["plan_selected"] == 3 and meta["plan_slots"] == 3
    assert not picked(plan(cands, MAX, ctx_for(800_000, 0), 0)[0])


def test_rank_per_hold_hour_picks_the_offer_that_frees_its_slot_sooner():
    def per_hour(c, value):
        return replace(c, numbers={**c.numbers, "rank_per_hold_h": value})

    slow, quick = offer(1, 1000), offer(2, 600)
    # Without the field the larger session score wins the one free slot.
    assert picked(plan([slow, quick], MAX, ctx_for(800_000, 1), 1)[0]) == [1]
    # 1000 over 2 h of slot time against 600 over the 0.5 h floor.
    keyed = [per_hour(slow, 500.0), per_hour(quick, 1200.0)]
    out, meta = plan(keyed, MAX, ctx_for(800_000, 1), 1)
    assert picked(out) == [2] and [c.item_id for c in out] == [2, 1]
    # The pick is sized exactly as it would be on its own: the key moves no cash.
    alone, _ = plan([quick], MAX, ctx_for(800_000, 1), 1)
    assert (out[0].qty, out[0].capital_tied, out[0].ep) == (
        alone[0].qty,
        alone[0].capital_tied,
        alone[0].ep,
    )
    assert meta["plan_rank_ep"] == 600


def test_family_and_item_ids_cannot_collide():
    # Family 139 and the unrelated item 139 are different selection keys.
    cands = [offer(141, 100, group=139), offer(143, 90, group=139), offer(139, 80), offer(2, 70)]
    assert picked(plan(cands, MAX, ctx_for(800_000, 8), 8)[0]) == [141, 139, 2]


def test_limit_bound_offers_hand_their_cash_to_the_others():
    # 900k over 3 slots is 300k each. Item 1's limit (50 x 1000) frees 250k for the other two.
    cands = [offer(1, 300, limit=50), offer(2, 200), offer(3, 100, bid=7, limit=10**6)]
    out, meta = plan(cands, MAX, ctx_for(900_000, 3), 3)
    sized = {c.item_id: c for c in out}
    assert sized[1].qty == 50 and sized[1].numbers["quantity_bound"] == "buy limit"
    assert sized[2].qty == 425 and sized[2].numbers["quantity_bound"] == "plan cash"
    assert sized[3].qty == 425_000 // 7 and sized[3].numbers["quantity_bound"] == "plan cash"
    assert meta["plan_capital"] == sum(c.capital_tied for c in out) <= 900_000
    for c in out:
        n = c.numbers
        assert n["offer_qty"] == c.qty and n["capital_tied"] == c.capital_tied
        assert n["profit_if_filled"] == c.qty * c.unit_profit
        assert c.ep == n["ep"]


def test_empty_slots_keep_their_cash_and_unselected_offers_keep_slot_sizing():
    cands = [offer(1, 300), offer(2, 200), replace(offer(3, 100), passed=False, reasons=("x",))]
    out, meta = plan(cands, MAX, ctx_for(800_000, 8), 8)
    # Two offers get two 100k slots, not the whole 800k.
    assert [c.qty for c in out if c.selected] == [100, 100]
    assert meta["plan_capital"] == 200_000 and meta["plan_budget_used"] == pytest.approx(0.25)
    over, _ = plan([offer(i, 100 - i) for i in range(1, 5)], MAX, ctx_for(800_000, 2), 2)
    assert [c.qty for c in over] == [400, 400, 100, 100]
    assert [c.selected for c in over] == [True, True, False, False]


def test_final_order_still_expects_at_least_five_percent_to_sell():
    ctx = ctx_for(5_250_000, 3)
    quiet = make_item(window=recent_window(vol_mult=0.05), buy_limit=10_000, limit_used=0)
    liquid = replace(make_item(buy_limit=10_000, limit_used=0), item_id=2)
    limited = replace(make_item(buy_limit=2, limit_used=0), item_id=3)
    # Reproduce the original quiet-hour counterexample independently of the forecast blend.
    params = replace(MAX, trailing_flow_weight=1.0)
    initial = [score.evaluate(i, params, ctx) for i in (quiet, liquid, limited)]
    assert all(c.passed for c in initial)
    ranked, meta = score.rank_plan(initial, params, ctx, free_slots=3)
    slow, fast, small = sorted(ranked, key=lambda c: c.item_id)
    # The quiet order qualifies at 1,741 units. At 2,610 it still expects only 112 sales.
    assert slow.numbers["expected_sold_units"] == 112 and slow.qty == 2_240
    assert slow.numbers["quantity_bound"] == "expected session sales"
    assert fast.qty == (ctx.liquid - slow.capital_tied - small.capital_tied) // fast.bid
    assert fast.ep > initial[1].ep
    assert all(c.t_roundtrip_h == c.numbers["cycle_h"] for c in ranked)
    assert meta["plan_capital"] <= ctx.liquid


def test_water_filling_never_exceeds_cash_or_limits_and_leaves_no_usable_share():
    rng = random.Random(1118)
    for _ in range(2000):
        orders = [
            offer(i, 1, bid=rng.randint(1, 50_000), limit=rng.randint(1, 5000))
            for i in range(rng.randint(1, 8))
        ]
        pool = rng.randint(0, 20_000_000)
        qty = water_fill(orders, pool)
        spend = sum(q * o.bid for q, o in zip(qty, orders, strict=True))
        assert spend <= pool
        caps = [min(o.numbers["limit_remaining"], session_qty_cap(o)) for o in orders]
        capped = [q == cap for q, cap in zip(qty, caps, strict=True)]
        assert all(q <= o.numbers["limit_remaining"] for q, o in zip(qty, orders, strict=True))
        if not all(capped):
            # Every uncapped order holds an equal share, up to one unit of its own bid.
            share = min(
                (q + 1) * o.bid for q, o, c in zip(qty, orders, capped, strict=True) if not c
            )
            for q, o, c in zip(qty, orders, capped, strict=True):
                assert c or q * o.bid <= share


# --- shown fills (touch curve) ---------------------------------------------------------------


def test_ranking_and_shown_fills_ignore_the_calibrated_capture():
    items = [
        replace(
            make_item(window=recent_window(vol_mult=mult), buy_limit=limit, limit_used=0),
            item_id=i,
        )
        for i, (mult, limit) in enumerate(
            [(0.05, 10), (0.2, 50), (1, 150), (1, 250), (3, 800), (0.5, 120)], start=1
        )
    ]
    ctx = replace(CTX, liquid=20_000_000, bankroll=20_000_000)
    states = []
    for capture in (0.05, 0.2, 0.6):
        params = replace(MAX, capture=capture)
        cands = [score.evaluate(item, params, ctx) for item in items]
        assert all(c.passed for c in cands)
        ranked, meta = score.rank_plan(cands, params, ctx, free_slots=8)
        states.append(
            [
                (c.item_id, c.numbers["rank_ep"], c.ep, c.numbers["sell_time_h"], c.qty)
                for c in ranked
            ]
        )
        assert meta["plan_capital"] <= 20_000_000
    assert states[0] == states[1] == states[2]
    # Every one of these liquid items is expected to sell alpha (54.5%) of its order this
    # session; the lead number counts whole units.
    for c in ranked:
        assert c.numbers["expected_completed_qty"] == pytest.approx(0.545 * c.qty)
        assert c.ep == c.unit_profit * math.floor(0.545 * c.qty + 1e-9)


# --- volume flips (G6) ------------------------------------------------------------------------


def screened(params, ctx, items):
    cands = [score.evaluate(item, params, ctx) for item in items]
    return score.rank_plan(cands, params, ctx, free_slots=ctx.slots)[0]


def test_volume_flips_need_turnover_on_both_sides_and_buy_the_whole_limit_or_cash():
    ctx = replace(CTX, liquid=20_000_000, bankroll=20_000_000, slots=8)
    # Recent volume: 12,000/h instant-sells and 9,000/h instant-buys per vol_mult.
    items = [
        replace(make_item(buy_limit=3000, limit_used=0), item_id=1),  # 3,000 x 3 <= 9,000
        replace(make_item(buy_limit=3001, limit_used=0), item_id=2),  # sell side too thin
        replace(
            make_item(window=recent_window(vol_mult=1000), buy_limit=10**9, limit_used=0),
            item_id=3,
        ),  # cash binds: 20M // 1,003
    ]
    rows = volume_flips(screened(MAX, ctx, items), MAX, ctx)
    assert [r["item_id"] for r in rows] == [3, 1]
    whole, limited = rows
    assert whole["max_buy"] == 20_000_000 // 1005 and whole["quantity_bound"] == "cash"
    assert limited["max_buy"] == 3000 and limited["quantity_bound"] == "buy limit"
    for r in rows:
        assert r["cost"] == r["max_buy"] * r["bid"] <= 20_000_000
        assert r["quick_profit"] == r["max_buy"] * r["unit_profit"]
        assert r["roi"] == pytest.approx(r["unit_profit"] / r["bid"])
        assert r["cycle_h"] == pytest.approx(r["buy_time_h"] + 5 / 60 + r["sell_time_h"])
        assert isinstance(r["ep"], int) and r["buy_limit"] >= r["limit_remaining"]


def test_volume_flips_need_a_unit_floor_on_the_thinner_side_whatever_the_order_size():
    ctx = replace(CTX, liquid=20_000_000, bankroll=20_000_000, slots=8)
    # 120 instant-sells and 90 instant-buys per hour: a 5-unit order passes the 3x turnover rule.
    item = replace(
        make_item(window=recent_window(vol_mult=0.01), buy_limit=5, limit_used=0), item_id=1
    )
    cands = screened(MAX, ctx, [item])
    assert cands[0].numbers["hourly_buy_vol"] >= 3 * 5 and cands[0].numbers["hourly_sell_vol"] >= 15
    assert volume_flips(cands, MAX, ctx) == []  # default floor: 1,000 units/h
    thinner = min(cands[0].numbers["hourly_buy_vol"], cands[0].numbers["hourly_sell_vol"])
    (row,) = volume_flips(cands, replace(MAX, volume_flip_min_units_h=thinner), ctx)
    assert row["max_buy"] == 5
    assert volume_flips(cands, replace(MAX, volume_flip_min_units_h=thinner + 1), ctx) == []


def test_volume_flips_hide_rows_under_their_own_floor_not_the_plan_floor():
    ctx = replace(CTX, liquid=20_000_000, bankroll=20_000_000, slots=8)
    item = replace(make_item(buy_limit=150, limit_used=0), item_id=1)
    floor = replace(MAX, min_margin_fraction=0.08)  # 7.1% margin fails the plan's floor
    cands = screened(floor, ctx, [item])
    assert not cands[0].passed and not cands[0].selected
    (row,) = volume_flips(cands, floor, ctx)
    assert not row["in_plan"] and not any("thin margin" in f for f in row["flags"])
    (row,) = volume_flips(screened(MAX, ctx, [item]), MAX, ctx)
    assert row["in_plan"]
    # Above its own floor the row is hidden, not flagged.
    assert volume_flips(cands, replace(floor, volume_flip_min_margin=0.08), ctx) == []
    # Every other filter still applies: a held item is not a volume flip.
    held = screened(MAX, ctx, [replace(item, held_inventory=True)])
    assert volume_flips(held, MAX, ctx) == []


@pytest.mark.parametrize(("high", "shown"), [(1031.0, True), (1030.0, False)])
def test_volume_flip_floor_is_one_percent_after_tax(high, shown):
    # Bid 1000, ask high - 1: 10 gp after tax is exactly 1%, 9 gp is under it.
    ctx = replace(CTX, liquid=20_000_000, bankroll=20_000_000, slots=8)
    item = flat_item(999.0, high, buy_limit=3000, limit_used=0)
    cands = screened(replace(MAX, min_margin_fraction=0), ctx, [item])
    assert MAX.volume_flip_min_margin == 0.01 and cands[0].bid == 1000
    rows = volume_flips(cands, MAX, ctx)
    assert (len(rows) == 1) is shown
    if shown:
        (row,) = rows
        assert row["unit_profit"] == 10 and row["max_buy"] == 3000
        assert row["session_profit"] == row["ep"] == 10 * row["max_buy"] * 545 // 1000


def test_volume_flips_order_by_quick_profit_and_keep_ten():
    ctx = replace(CTX, liquid=10**12, bankroll=10**12, slots=8)
    items = [replace(make_item(buy_limit=100 + i, limit_used=0), item_id=i + 1) for i in range(12)]
    rows = volume_flips(screened(MAX, ctx, items), MAX, ctx)
    assert len(rows) == 10
    assert [r["item_id"] for r in rows] == list(range(12, 2, -1))
    assert rows == sorted(rows, key=lambda r: -r["quick_profit"])
