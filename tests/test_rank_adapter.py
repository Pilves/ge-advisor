"""Only passing items participate in session or overnight ranking."""

from dataclasses import replace

import pytest
from test_max_order_plan import ctx_for, offer

from ge_advisor.engine import max_order, overnight_rule, score
from ge_advisor.engine.model import Params

PLANS = [
    (max_order.plan, (1,)),
    (overnight_rule.plan, (1,)),
    (score.rank_plan, ()),
    (score.rank_plan, (1, "session")),
    (score.rank_plan, (1, "overnight")),
]


def failed(item_id):
    return replace(
        offer(item_id, 10_000),
        passed=False,
        selected=True,
        reasons=("unavailable",),
        numbers={"baseline_age_h": float("inf")},
    )


@pytest.mark.parametrize(("plan", "args"), PLANS)
def test_failed_items_keep_original_identity_order_and_flags_even_with_a_passing_id(plan, args):
    p, ctx = Params(slots=1), ctx_for(1_000_000, 1)
    rows = (offer(8, 100), failed(7), offer(3, 100), failed(3), failed(1), offer(5, 100))
    ranked, meta = plan(rows, p, ctx, *args)
    assert [c.item_id for c in ranked] == [3, 5, 8, 7, 3, 1]
    assert [c.selected for c in ranked[:3]] == [True, False, False]
    assert all(c is rows[i] for c, i in zip(ranked[3:], (1, 3, 4), strict=True))
    assert meta["plan_selected"] == 1
    assert meta["plan_capital"] == ranked[0].capital_tied
    assert rows[2].selected is False
    assert rows[2].qty == 100
    assert rows[3].numbers == {"baseline_age_h": float("inf")}


@pytest.mark.parametrize(("plan", "args"), PLANS)
def test_empty_and_all_failed_inputs_still_have_complete_plan_metadata(plan, args):
    p, ctx = Params(slots=1), ctx_for(1_000_000, 1)
    empty, metadata = plan([], p, ctx, *args)
    assert empty == []
    assert metadata["plan_selected"] == metadata["plan_capital"] == 0
    assert metadata["plan_slots"] == 1
    rows = [failed(4), failed(1), failed(4)]
    out, meta = plan(rows, p, ctx, *args)
    assert meta == metadata
    assert all(a is b for a, b in zip(rows, out, strict=True))
