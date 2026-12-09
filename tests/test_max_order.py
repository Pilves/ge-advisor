"""Flip now offers: slot-sized and scored by EP2, expected profit net of unsold stock."""

from dataclasses import replace

import pytest
from test_engine_score import CTX, NOW, flat_item, make_item, recent_window

from ge_advisor.engine import max_order, score
from ge_advisor.engine.max_order import handoff, leg_time_h
from ge_advisor.engine.model import Params
from ge_advisor.engine.tax import net_proceeds

# The hand-worked fills below are the trailing hour's (the flow blend has its own tests).
MAX = Params(trailing_flow_weight=1.0)


def test_bond_conversion_cost_cannot_be_ignored():
    session = score.evaluate(replace(make_item(), item_id=13190), MAX, CTX)
    assert session.reasons == ("bond resale conversion cost is not modeled",)


def test_slot_sized_offer_is_scored_with_unsold_stock_resting():
    params = replace(MAX, kappa=0.1)
    c = score.evaluate(make_item(), params, CTX)
    n = c.numbers
    assert c.passed and (c.bid, c.ask, c.unit_profit) == (1005, 1097, 71)
    # 14M over 8 slots is 1.75M a slot; the remaining limit of 150 binds first.
    assert n["cash_per_slot"] == 1_750_000 and n["cash_qty_cap"] == 1741
    assert c.qty == n["offer_qty"] == n["q_slot"] == 150 and n["quantity_bound"] == "buy limit"
    assert c.capital_tied == 150_750 and n["profit_if_filled"] == 150 * 71
    # Crossing volumes 7,200 / 3,000 per hour, time-of-day ratio 2, 11 of 24 buckets per leg.
    assert (n["xvol_buy"], n["xvol_sell"], n["tod_ratio"]) == (7200, 3000, 2.0)
    assert n["buy_phase"] == n["sell_phase"] == 11 / 24
    assert n["E_buy_rank"] == pytest.approx(660) and n["E_sell_rank"] == pytest.approx(275)
    # B = min(150, 0.765 x 660) = 150; C = 0.545 x min(150, 275) = 81.75; unsold units cost
    # nothing, so the score is 71 x 81.75 (R2's dump charge would have taken 33.4 x 68.25).
    assert n["rank_ep"] == pytest.approx(71 * 81.75)
    assert "unsold_loss_per_unit" not in n
    # Shown at the touch curve: half of 6,000 / 4,500 units an hour over 11/24 of 2 h each way.
    assert n["E_buy"] == pytest.approx(5500) and n["E_sell"] == pytest.approx(4125)
    assert n["capture"] == 0.5 and n["expected_bought_qty"] == 150
    assert n["expected_completed_qty"] == n["credited_qty"] == pytest.approx(0.545 * 150)
    # The lead number: 81 whole units sold x 71 gp, integer gp; kappa plays no part.
    assert n["expected_sold_units"] == 81 and n["session_profit"] == 71 * 81 == 5751
    assert c.ep == n["ep"] == 5751 and isinstance(c.ep, int)
    assert n["expected_unsold_cost"] == pytest.approx((150 - 0.545 * 150) * 1005)
    assert n["penalty"] == n["plan_min_ep"] == 0
    assert "exit_qty_cap" not in n and "exit_loss_budget" not in n
    ranked, meta = score.rank_plan([c], params, CTX)
    assert ranked[0].selected and meta["plan_min_ep"] == 0  # no bankroll floor


@pytest.mark.parametrize(
    ("cash", "slots", "qty", "binding"),
    [(100_500, 1, 100, "cash"), (804_000, 8, 100, "cash"), (1_000_000, 1, 150, "buy limit")],
)
def test_one_slot_share_of_cash_and_the_remaining_limit_cap_the_offer(cash, slots, qty, binding):
    ctx = replace(CTX, liquid=cash, slots=slots)
    c = score.evaluate(make_item(buy_limit=150, limit_used=0), MAX, ctx)
    assert c.passed and c.qty == c.numbers["offer_qty"] == qty
    assert c.numbers["quantity_bound"] == binding
    assert c.capital_tied == c.bid * qty <= cash // slots


@pytest.mark.parametrize(
    ("cash", "used", "reason"),
    [
        (8 * 1002, 0, "one unit costs more than one slot's share of cash"),
        (14_000_000, 250, "buy limit used up for this window"),
    ],
)
def test_capacity_rejections_keep_their_reason_and_no_forecast(cash, used, reason):
    c = score.evaluate(make_item(limit_used=used), MAX, replace(CTX, liquid=cash))
    assert c.reasons == (reason,) and c.qty == 0
    assert c.numbers["offer_qty"] == 0 and "expected_completed_qty" not in c.numbers


@pytest.mark.parametrize("field", ["active_buy", "held_inventory"])
def test_current_exposure_still_blocks(field):
    assert not score.evaluate(replace(make_item(), **{field: True}), MAX, CTX).passed


def test_unknown_limit_missing_history_and_stale_exit_evidence_still_reject():
    unknown = score.evaluate(make_item(buy_limit=None), MAX, CTX)
    assert unknown.reasons == ("buy limit unknown; cannot size a maximum order",)
    missing = score.evaluate(make_item(base=[]), MAX, CTX)
    assert not missing.passed
    item = make_item()
    recent = [
        replace(b, avg_high=None, high_vol=0) if b.ts >= NOW - 900 else b for b in item.recent
    ]
    assert not score.evaluate(replace(item, recent=recent), MAX, CTX).passed


def test_price_anomaly_is_hard_but_volume_and_spread_spikes_are_flags():
    spikes = replace(MAX, vol_spike_max=0.01, spread_spike_max=0.01)
    c = score.evaluate(make_item(), spikes, CTX)
    assert c.passed and sum(f.startswith(("volume spike", "spread spike")) for f in c.flags) == 2
    far = score.evaluate(make_item(), replace(MAX, z_max=0.001), CTX)
    assert not far.passed and far.reasons[0].startswith("price anomaly")


def test_thin_margins_fail_the_floor_and_unsold_stock_costs_nothing_in_the_score():
    # 71 gp on a 1,005 gp bid is 7.1%.
    assert score.evaluate(make_item(), replace(MAX, min_margin_fraction=0.07), CTX).passed
    thin = score.evaluate(make_item(), replace(MAX, min_margin_fraction=0.08), CTX)
    assert thin.reasons == ("margin below 8.0% of the buy price (7.1%)",)
    assert thin.numbers["volume_flip_ok"] == 1
    # Scarce sells shrink expected sales but leave no dump charge, so the slow item still scores
    # (EP2's old charge made it negative): 6 crossing units an hour, E_sell 0.1 x 6 x 2 x 11/24.
    # What stops it is the expected-sales floor: 2 of 150 is under 5%.
    rare = make_item()
    rare = replace(rare, recent=[replace(b, high_vol=1) for b in rare.recent])
    slow = score.evaluate(rare, MAX, CTX)
    assert slow.numbers["rank_ep"] == pytest.approx(71 * 0.545 * 0.55)
    assert slow.reasons == ("too little expected to sell this session (2 of 150)",)


@pytest.mark.parametrize(
    ("high", "margin", "passes"), [(1031.0, "1.0%", True), (1030.0, "0.9%", False)]
)
def test_default_margin_floor_is_one_percent_of_the_bid(high, margin, passes):
    # Flat at 999 / high: bid 1000, ask high - 1; 1030 - 20 tax - 1000 = 10 gp is exactly 1%.
    c = score.evaluate(flat_item(999.0, high), MAX, CTX)
    assert MAX.min_margin_fraction == 0.01 and c.bid == 1000
    assert c.passed is passes
    if not passes:
        assert c.reasons == (f"margin below 1.0% of the buy price ({margin})",)


@pytest.mark.parametrize("now", [0, 1, 299, 300, 301])
@pytest.mark.parametrize("reaction", [0, 1, 5, 6, 30])
@pytest.mark.parametrize("horizon", [0.5, 1, 2, 3])
def test_handoff_splits_whole_buckets(now, reaction, horizon):
    s = handoff(now, horizon, reaction, "UTC")
    end = now + round(horizon * 3600)
    if s is None:
        # Fewer than one whole bucket for each leg around the reaction gap.
        assert horizon * 60 - 5 < reaction + 10
        return
    assert s["sell_end_at"] == end and s["buy_end_at"] % 300 == 0
    assert s["sell_start_at"] == s["buy_end_at"] + reaction * 60
    assert abs(s["buy_phase"] - s["sell_phase"]) <= 1 / (12 * horizon) + 1e-9


def test_two_hour_handoff_matches_the_study_protocol():
    s = handoff(0, 2.0, 5, "UTC")
    # Live from 5 minutes, buy 11 buckets, one reaction bucket, sell 11 buckets.
    assert (s["buy_end_at"], s["sell_start_at"], s["sell_end_at"]) == (3600, 3900, 7200)
    assert s["buy_phase"] == s["sell_phase"] == 11 / 24
    assert handoff(0, 0.25, 15, "UTC") is None


def test_fill_times_follow_the_touch_curve_at_beta_pace():
    assert leg_time_h(100, 1000) == pytest.approx(0.1)
    assert leg_time_h(0, 1000) == 0 and leg_time_h(1, 0) == float("inf")
    c = score.evaluate(make_item(), MAX, CTX)
    n = c.numbers
    # Half of 12,000 instant-sells and 9,000 instant-buys an hour, ratio 2 over 2 h.
    assert (n["touch_rate_buy"], n["touch_rate_sell"]) == (6000, 4500)
    assert n["buy_time_h"] == pytest.approx(150 / (0.765 * 6000))
    assert n["sell_time_h"] == pytest.approx(150 / (0.765 * 4500))
    assert n["cycle_h"] == pytest.approx(n["buy_time_h"] + 5 / 60 + n["sell_time_h"])


def test_quote_follows_the_freshest_prints_while_the_rank_keeps_the_old_quote():
    item = make_item()
    # Buyers in the last three buckets pay 30 gp less than the hour-long median: the ask follows
    # them, and so does the rank's ask, since the 1097 median ask is stale by more than 10% of
    # the spread.
    fallen = [replace(b, avg_high=b.avg_high - 30) if b.ts >= NOW - 900 else b for b in item.recent]
    c = score.evaluate(replace(item, recent=fallen), MAX, CTX)
    n = c.numbers
    assert n["recent_high_15m"] == 1068 and c.ask == 1067 and c.bid == 1005
    assert (n["rank_bid"], n["rank_ask"]) == (1003, 1067)
    assert c.unit_profit == net_proceeds(1067, False) - 1005
    # Sellers trading 30 gp higher move the bid to the newest print (1034 + 1), while the rank
    # measures crossing volume at the hour-long median bid (1004 + 1). Nothing is flagged.
    risen = [replace(b, avg_low=b.avg_low + 30) if b.ts >= NOW - 900 else b for b in item.recent]
    up = score.evaluate(replace(item, recent=risen), MAX, CTX)
    assert (up.bid, up.numbers["newest_low"], up.numbers["rank_bid"]) == (1035, 1034, 1005)
    assert up.passed and up.flags == ()
    # Without an instant-buy in the three newest buckets the ask keeps the median quote.
    quiet = [replace(b, avg_high=None, high_vol=0) if b.ts >= NOW - 900 else b for b in item.recent]
    q = score.evaluate(replace(item, recent=quiet), MAX, CTX)
    assert q.ask == 1101 and "recent_high_15m" not in q.numbers and not q.passed


def test_reanchored_ask_is_filtered_on_its_own_margin():
    item = make_item()
    fallen = [replace(b, avg_high=1020) if b.ts >= NOW - 900 else b for b in item.recent]
    c = score.evaluate(replace(item, recent=fallen), MAX, CTX)
    assert c.ask == 1019 and not c.passed
    assert c.reasons[0].startswith("unit profit below minimum")


def test_intermittent_real_spread_is_flagged_but_no_observed_spread_still_rejects():
    item = make_item()
    intermittent = replace(
        item,
        recent=[
            replace(b, avg_high=None, high_vol=0) if i < 9 else b for i, b in enumerate(item.recent)
        ],
    )
    c = score.evaluate(intermittent, MAX, CTX)
    assert c.passed
    assert "spread not persistent (3/12 buckets)" in c.flags
    unsupported = replace(
        intermittent,
        recent=[
            replace(b, avg_low=None, low_vol=0) if i >= 9 else b
            for i, b in enumerate(intermittent.recent)
        ],
    )
    assert score.evaluate(unsupported, MAX, CTX).reasons == (
        "spread not persistent (0/12 buckets)",
    )


def test_a_pick_must_expect_to_sell_a_whole_unit_this_session():
    # A trickle of trades: the rank still scores it (0.1 x crossing flow), but the touch curve
    # expects under one unit sold this session, so the row would lead with "≈ +0".
    c = score.evaluate(make_item(window=recent_window(vol_mult=0.0003)), MAX, CTX)
    assert c.numbers["rank_ep"] > 0 and c.numbers["expected_sold_units"] == 0
    assert c.reasons == ("too little expected to sell this session (0 of 150)",) and not c.passed


@pytest.mark.parametrize(("vol_mult", "sold", "passes"), [(0.03, 67, False), (0.05, 112, True)])
def test_a_pick_must_expect_to_sell_five_percent_of_its_order(vol_mult, sold, passes):
    # 1,741 units of cash share (limit 10,000); 5% is 87.05. Quiet markets shrink the curve's
    # flows: 0.545 x min(min(q, 0.765 x E_buy), E_sell) with E_sell = 4,125 x vol_mult.
    item = make_item(window=recent_window(vol_mult=vol_mult), buy_limit=10_000, limit_used=0)
    c = score.evaluate(item, MAX, CTX)
    assert c.numbers["rank_ep"] > 0 and c.numbers["expected_sold_units"] == sold
    assert c.passed is passes
    if not passes:
        assert c.reasons == (f"too little expected to sell this session ({sold} of 1,741)",)


def test_rank_per_hold_hour_is_on_by_default_and_changes_only_the_rank():
    # On by default at the engine program's registered 0.5 h (DECISIONS 184); 0 turns it off.
    assert MAX.rank_hold_floor_h == 0.5
    base = score.evaluate(make_item(), replace(MAX, rank_hold_floor_h=0.0), CTX)
    n0 = base.numbers
    assert "rank_per_hold_h" not in n0
    assert max_order.rank_key(base) == (-n0["rank_ep"], base.item_id)
    # The offer cycles in about 0.16 h, so a 0.5 h floor binds and a 0.1 h floor does not.
    assert 0.1 < n0["cycle_h"] < 0.5
    for floor, hours in ((0.5, 0.5), (0.1, n0["cycle_h"])):
        c = score.evaluate(make_item(), replace(MAX, rank_hold_floor_h=floor), CTX)
        numbers = dict(c.numbers)
        per_hour = numbers.pop("rank_per_hold_h")
        assert per_hour == pytest.approx(n0["rank_ep"] / hours)
        assert max_order.rank_key(c) == (-per_hour, c.item_id)
        # Quote, quantity, money and every displayed number are unchanged.
        assert numbers == n0
        assert (c.bid, c.ask, c.unit_profit, c.qty, c.capital_tied, c.ep) == (
            base.bid,
            base.ask,
            base.unit_profit,
            base.qty,
            base.capital_tied,
            base.ep,
        )
