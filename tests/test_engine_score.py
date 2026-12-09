import math
import time
from dataclasses import replace
from datetime import UTC, datetime
from fractions import Fraction

import pytest

from ge_advisor.engine import features, filters, score
from ge_advisor.engine.model import Bucket, Context, ItemData, Params, UpdateWindow
from ge_advisor.engine.score import evaluate, prefilter

H = 3600
NOW = int(datetime(2026, 11, 17, 12, 0, tzinfo=UTC).timestamp())  # Tuesday, 14:00 Tallinn
# Fills worked by hand at the trailing hour's pace; the flow blend's tests set their weight.
P = Params(trailing_flow_weight=1.0)
CTX = Context(now=NOW, bankroll=14_000_000, liquid=14_000_000)

# Baseline: a 4-hour cycle of (low, high) so medians and MADs can be worked out by hand.
BASE_LOWS = (1000.0, 1004.0, 1000.0, 1004.0)
BASE_HIGHS = (1096.0, 1096.0, 1100.0, 1100.0)


def utc(*args) -> int:
    return int(datetime(*args, tzinfo=UTC).timestamp())


def recent_window(now=NOW, lows=(1000.0, 1004.0), highs=(1102.0, 1098.0), vol_mult=1, k=12):
    """K 5m buckets ending at `now`, alternating two (low, high) pairs."""
    low_vols, high_vols = (1200 * vol_mult, 800 * vol_mult), (500 * vol_mult, 1000 * vol_mult)
    ts = [now - 300 * (k - j) for j in range(k)]
    rows = [
        Bucket(t, highs[j % 2], high_vols[j % 2], lows[j % 2], low_vols[j % 2])
        for j, t in enumerate(ts)
    ]
    return ts, rows


def baseline(now=NOW, hours=337, step=1):
    """`hours` hourly rows ending at the hour before `now`, 10,000 low / 8,000 high units each."""
    return [
        Bucket(now - H * (hours - i), BASE_HIGHS[i % 4], 8000, BASE_LOWS[i % 4], 10000)
        for i in range(0, hours, step)
    ]


def make_item(now=NOW, *, window=None, base=None, buy_limit=250, limit_used=100, latest=None):
    ts, rows = window if window is not None else recent_window(now)
    return ItemData(
        item_id=1,
        name="Thing",
        buy_limit=buy_limit,
        exempt=False,
        recent_ts=ts,
        recent=rows,
        limit_used=limit_used,
        baseline=baseline(now) if base is None else base,
        latest=latest,
    )


def test_end_to_end_numbers_by_hand():
    c = evaluate(make_item(latest=(1100, NOW - 30, 1002, NOW - 40)), P, CTX)
    n = c.numbers

    # Recent: lows 1000/1004 -> median 1002; highs 1102/1098 -> median 1100. The newest bucket
    # traded 1004 / 1098 and the three newest highs are 1098, 1102, 1098: bid 1005, ask 1097.
    # tax(1097) = 2194 // 100 = 21, so unit profit = 1097 - 21 - 1005 = 71.
    assert (n["med_low"], n["med_high"], n["bid"], n["ask"]) == (1002, 1100, 1005, 1097)
    assert (n["newest_low"], n["recent_high_15m"]) == (1004, 1098)
    assert (n["tax_on_ask"], n["unit_profit"]) == (21, 71)
    # The rank measures crossing at the medians one tick inside (the 1099 ask is not stale).
    assert (n["rank_bid"], n["rank_ask"]) == (1003, 1099)
    # Worst bucket 1098 - 21 - 1004 = 73 > 0, so all 12 persist.
    assert (n["K"], n["persistent_share"]) == (12, 1.0)

    # Baseline: 337 rows from 11:00 UTC 14 days ago to 11:00 UTC today.
    assert n["history_days"] == pytest.approx(337 / 24)
    # Mids cycle 1048, 1050, 1050, 1052 (85/84/84/84 rows): median 1050, MAD 2.
    # Recent mids are all (1000 + 1102) / 2 = (1004 + 1098) / 2 = 1051.
    assert (n["recent_mid"], n["base_mid"]) == (1051, 1050)
    assert n["sigma_mid"] == pytest.approx(1.4826 * 2)
    assert n["z"] == pytest.approx(1 / (1.4826 * 2))
    # 12 x 5m = 1 h with 6 x 1700 + 6 x 1800 units; baseline rows are 18,000 each.
    assert (n["recent_hourly_vol"], n["base_hourly_vol"]) == (21000, 18000)
    assert n["vol_ratio"] == pytest.approx(7 / 6)
    # VWAP high (1102x500 + 1098x1000)/1500 minus VWAP low (1000x1200 + 1004x800)/2000 = 1466/15;
    # baseline spreads cycle 96, 92, 100, 96 -> median 96.
    assert n["recent_spread"] == pytest.approx(1466 / 15)
    assert n["base_spread"] == 96
    assert n["spread_ratio"] == pytest.approx(1466 / 15 / 96)
    # Low returns alternate +-log(1.004): MAD log(1.004). High returns cycle 0, +h, 0, -h:
    # median 0, half the deviations are 0, so MAD = h/2.
    sigma_low = 1.4826 * math.log(1004 / 1000)
    assert n["sigma_low"] == pytest.approx(sigma_low)
    assert n["sigma_high"] == pytest.approx(1.4826 * math.log(1100 / 1096) / 2)
    assert n["sigma"] == pytest.approx(sigma_low)

    # Crossing at the rank quote: the six 1000-low buckets (1,200 units) and the six 1102-high
    # ones (500 units). The touch curve at the offer quote: every bucket's average is within
    # 50 bp on the favourable side of 1005 / 1097, so half of all 12,000 / 9,000 units.
    assert (n["xvol_buy"], n["xvol_sell"]) == (7200, 3000)
    assert (n["touch_buy"], n["touch_sell"]) == (6000, 4500)
    # Every clock hour trades the same volume per observed hour. The extra 15th observation
    # at 13:00 does not manufacture seasonality, so two future hours / one recent hour = 2.
    r = Fraction(2)
    assert n["tod_ratio"] == pytest.approx(float(r))

    # One slot: 14M / 8 slots buys 1,741 units, so the 150 left of the buy limit binds.
    assert (n["cash_per_slot"], n["cash_qty_cap"], n["limit_remaining"]) == (1_750_000, 1741, 150)
    assert (n["offer_qty"], n["quantity_bound"]) == (150, "buy limit")
    assert c.passed and c.reasons == () and c.flags == ()
    assert (c.bid, c.ask, c.unit_profit, c.qty, c.capital_tied) == (1005, 1097, 71, 150, 150_750)
    assert c.ep == n["ep"] and c.ep_per_capital == pytest.approx(n["ep"] / 150_750)


def test_numbers_dict_has_every_documented_key():
    keys = (
        "med_low med_high bid ask tax_on_ask unit_profit min_unit_profit persistent_share K "
        "history_days "
        "recent_mid base_mid z vol_ratio spread_ratio sigma_low sigma_high sigma xvol_buy "
        "xvol_sell tod_ratio E_buy E_sell capture limit_remaining cash_per_slot offer_qty "
        "quantity_bound rank_ep capital_tied penalty gross ep plan_min_ep"
    ).split()
    assert set(keys) <= set(evaluate(make_item(), P, CTX).numbers)


def test_failed_items_show_numbers_up_to_the_failure():
    ts, rows = recent_window()
    c = evaluate(make_item(window=(ts, rows[:8])), P, CTX)
    assert not c.passed
    # An intermittent spread is only flagged; the missing newest exits are what fail it.
    assert c.reasons == (
        "too little recent sell evidence (need 2 observations in the last 15 minutes)",
    )
    assert "spread not persistent (8/12 buckets)" in c.flags
    assert c.numbers["bid"] == 1005 and "history_days" not in c.numbers


def test_absent_buckets_count_against_persistence():
    ts, rows = recent_window()
    assert evaluate(make_item(window=(ts, rows[3:])), P, CTX).passed  # 9/12, including fresh exits
    assert not evaluate(make_item(window=(ts, rows[:8])), P, CTX).passed


@pytest.mark.parametrize(
    ("item", "reason_start"),
    [
        # Mid moves +20 gp against sigma_mid 2.97: z = 21 / 2.97 = 7.1.
        (make_item(window=recent_window(lows=(1020.0, 1024.0), highs=(1122.0, 1118.0))), "price"),
        (make_item(base=baseline(hours=144)), "short history (6.00"),
        # Every other hour only: the baseline is incomplete before returns are evaluated.
        (make_item(base=baseline(step=2)), "hourly baseline has gaps"),
        (make_item(base=[]), "short history (0.00"),
    ],
)
def test_baseline_filters_fail_through_evaluate(item, reason_start):
    c = evaluate(item, P, CTX)
    assert not c.passed
    assert len(c.reasons) == 1 and c.reasons[0].startswith(reason_start)


@pytest.mark.parametrize(
    ("item", "flag"),
    [
        # 6x the volume: 126,000/h against 18,000/h.
        (make_item(window=recent_window(vol_mult=6)), "volume spike (7.0x baseline > 5x)"),
        # Same mid, spread widened by 200 gp: about 297.7 / 96 = 3.1x.
        (
            make_item(window=recent_window(lows=(900.0, 904.0), highs=(1202.0, 1198.0))),
            "spread spike (3.1x baseline > 3x)",
        ),
    ],
)
def test_volume_and_spread_spikes_are_flags_not_failures(item, flag):
    c = evaluate(item, P, CTX)
    assert c.passed and flag in c.flags


def test_prefilter_agrees_with_evaluate_stage_one():
    ts, rows = recent_window()

    def window(low, high):
        return ts, [Bucket(t, high, 10, low, 10) for t in ts]

    cases = [
        (make_item(), True),
        (make_item(window=(ts, rows[:9])), False),  # recent exit trades disappeared
        (make_item(window=(ts, rows[3:])), True),
        (make_item(window=(ts, rows[:8])), False),  # absent buckets
        (make_item(window=(ts, [replace(b, avg_high=None, high_vol=0) for b in rows])), False),
        (make_item(window=window(1000.0, 1020.0)), False),  # tax eats the whole spread
        # Each bucket clears tax (1022 - 20 - 1000 = 2) but one tick inside doesn't (0).
        (make_item(window=window(1000.0, 1022.0)), False),
        (make_item(window=window(1000.0, 1001.0)), False),  # ask 1000 <= bid 1001
        (make_item(window=([], [])), False),
        # Stage 1 passes; stage 2 fails on a price anomaly.
        (make_item(window=recent_window(lows=(1020.0, 1024.0), highs=(1122.0, 1118.0))), True),
    ]
    for item, expected in cases:
        c = evaluate(item, P, CTX)
        past_stage_one = "history_days" in c.numbers
        assert prefilter(item, P) is expected
        assert past_stage_one is expected


def test_prefilter_needs_no_baseline():
    assert prefilter(make_item(base=[]), P)


def test_one_unit_above_a_slots_cash_fails():
    c = evaluate(make_item(), P, replace(CTX, liquid=4000))  # 8 slots of 500 < one unit at 1,003
    assert c.reasons == ("one unit costs more than one slot's share of cash",)


def test_limit_used_up_fails():
    c = evaluate(make_item(limit_used=250), P, CTX)
    assert c.reasons == ("buy limit used up for this window",)
    assert c.numbers["limit_remaining"] == 0


def test_unknown_limit_cannot_size_an_offer():
    item = make_item(buy_limit=None)
    assert not prefilter(item, P)
    c = evaluate(item, P, CTX)
    assert c.reasons == ("buy limit unknown; cannot size a maximum order",)
    assert c.flags == ("buy limit unknown",)


def test_known_family_with_missing_limit_is_rejected_before_unknown_limit_fallback():
    item = replace(make_item(buy_limit=None), buy_limit_group=139)
    assert not prefilter(item, P)
    c = evaluate(item, P, CTX)
    assert not c.passed and c.reasons == ("shared buy limit unavailable or inconsistent",)
    assert c.buy_limit_group == c.numbers["buy_limit_group"] == 139
    assert c.numbers["shared_limit"] is None and c.numbers["shared_used"] == 100


@pytest.mark.parametrize(
    "state,reason",
    [
        ("active_buy", "buy already active for this shared buy-limit family"),
        (
            "held_inventory",
            "inventory already recorded or observed for this shared buy-limit family",
        ),
    ],
)
def test_session_group_exposure_reasons_describe_the_family(state, reason):
    item = replace(make_item(), buy_limit_group=139, **{state: True})
    assert not prefilter(item, P)
    assert evaluate(item, P, CTX).reasons == (reason,)


def test_missing_hourly_coverage_cannot_multiply_session_volume_forecast():
    base = [Bucket(t, 1100.0, 100, 1000.0, 100) for t in range(NOW - 14 * 86400, NOW, H)]
    recent = [Bucket(t, 1100.0, 8, 1000.0, 8) for t in range(NOW - H, NOW, 300)]
    complete = make_item(
        window=([b.ts for b in recent], recent), base=base, buy_limit=1000, limit_used=0
    )
    complete = replace(complete, baseline_ts=frozenset(b.ts for b in base))
    rows = [b for b in base if features.local_hour(b.ts, "UTC") != 11]
    missing = replace(complete, baseline=rows, baseline_ts=frozenset(b.ts for b in rows))
    context = replace(CTX, bankroll=100000, liquid=100000, display_tz="UTC")
    full, gapped = [evaluate(item, P, context) for item in (complete, missing)]
    assert full.passed and gapped.passed
    assert gapped.numbers["baseline_coverage"] == pytest.approx(23 / 24)
    # Previously: ratio 52 and 104 completed units for the gapped feed vs ratio 2 and 4 units.
    assert full.numbers["tod_ratio"] == gapped.numbers["tod_ratio"] == pytest.approx(2)
    assert gapped.ep == pytest.approx(full.ep)
    assert "missing clock-hour observations use average baseline activity" in gapped.flags
    assert "missing clock-hour observations use average baseline activity" not in full.flags


def test_sigma_floor_for_sticky_prices():
    # Constant baseline prices: every return is 0, so MAD-sigma is 0 on both sides.
    base = [Bucket(NOW - H * (337 - i), 1100.0, 8000, 1000.0, 10000) for i in range(337)]
    c = evaluate(make_item(base=base), P, CTX)
    assert c.numbers["sigma_low"] == c.numbers["sigma_high"] == 0.0
    assert c.numbers["sigma"] == 1 / 1005


def test_market_moved_flag():
    c = evaluate(make_item(latest=(1150, NOW + 10, 1120, NOW + 10)), P, CTX)
    assert c.passed and "market moved" in c.flags


@pytest.mark.parametrize(
    ("now", "hold_h", "overlaps"),
    [
        # 2026-10-21 is in BST: Wed 11:00 London = 10:00 UTC, window until 14:00 UTC.
        (utc(2026, 10, 21, 9, 30), 0.75, True),
        (utc(2026, 10, 21, 9, 30), 0.5, False),  # ends exactly at the start
        (utc(2026, 10, 21, 13, 59), 0.1, True),
        (utc(2026, 10, 21, 14, 0), 1.0, False),
        # Clocks went back on Sun 2026-10-25, so on 10-28 the same wall time is 11:00 UTC.
        # A fixed-UTC window (10:00, from BST) would wrongly flag the first case.
        (utc(2026, 10, 28, 10, 30), 0.5, False),
        (utc(2026, 10, 28, 10, 30), 0.75, True),
        (utc(2026, 10, 28, 14, 59), 0.1, True),
        (utc(2026, 10, 28, 15, 0), 1.0, False),
        # A hold starting Tuesday night reaches Wednesday's window.
        (utc(2026, 10, 27, 23, 0), 12.5, True),
        (utc(2026, 10, 27, 23, 0), 11.5, False),
    ],
)
def test_update_window_across_london_dst(now, hold_h, overlaps):
    assert score.in_update_window(now, hold_h, UpdateWindow()) is overlaps


def test_update_window_checks_adjacent_weeks():
    # Sunday 23:00 London for 4 h: on Monday 01:00 we are inside the *previous* week's occurrence.
    sunday_night = UpdateWindow(weekday=6, start="23:00", duration_h=4.0)
    assert score.in_update_window(utc(2026, 11, 2, 1, 0), 0.1, sunday_night)
    # Monday 00:30 for 1 h: a Sunday 23:00 hold of 2 h runs into *next* week's occurrence.
    monday_early = UpdateWindow(weekday=0, start="00:30", duration_h=1.0)
    assert score.in_update_window(utc(2026, 11, 8, 23, 0), 2.0, monday_early)
    assert not score.in_update_window(utc(2026, 11, 8, 23, 0), 1.0, monday_early)


def test_hold_over_the_update_window_is_flagged():
    now = utc(2026, 11, 18, 9, 30)  # Wednesday, GMT: window opens 11:00 UTC, inside the 2 h hold
    c = evaluate(make_item(now), P, replace(CTX, now=now))
    assert c.passed and "weekly update window" in c.flags
    assert "weekly update window" not in evaluate(make_item(), P, CTX).flags


def test_engine_never_reads_the_clock(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("engine read the clock")

    class NoClockDatetime(datetime):
        now = utcnow = today = classmethod(boom)

    for name in ("time", "time_ns", "monotonic", "perf_counter"):
        monkeypatch.setattr(time, name, boom)
    monkeypatch.setattr(score, "datetime", NoClockDatetime)
    monkeypatch.setattr(features, "datetime", NoClockDatetime)
    features.local_hour.cache_clear()
    c = evaluate(make_item(), P, CTX)
    assert c.passed
    assert score.rank_plan([c], P, CTX)[0][0].selected


def flat_item(low, high, **kw):
    """Recent window and baseline both flat at (low, high), so every stage-2 check passes."""
    base = [Bucket(NOW - H * (337 - i), high, 8000, low, 10000) for i in range(337)]
    return make_item(window=recent_window(lows=(low, low), highs=(high, high)), base=base, **kw)


@pytest.mark.parametrize(("high", "profit", "passes"), [(1025.0, 3, True), (1024.0, 2, False)])
def test_min_unit_profit_boundary(high, profit, passes):
    # Touch bid 1001, ask high - 1: 1024 - 20 tax - 1001 = 3 gp, 1023 - 20 - 1001 = 2 gp. Such
    # thin margins fail later on margin and unsold-stock cost; the floor is what's under test.
    item = flat_item(1000.0, high)
    c = evaluate(item, P, CTX)
    assert (c.unit_profit, c.numbers["min_unit_profit"]) == (profit, 3)
    assert prefilter(item, P) is passes
    floor = ("unit profit below minimum (2 < 3 gp)",)
    assert (c.reasons == floor) is not passes


def test_one_gp_flips_no_longer_pass():
    # Bid 11, ask 12, no tax under 50 gp: 1 gp a unit, which used to pass.
    item = flat_item(10.0, 13.0)
    assert not prefilter(item, P)
    assert evaluate(item, P, CTX).reasons == ("unit profit below minimum (1 < 3 gp)",)
    assert prefilter(item, replace(P, min_unit_profit=1))


def test_sparse_recent_market_data_does_not_pass_as_persistent():
    item = make_item(window=recent_window(k=1))
    assert not prefilter(item, P)
    assert "too few recent market updates" in evaluate(item, P, CTX).reasons[0]
    ts, rows = recent_window(k=12)
    sparse_ts = [t - 3 * H if i < 6 else t for i, t in enumerate(ts)]
    sparse_rows = [replace(row, ts=sparse_ts[i]) for i, row in enumerate(rows)]
    item = make_item(window=(sparse_ts, sparse_rows))
    assert not prefilter(item, P)
    assert "too few recent market updates" in evaluate(item, P, CTX).reasons[0]


def test_oldest_row_plus_recent_day_does_not_establish_week_of_history():
    item = make_item(base=[baseline()[0], *baseline(hours=30)])
    result = evaluate(item, P, CTX)
    assert not result.passed
    assert result.reasons[0].startswith("hourly baseline has gaps")
    assert result.numbers["baseline_coverage"] < 0.1


def test_stale_hourly_history_does_not_support_fresh_five_minute_quotes():
    item = make_item(base=baseline()[:-4])
    result = evaluate(item, P, CTX)
    assert not result.passed
    assert result.reasons == ("hourly baseline is stale (5.0 hours old)",)


def test_confirmed_quiet_hours_count_as_observations_not_data_gaps():
    item = make_item()
    known = frozenset(b.ts for b in item.baseline)
    # A known fetched hour without this item is a quiet hour, not a collection outage.
    sparse = [b for i, b in enumerate(item.baseline) if i % 4 != 1]
    with_metadata = evaluate(replace(item, baseline=sparse, baseline_ts=known), P, CTX)
    without_metadata = evaluate(replace(item, baseline=sparse), P, CTX)
    assert with_metadata.passed
    assert with_metadata.numbers["baseline_coverage"] == 1
    assert without_metadata.reasons[0].startswith("hourly baseline has gaps")


def test_members_items_are_filtered_independently_of_slot_setting():
    item = replace(make_item(), members=True)
    assert evaluate(item, replace(P, slots=3), CTX).passed
    result = evaluate(item, replace(P, members=False), CTX)
    assert result.reasons == ("members-only item (free-to-play account)",)
    assert not prefilter(item, replace(P, members=False))


def test_fresh_global_history_does_not_hide_stale_item_prices():
    item = make_item()
    known = frozenset(b.ts for b in item.baseline)
    stale = [b for b in item.baseline if b.ts < NOW - 7 * 86400]
    result = evaluate(replace(item, baseline=stale, baseline_ts=known), P, CTX)
    assert not result.passed
    assert result.reasons == ("hourly baseline is stale (169.0 hours old)",)
    assert result.numbers["baseline_last_trade_age_h"] == 169


def test_recent_margin_compression_blocks_old_hourly_spread():
    item = make_item()
    # The first 45 minutes still produce a healthy median spread; the last 15 minutes do not, so
    # the ask follows them and the profit disappears: 1019 - 20 tax - 1005 = -6.
    recent = [replace(b, avg_high=1020) if i >= 9 else b for i, b in enumerate(item.recent)]
    result = evaluate(replace(item, recent=recent), P, CTX)
    assert result.ask == 1019 and result.numbers["rank_ask"] == 1019  # stale median ask too
    assert result.reasons == ("unit profit below minimum (-6 < 3 gp)",)


def test_missing_recent_exit_trades_cannot_hide_behind_past_persistence():
    item = make_item()
    recent = [
        replace(b, avg_high=None, high_vol=0) if i >= 9 else b for i, b in enumerate(item.recent)
    ]
    result = evaluate(replace(item, recent=recent), P, CTX)
    assert result.numbers["persistent_share"] == 0.75
    assert result.numbers["recent_exit_observations"] == 0
    assert not result.passed
    assert result.reasons[0].startswith("too little recent sell evidence")


def test_toxicity_flags_are_flags_only_and_leave_the_score_alone(monkeypatch):
    """Sellers outweighing buyers and a margin under one 15-minute move both flag; with the two
    checks switched off the candidate is otherwise identical."""
    ts, rows = recent_window()
    plain = evaluate(make_item(window=(ts, rows)), P, CTX)
    assert not any(
        f.startswith((filters.FLAG_SELLERS, filters.FLAG_EDGE_UNDER_MOVE)) for f in plain.flags
    )
    # Sell volume doubled: (1500 - 4000) / 5500 = -0.45; lows 900/1004: 11% moves vs 7% margin.
    toxic = [
        replace(b, low_vol=b.low_vol * 2, avg_low=(900.0, 1004.0)[j % 2])
        for j, b in enumerate(rows)
    ]
    flagged = evaluate(make_item(window=(ts, toxic)), P, CTX)
    assert any(f.startswith(filters.FLAG_SELLERS) for f in flagged.flags)
    assert any(f.startswith(filters.FLAG_EDGE_UNDER_MOVE) for f in flagged.flags)
    monkeypatch.setattr(filters, "sellers_dominated", lambda *a: None)
    monkeypatch.setattr(filters, "edge_under_move", lambda *a: None)
    off = evaluate(make_item(window=(ts, toxic)), P, CTX)
    kept = tuple(
        f
        for f in flagged.flags
        if not f.startswith((filters.FLAG_SELLERS, filters.FLAG_EDGE_UNDER_MOVE))
    )
    assert replace(flagged, flags=kept) == off


# --- Joining the queue on cheap items (R19 join1np) ----------------------------------------------


def cheap_item(lows=(93.0, 93.4), highs=(96.0, 96.4), **kw):
    """A 93 / 96 gp rune-like item whose last-hour prices straddle two ticks on each side. The
    newest bucket traded 93.4 / 96.4: +1 / -1 quotes 94 / 95, 95 - 1 tax - 94 = 0 gp; joining quotes
    93 / 96, 96 - 1 - 93 = 2 gp (2.2% of the bid)."""
    mid_low, mid_high = sum(lows) / 2, sum(highs) / 2
    base = [Bucket(NOW - H * (337 - i), mid_high, 8000, mid_low, 10000) for i in range(337)]
    return make_item(window=recent_window(lows=lows, highs=highs), base=base, **kw)


def test_a_cheap_item_whose_plus1_quote_misses_the_floors_joins_the_queues():
    c = evaluate(cheap_item(), P, CTX)
    n = c.numbers
    assert (n["newest_low"], n["recent_high_15m"]) == (93.4, 96.4)
    assert (c.bid, c.ask, c.unit_profit) == (93, 96, 2)
    assert (n["quote_join"], n["min_unit_profit"]) == (1, 1)
    assert c.passed and c.qty == 150
    # The rank still measures crossing at the previous rule's quote, as R19 replayed it.
    assert (n["rank_bid"], n["rank_ask"]) == (94, 95)


def test_quotes_that_pass_the_floors_never_join():
    c = evaluate(make_item(), P, CTX)
    assert c.numbers["quote_join"] == 0 and c.numbers["min_unit_profit"] == 3
    # 1 gp is 10 bp of a 1,000 gp bid, but +1 / -1 already earns 1% there.
    item = flat_item(999.0, 1_040.0)  # 1,039 - 20 tax - 1,000 = 19 gp
    assert evaluate(item, P, CTX).numbers["quote_join"] == 0


@pytest.mark.parametrize(
    ("lows", "highs"),
    [
        ((93.0, 93.0), (96.0, 96.4)),  # every instant-sell at 93: the bid queue never empties
        ((93.0, 93.4), (96.0, 96.0)),  # every instant-buy at 96
    ],
)
def test_a_pinned_side_keeps_the_plus1_quote_and_its_3_gp_floor(lows, highs):
    c = evaluate(cheap_item(lows, highs), P, CTX)
    assert c.numbers["quote_join"] == 0 and c.numbers["min_unit_profit"] == 3
    assert c.bid == 94 and c.reasons[0].startswith("unit profit below minimum")


@pytest.mark.parametrize(
    ("prices", "is_pinned"),
    [
        ((13.0,) * 9 + (14.0,), True),  # 9 in 10 on one whole-gp price
        ((13.0,) * 8 + (14.0, 14.0), False),
        ((13.5,) * 10, False),  # a mixed average, not a price
        ((13.0,) * 5, False),  # too few traded buckets to say
        ((13.0,) * 6, True),
    ],
)
def test_pinned_needs_nine_in_ten_traded_buckets_on_one_whole_gp_price(prices, is_pinned):
    side = [Bucket(NOW - 300 * i, None, 0, p, 10) for i, p in enumerate(prices)]
    assert score.pinned(side) is is_pinned
    other = [Bucket(NOW - 300 * i, p, 10, None, 0) for i, p in enumerate(prices)]
    assert score.pinned(other) is is_pinned


@pytest.mark.parametrize(
    ("bid", "low", "joined"),
    [(1_000, 999.4, (999, 1_030)), (1_001, 1_000.4, None)],  # 1 gp is 10 bp of 1,000
)
def test_only_items_where_1_gp_is_at_least_10_bp_of_the_bid_join(bid, low, joined):
    # +1 / -1 misses 1% of the bid: 1,029 - 20 - 1,000 = 9 < 10 (1,001: 8 < 10.01).
    fresh = {"newest_low": low, "recent_high_15m": 1_030.4}
    profit = 1_029 - 20 - bid
    assert score.join_quote(make_item(), P, fresh, bid, profit) == joined


@pytest.mark.parametrize(
    ("fresh", "bid", "profit", "joined"),
    [
        ({"newest_low": 93.4, "recent_high_15m": 96.4}, 94, 0, (93, 96)),
        ({"newest_low": 93.4, "recent_high_15m": 96.4}, 94, 3, None),  # passes the floors
        ({"newest_low": 93.4, "recent_high_15m": 96.4}, 94, 1, (93, 96)),  # under 3 gp
        ({"newest_low": 693.4, "recent_high_15m": 715.4}, 694, 6, (693, 715)),  # under 1%
        ({"newest_low": 93.4, "recent_high_15m": 96.4}, 94, 2, None),  # joining earns no more
        ({"newest_low": 96.4, "recent_high_15m": 96.4}, 97, -2, None),  # no room inside
        ({"newest_low": None, "recent_high_15m": 96.4}, 94, 0, None),
        ({"newest_low": 93.4, "recent_high_15m": None}, 94, 0, None),
    ],
)
def test_join_quote_conditions(fresh, bid, profit, joined):
    assert score.join_quote(cheap_item(), P, fresh, bid, profit) == joined


def test_a_joined_quote_is_checked_against_recent_sells_at_its_own_ask():
    # The three newest instant-buys have a median of 96.6: the joined ask is 97, so 97 - 1 tax - 95
    # = 1 gp. One gp under the floored median (95) is what +1 / -1 is judged at; for the joined
    # ask that would read as a loss and reject the row.
    item = cheap_item(lows=(95.0, 95.4), highs=(96.6, 96.6))
    c = evaluate(item, P, CTX)
    assert (c.bid, c.ask, c.unit_profit, c.numbers["quote_join"]) == (95, 97, 1, 1)
    assert c.numbers["margin_now"] == 1
    assert "recent sell prices no longer support the quoted profit" not in c.reasons


def test_a_joined_row_never_carries_a_bid_placement_test_arm():
    """The test's rows pass every arm's filters at +1 gp (DECISIONS 133); a joined row is one
    whose +1 / -1 quote failed, and its bid is the join arm's price, not the control's."""
    from ge_advisor.engine import placement

    c = evaluate(cheap_item(), P, CTX)
    assert c.numbers["quote_join"] == 1 and placement.liquid(c.numbers)
    passes = placement.quote_passes(c.ask, False, P.min_unit_profit, P.min_margin_fraction)
    hours = [NOW + h * H for h in range(48)]
    assert {placement.arm_for(c.item_id, t) for t in hours} == set(placement.ARMS)
    assert all(placement.choose(c.item_id, c.bid, c.numbers, t, passes) is None for t in hours)


# --- Flow blend (R20 §4.1) -------------------------------------------------------------------


def test_the_flow_blend_moves_expected_fills_toward_the_usual_pace():
    """make_item's last hour traded 12,000 instant-sells and 9,000 instant-buys against a usual
    10,000 / 8,000 an hour. Over a flat 2 h session: trailing 24,000 / 18,000, usual 20,000 /
    16,000. At weight 0 the flow is the usual pace; the touch curve's price weighting stays."""
    item = make_item()
    plain = evaluate(item, P, CTX).numbers
    assert "flow_scale_buy" not in plain
    n = evaluate(item, replace(P, trailing_flow_weight=0.0), CTX).numbers
    assert (n["flow_scale_buy"], n["flow_scale_sell"]) == pytest.approx((5 / 6, 8 / 9))
    assert (n["xvol_buy"], n["xvol_sell"]) == pytest.approx((7200 * 5 / 6, 3000 * 8 / 9))
    assert (n["touch_buy"], n["touch_sell"]) == (6000, 4500)
    assert n["touch_rate_buy"] == pytest.approx(plain["touch_rate_buy"] * 5 / 6)
    assert n["touch_rate_sell"] == pytest.approx(plain["touch_rate_sell"] * 8 / 9)
    half = evaluate(item, replace(P, trailing_flow_weight=0.5), CTX).numbers
    buy = (math.sqrt(24_001 * 20_001) - 1) / 24_000
    assert half["flow_scale_buy"] == pytest.approx(buy)
    assert half["E_buy"] == pytest.approx(plain["E_buy"] * buy)


def test_fill_groups_use_the_observed_hour_when_the_forecast_blends_in_a_quiet_baseline():
    from ge_advisor import fill_record
    from ge_advisor.web.cockpit import fill_view

    item = make_item(base=[replace(b, low_vol=80, high_vol=60) for b in baseline()])
    record = fill_record.summary(
        [
            fill_record.Offer(side, NOW - 600, NOW - 540, NOW, pace, False)
            for side in ("buy", "sell")
            for pace in (0.01, 0.1, 1.0)
            for _ in range(fill_record.MIN_OFFERS)
        ]
    )
    plain = evaluate(item, P, CTX)
    blended = evaluate(item, replace(P, trailing_flow_weight=0.5), CTX)
    assert plain.passed and blended.passed and plain.qty == blended.qty == 150
    assert blended.numbers["E_buy"] < plain.numbers["E_buy"] / 10
    assert blended.numbers["E_sell"] < plain.numbers["E_sell"] / 10
    # The same bid reached 6,000 of the last hour's 12,000 instant-sells in both cases.
    # Its empirical dip label and each leg's historical pace group have to agree.
    prior = fill_view(plain.numbers, plain.qty, record)
    actual = fill_view(blended.numbers, blended.qty, record)
    assert prior["dip"] is None and prior["buy"]["group"] == prior["sell"]["group"] == "fastest"
    assert actual == prior


def test_off_round_ask_matches_the_record_at_the_shown_price_and_forecasts_at_the_rule_price():
    item = flat_item(40.0, 51.0)
    recent = [replace(b, avg_high=49.0) for b in item.recent[:4]] + list(item.recent[4:])
    item = replace(item, recent=recent)
    c = evaluate(item, P, CTX)
    assert c.passed and c.ask == 49
    _, observed = score.touch_volume(recent, c.bid, 49)
    _, forecast = score.touch_volume(recent, c.bid, 50)
    assert c.numbers["touch_sell"] == observed > forecast
    assert c.numbers["touch_rate_sell"] == pytest.approx(
        forecast * c.numbers["tod_ratio"] / P.horizon_h
    )


def test_weight_1_is_the_trailing_hour_exactly():
    """No blend arithmetic at all, so 1 is bit for bit the rule before it (a log round trip would
    not be)."""
    n = evaluate(make_item(), replace(P, trailing_flow_weight=1.0), CTX).numbers
    assert "flow_scale_buy" not in n and "flow_scale_sell" not in n
    assert (n["xvol_buy"], n["xvol_sell"], n["touch_buy"], n["touch_sell"]) == (
        7200,
        3000,
        6000,
        4500,
    )


# --- Asks off multiples of 50 (tax.off_round_ask) ----------------------------------------------


def test_a_quoted_ask_on_a_multiple_of_50_shows_1_gp_under_and_nothing_else_moves(monkeypatch):
    """Buyers at 1,101: one tick under is 1,100, shown as 1,099, which nets the same (1,100 - 22 =
    1,099 - 21). Fills and the score stay at the rule's 1,100, so the row is otherwise the same."""
    item = flat_item(1000.0, 1101.0)
    c = evaluate(item, P, CTX)
    assert (c.bid, c.ask, c.unit_profit) == (1_001, 1_099, 77)
    assert (c.numbers["ask"], c.numbers["tax_on_ask"]) == (1_099, 21)
    monkeypatch.setattr(score, "off_round_ask", lambda ask, exempt=False: ask)
    round_ask = evaluate(item, P, CTX)
    assert round_ask.ask == 1_100 and round_ask.numbers["tax_on_ask"] == 22
    assert replace(c, ask=1_100, numbers=round_ask.numbers) == round_ask
    moved = {k for k in round_ask.numbers if c.numbers.get(k) != round_ask.numbers[k]}
    assert moved == {"ask", "tax_on_ask"} and c.numbers.keys() == round_ask.numbers.keys()
    exempt = evaluate(replace(item, exempt=True), P, CTX)
    assert exempt.ask == 1_100  # untaxed: 1 gp lower would be 1 gp less


def test_exit_evidence_expires_by_decision_time_while_feed_still_fresh():
    item = make_item()
    # Only the oldest and newest of the three published bars have exit-side trades.
    recent = [
        replace(b, avg_high=None, high_vol=0) if b.ts == NOW - 600 else b for b in item.recent
    ]
    item = replace(item, recent=recent)
    at = NOW + 300  # the oldest traded interval ended exactly fifteen minutes ago
    assert evaluate(item, P, replace(CTX, now=at)).numbers["recent_exit_observations"] == 2
    result = evaluate(item, P, replace(CTX, now=at + 1))
    assert result.numbers["recent_exit_observations"] == 1
    assert result.reasons[0].startswith("too little recent sell evidence")
    assert not prefilter(item, P, at + 1)


def test_exit_quote_ignores_duplicate_future_and_zero_volume_observations():
    item = make_item()
    row = item.recent[-1]
    invalid = replace(row, ts=NOW, avg_high=5000)
    empty = replace(row, ts=NOW - 600, avg_high=5000, high_vol=0)
    recent = (empty, row, row, invalid)
    item = replace(item, recent=recent, recent_ts=(NOW - 600, NOW - 300, NOW))
    _, _, n = score.fresh_quote(item, 1000, 1100, 1001, 1099, now=NOW)
    assert n["recent_exit_observations"] == 1 and n["recent_high_15m"] == row.avg_high
    assert score.supported_exit(1050.75, 2, False) == 1049
    assert score.supported_exit(1050.75, 2, True) == 1051
