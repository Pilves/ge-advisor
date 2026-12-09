"""Maximum-order Overnight (R3): deep bids in equal slots, scored by each item's own backtest."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from ge_advisor.engine import overnight_rule, score
from ge_advisor.engine.model import OVERNIGHT_DEFAULTS, Bucket, Context, ItemData

H = 3600
DAY = 86400
# Wednesday 2026-11-18 21:05Z (23:05 in Tallinn): evening buckets 17-21Z, buy until 05Z, sell
# in the next play window, 18-23 Tallinn = 16-21Z.
NOW = int(datetime(2026, 11, 18, 21, 5, tzinfo=UTC).timestamp())
T0 = NOW // H * H
P = OVERNIGHT_DEFAULTS
CTX = Context(now=NOW, bankroll=20_000_000, liquid=20_000_000, slots=8)


def market(*, days=15, dip=940, low=1000.0, high=1100.0, vol=5000, skip=()):
    """Hourly buckets: steady quotes, and one hour each night (00Z) where sellers dip to `dip`."""
    rows = []
    for ts in range(T0 - days * DAY, T0, H):
        if ts in skip:
            continue
        avg_low = dip if (ts - T0) % DAY == 3 * H else low
        rows.append(Bucket(ts, high, vol, avg_low, vol))
    return rows


def item(rows=None, **kw):
    rows = market() if rows is None else rows
    fields = dict(
        item_id=2,
        name="Dip item",
        buy_limit=100_000,
        exempt=False,
        recent_ts=(),
        recent=(),
        baseline=tuple(rows),
        baseline_ts=frozenset(range(T0 - 15 * DAY, T0, H)),
    )
    return ItemData(**(fields | kw))


def test_score_is_the_items_own_trimmed_backtest_and_orders_fill_one_slot():
    c = overnight_rule.evaluate(item(), P, CTX)
    n = c.numbers
    assert c.passed, c.reasons
    # Evening medians 1000 / 1100: bid floor(1000 x 0.95) = 950, reference ask 1099.
    assert (c.bid, c.ask) == (950, 1099)
    assert c.unit_profit == 1099 - 21 - 950 == 128
    # Each night buys min(2.5M // 950, floor(0.2 x 5000)) = 1,000 in the 00Z dip and sells them
    # all at net(1100) - 950 = 128 (instant-buy capacity 0.2 x 25,000): 128,000 a night.
    assert n["nights_used"] == n["usable_nights"] == 14
    assert n["score"] == c.ep == n["rank_ep"] == pytest.approx(128_000)
    assert n["fill_frequency"] == 1.0 and n["depth"] == 0.05
    assert n["cash_per_slot"] == 2_500_000
    assert c.qty == n["offer_qty"] == 2_500_000 // 950 and n["quantity_bound"] == "cash"
    assert c.capital_tied == n["capital_tied"] == 950 * c.qty
    assert n["profit_if_filled"] == 128 * c.qty
    assert n["gp_per_day_7d"] == pytest.approx(24 * 5000 * (1000 + 1100) - 7 * 60 * 5000 / 7)
    assert n["buy_end_at"] == NOW + 8 * H and n["schedule_tz"] == "Europe/Tallinn"
    assert n["sell_end_at"] == T0 + DAY and n["sell_start_at"] == T0 + 19 * H


def test_inputs_after_the_decision_hour_cannot_change_the_decision():
    rows = market()
    base = overnight_rule.evaluate(item(rows), P, CTX)
    future = [Bucket(ts, 9999, 1, 1, 10**9) for ts in range(T0, T0 + 2 * DAY, H)]
    later = overnight_rule.evaluate(
        item([*rows, *future], baseline_ts=frozenset(range(T0 - 15 * DAY, T0 + 2 * DAY, H))),
        P,
        CTX,
    )
    assert later.numbers == base.numbers and later.passed


def test_unknown_hours_drop_a_night_and_unfilled_nights_count_as_zero():
    missing = T0 - 3 * DAY + 2 * H  # inside the buy window of the night three days back
    known = frozenset(range(T0 - 15 * DAY, T0, H)) - {missing}
    c = overnight_rule.evaluate(item(baseline_ts=known), P, CTX)
    assert c.numbers["usable_nights"] == c.numbers["nights_used"] == 13
    # Without a dip on four nights, those nights buy nothing: (10 x 128,000 - 128,000) / 13.
    shallow = [
        replace(b, avg_low=1000.0) if (T0 - b.ts) // DAY in (2, 5, 8, 11) else b for b in market()
    ]
    c = overnight_rule.evaluate(item(shallow), P, CTX)
    assert c.numbers["fill_frequency"] == pytest.approx(10 / 14)
    assert c.ep == pytest.approx(9 * 128_000 / 13)


def test_unsold_units_are_dumped_and_a_missing_exit_quote_costs_five_percent():
    # Instant-buy volume of 200 a play hour: 0.2 x 1,000 = 200 sold at 128, 800 dumped at the
    # window's instant-sell price, net(1000) - 950 = 30.
    thin = [replace(b, high_vol=200) if 16 <= (b.ts // H) % 24 < 21 else b for b in market()]
    c = overnight_rule.evaluate(item(thin), P, CTX)
    assert c.ep == pytest.approx(200 * 128 + 800 * 30)
    # A play window with known hours but no trades at all marks each filled lot at -5%.
    rows = {b.ts: b for b in market()}
    t = T0 - 2 * DAY
    buy = range(t, t + 8 * H, H)
    silent = range(T0 + 10 * H, T0 + 15 * H, H)  # known, no item rows
    known = frozenset(rows) | set(silent)
    pnl, filled = overnight_rule.night_pnl(rows, False, t, buy, silent, known, 0.05, 10**6, 2631)
    assert filled and pnl == pytest.approx(-0.05 * 1000 * 950)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(members=True), "members-only item (free-to-play account)"),
        (dict(item_id=13190), "bond resale conversion cost is not modeled"),
        (dict(buy_limit=None), "buy limit unknown; cannot size an overnight slot"),
        (dict(active_buy=True), "buy already active for this item"),
        (dict(held_inventory=True), "inventory already recorded or observed for this item"),
        (dict(baseline=tuple(market(vol=100))), "trades under half your bankroll per day"),
        (dict(baseline=tuple(market(days=5))), "too few backtest nights (4 of 7 needed)"),
        (dict(baseline=tuple(market(dip=1000))), "trailing simulated profit per night is not"),
        (dict(baseline=tuple(market(high=972))), "unit profit below minimum"),
    ],
)
def test_universe_filters_and_score_floor(change, reason):
    params = replace(P, members=False) if "members" in change else P
    c = overnight_rule.evaluate(item(**change), params, CTX)
    assert not c.passed and c.reasons[0].startswith(reason)


def test_evening_quotes_anomalies_and_volume_spikes_are_hard_guards():
    one_sided = [
        replace(b, avg_high=None, high_vol=0) if b.ts >= T0 - 3 * H else b for b in market()
    ]
    assert overnight_rule.evaluate(item(one_sided), P, CTX).reasons == (
        "fewer than 2 of the last 4 hours with trades on each side",
    )
    jumped = [
        replace(b, avg_low=1200.0, avg_high=1300.0) if b.ts >= T0 - 4 * H else b for b in market()
    ]
    assert overnight_rule.evaluate(item(jumped), P, CTX).reasons[0].startswith("price anomaly")
    spike = [
        replace(b, low_vol=20_000, high_vol=20_000) if b.ts >= T0 - 4 * H else b for b in market()
    ]
    assert overnight_rule.evaluate(item(spike), P, CTX).reasons[0].startswith("volume spike")


def test_release_horizon_caps_the_slot_and_earlier_crossings_cannot_fill_later():
    deeper = overnight_rule.evaluate(item(market(dip=920)), replace(P, overnight_depth=0.07), CTX)
    assert deeper.bid == 929 and deeper.numbers["fill_frequency"] == 1.0
    capped = overnight_rule.evaluate(item(buy_limit=2000, limit_used=1500), P, CTX)
    assert capped.qty == 2500 and capped.numbers["quantity_bound"] == "buy limit"
    assert capped.numbers["limit_remaining"] == 500
    assert capped.numbers["horizon_limit_qty"] == 2500
    # All crossing supply arrives in the fourth hour, before the fallback release.
    assert capped.ep == 500 * 128
    used_up = overnight_rule.evaluate(item(buy_limit=2000, limit_used=2000), P, CTX)
    assert used_up.numbers["horizon_limit_qty"] == 2000
    assert used_up.reasons == ("trailing simulated profit per night is not positive",)
    # An earlier observed release lets the same fourth-hour market fill the bid.
    released = overnight_rule.evaluate(
        item(buy_limit=2000, limit_used=2000, limit_reset_at=NOW + 2 * H), P, CTX
    )
    assert released.passed and released.numbers["limit_reset_at"] == NOW + 2 * H
    assert released.qty == 2_500_000 // 950 and released.ep == 1000 * 128


def test_current_cash_sized_quantity_is_scored_on_every_historical_night():
    # Today 1,900 GP buys one unit at 951. The historical bid of 950 could afford two.
    rows = [replace(b, avg_low=1002) if b.ts >= T0 - 4 * H else b for b in market()]
    c = overnight_rule.evaluate(item(rows), P, replace(CTX, liquid=1900, bankroll=1900, slots=1))
    assert c.passed and (c.bid, c.qty, c.capital_tied, c.ep) == (951, 1, 951, 128)


@pytest.mark.parametrize(
    ("used", "horizon", "release", "expected"),
    [
        (0, 4 * H, None, 100),
        (0, 4 * H + 1, None, 200),
        (0, 8 * H, None, 200),
        (80, 8 * H, None, 120),
        (80, 8 * H, H, 200),
        (120, 8 * H, H, 200),
        (100, H, H, 0),
        (100, H + 1, H, 100),
        (80, 0, H, 0),
    ],
)
def test_allowance_ceiling_uses_exclusive_deadline(used, horizon, release, expected):
    expires = NOW + release if release is not None else None
    assert overnight_rule.horizon_limit_qty(100, used, NOW, NOW + horizon, expires) == expected


@pytest.mark.parametrize(
    ("flow", "used", "expiry", "quantity", "expected"),
    [
        # One order, new timer on its first fill. Volume is in multiples of five per fill.
        ({0: 1000}, 0, 0, 200, 100),
        ({0: 500, 5: 500}, 0, 0, 200, 200),
        ({3: 500, 5: 500}, 0, 0, 200, 100),
        ({0: 5, 2: 495, 4: 500}, 0, 0, 200, 100),
        # Hour 4 could be old or new; hour 5 is certainly past the first window.
        ({0: 5, 4: 500, 5: 500}, 0, 0, 200, 101),
        ({0: 500, 5: 500}, 0, 0, 115, 115),
        ({0: 500, 1: 500}, 100, H // 2, 200, 100),
        # Current expiry is an upper bound. The 20 bought in hour 2 could start the
        # true new timer, so a release at hour 3 cannot grant 100 more before hour 7.
        ({2: 100, 3: 500}, 80, 3 * H, 200, 100),
        ({2: 100, 3: 500, 7: 500}, 80, 3 * H, 200, 120),
        ({0: 2, 1: 3}, 0, 0, 100, 1),  # preserve cumulative 20% rounding
        ({0: 504, 5: 1}, 0, 0, 200, 100),  # saturated old flow cannot leak across a reset
    ],
)
def test_one_standing_buy_consumes_only_eligible_hourly_supply(
    flow, used, expiry, quantity, expected
):
    rows = {h * H: Bucket(h * H, 115, 100, 99, vol) for h, vol in flow.items()}
    assert (
        overnight_rule._night_bought(rows, range(0, 8 * H, H), 100, quantity, 100, used, expiry)
        == expected
    )


def test_plan_takes_the_best_scores_in_equal_slots_without_topping_up():
    # Exit prices 1100 / 1150 / 1120 earn 128k / 177k / 148k a night; item 4 never fills and
    # item 5's limit of 100 earns 12.8k.
    specs = ((1, 1100, 940, 10**6), (2, 1150, 940, 10**6), (3, 1120, 940, 10**6))
    specs += ((4, 1100, 1000, 10**6), (5, 1100, 940, 100))
    cands = [
        overnight_rule.evaluate(item(market(high=h, dip=d), item_id=i, buy_limit=lim), P, CTX)
        for i, h, d, lim in specs
    ]
    ranked, meta = score.rank_plan(cands, P, CTX, free_slots=3, mode="overnight")
    assert [c.item_id for c in ranked if c.selected] == [2, 3, 1]
    assert [round(c.ep) for c in ranked][:4] == [177_000, 148_000, 128_000, 12_800]
    assert [c.qty for c in ranked if c.selected] == [2_500_000 // 950] * 3
    assert meta["plan_capital"] == 3 * 950 * (2_500_000 // 950)
    assert not any(c.selected for c in ranked if c.item_id in (4, 5))
    # With slots to spare, nothing grows and slots without a positive score stay empty.
    ranked, meta = score.rank_plan(cands, P, CTX, free_slots=8, mode="overnight")
    assert meta["plan_selected"] == 4 and meta["plan_capital"] < 5 * 2_500_000
    assert [c.qty for c in ranked if c.item_id == 5] == [200]


def test_overnight_page_renders_a_real_rule_plan(tmp_path, monkeypatch):
    import test_web_trade_log as web
    from fastapi.testclient import TestClient

    from ge_advisor import screener
    from ge_advisor.web.app import create_app

    cfg = web.make_cfg(tmp_path / "rule-page.db")
    ranked, meta = score.rank_plan(
        [overnight_rule.evaluate(item(), P, CTX)], P, CTX, free_slots=8, mode="overnight"
    )
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: (ranked, web.meta() | meta))
    with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(NOW))) as client:
        page = client.get("/flip/section/overnight")
    assert page.status_code == 200
    # One 2.5M slot (20M over 8) at the 950 gp bid.
    assert web.copied(web.row(page.text, "night", 2)) == {
        "Buy": 950,
        "Sell": ranked[0].ask,
        "Qty": 2_500_000 // 950,
    }


def test_an_overnight_ask_on_a_multiple_of_50_is_quoted_1_gp_under():
    # Evening instant-buys at 1,101: one tick under is 1,100, quoted 1,099 for the same net.
    c = overnight_rule.evaluate(item(market(high=1101.0)), P, CTX)
    assert c.passed and (c.ask, c.unit_profit) == (1_099, 1_100 - 22 - 950)
    assert c.numbers["ask"] == 1_099


@pytest.mark.parametrize(
    ("minute", "dip_hour", "filled"),
    [
        (0, 0, True),  # A bid issued exactly on the hour can use that whole bucket.
        (5, 0, False),  # The first five minutes of that bucket preceded placement.
        (5, 7, True),  # The last full bucket ends exactly at the frozen deadline.
        (5, 8, False),  # The deadline is exclusive.
    ],
)
def test_comparable_bids_use_whole_buckets_inside_the_displayed_window(minute, dip_hour, filled):
    # All cards end at 05:00, including a refresh at 21:05 of the 21:00 plan.
    now = T0 + minute * 60
    p = replace(P, horizon_h=(T0 + 8 * H - now) / H)
    rows = [
        replace(b, avg_low=940) if (b.ts - T0) % DAY == dip_hour * H else b
        for b in market(dip=1000)
    ]
    c = overnight_rule.evaluate(item(rows), p, replace(CTX, now=now))
    assert (c.bid, c.ask, c.numbers["buy_end_at"]) == (950, 1099, T0 + 8 * H)
    assert c.numbers["nights_used"] == 14
    assert c.passed == filled
    assert c.numbers["fill_frequency"] == float(filled)


def test_overnight_prior_allowance_reset_runs_from_the_actual_placement_clock():
    # The previously occupied limit clears at 22:05. A 22:00–23:00 bucket can contain trades
    # before that reset. No later whole bucket reaches the bid.
    rows = [replace(b, avg_low=940) if (b.ts - T0) % DAY == H else b for b in market(dip=1000)]
    c = overnight_rule.evaluate(
        item(rows, buy_limit=1000, limit_used=1000, limit_reset_at=NOW + H), P, CTX
    )
    assert c.bid == 950 and c.numbers["nights_used"] == 14
    assert c.numbers["fill_frequency"] == 0 and not c.passed


def test_comparable_exit_after_a_mid_session_return_excludes_the_overlapping_hour():
    # A 23:05 UTC return is 01:05 local, inside the configured 00:00–06:00 session.
    # Historical entry trades at 22:00 fill, the only exit demand occurs in the 23:00
    # bucket, and the rest of the session has a 1000 GP instant-sell price.
    p = replace(P, horizon_h=2, play_start_h=0, play_end_h=6)
    rows = [
        replace(
            b,
            avg_low=940 if (b.ts - T0) % DAY == H else 1000,
            high_vol=0 if 3 * H <= (b.ts - T0) % DAY <= 6 * H else b.high_vol,
            avg_high=None if 3 * H <= (b.ts - T0) % DAY <= 6 * H else b.avg_high,
        )
        for b in market(dip=1000)
    ]
    c = overnight_rule.evaluate(item(rows), p, CTX)
    assert c.numbers["sell_start_at"] == NOW + 2 * H
    assert c.numbers["fill_frequency"] == 1.0
    assert c.ep == pytest.approx(1000 * (980 - 950))


def test_already_funded_remaining_units_have_no_second_cash_requirement():
    no_cash = replace(CTX, liquid=0)
    assert not overnight_rule.evaluate(item(), P, no_cash).passed
    for extra_cash in (0, 20_000_000):
        for remaining in (37, 800):
            quote = overnight_rule.evaluate(
                item(), P, replace(CTX, liquid=extra_cash), standing_qty=remaining
            )
            assert quote.passed and quote.qty == remaining and quote.bid == 950
            assert quote.ep == pytest.approx(128 * remaining)
    exhausted = item(buy_limit=500, limit_used=500, limit_reset_at=NOW + 4 * H)
    q = overnight_rule.evaluate(exhausted, replace(P, horizon_h=1), no_cash, standing_qty=50)
    assert not q.passed and "buy limit used up for this window" in q.reasons
