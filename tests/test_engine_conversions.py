"""engine/conversions.py: the money math of one action, the trailing statistics, the position the
threshold is judged on, the trigger and its two-hour persistence rule (R27)."""

from fractions import Fraction

import pytest

from ge_advisor.engine import conversions as cv
from ge_advisor.engine.conversions import HOUR, Conversion, Leg, Quote, Reading
from ge_advisor.engine.model import Bucket
from ge_advisor.engine.tax import net_proceeds

A, B, C, V = 1, 2, 3, 4  # input, output, consumable, byproduct
T0 = 1_795_000_000 // HOUR * HOUR
NEWEST = T0 - HOUR
LIMITS = {A: 20_000}


def conversion(**kw) -> Conversion:
    base = dict(
        key="k",
        name="Test",
        action="Make",
        legs="XP",
        inputs=(Leg(A, "Input", 1),),
        consumables=(Leg(C, "Rune", 1),),
        outputs=(Leg(B, "Output", 1),),
        byproducts=(),
        coins_out=0,
        actions_per_hour=1000,
        requirements="none",
        source="https://oldschool.runescape.wiki/w/Test",
    )
    return Conversion(**(base | kw))


def steady(hours: int = 400, *, out_high=None, out_vol=None) -> dict:
    """Hourly buckets up to NEWEST: an input near 1,000, an output near 1,500 that varies a few gp,
    a 50 gp rune. `out_high` / `out_vol` override the output's hours given."""
    series: dict[int, dict[int, Bucket]] = {A: {}, B: {}, C: {}}
    for k in range(hours):
        ts = NEWEST - k * HOUR
        series[A][ts] = Bucket(ts, 1000.0 + k % 5, 10_000, 990.0, 10_000)
        high = (out_high or {}).get(ts, 1500.0 + 2 * (k % 7))
        series[B][ts] = Bucket(ts, high, (out_vol or {}).get(ts, 10_000), 1480.0, 10_000)
        series[C][ts] = Bucket(ts, 50.0, 100_000, 49.0, 100_000)
    return series


# --- one action at one hour ------------------------------------------------------------------


def test_quote_prices_each_leg_in_its_mode_after_tax_in_integer_gp():
    ts = NEWEST
    series = {
        A: {ts: Bucket(ts, 1000.4, 5, 990.5, 5)},
        B: {ts: Bucket(ts, 1500.5, 5, 1480.7, 5)},
        C: {ts - 3 * HOUR: Bucket(ts - 3 * HOUR, 50.2, 5, 49.0, 5)},  # last traded 3 h ago
    }
    q = cv.quote(conversion(), series, ts, frozenset())
    # Crossed buy: the instant-buy average rounded up; resting ask: 1 gp under it (half to even).
    assert q.buy == (1001,) and q.sell == (1499,) and q.consumables == (51,)
    assert q.cost == 1001 + 51 and q.margin == net_proceeds(1499) - 1052 == 1499 - 29 - 1052
    assert isinstance(q.margin, int)
    rested = cv.quote(conversion(legs="PX"), series, ts, frozenset())
    # Resting bid: 1 gp over the instant-sell average; crossed sell: its average rounded down.
    assert rested.buy == (991,) and rested.sell == (1480,)
    # Tax-exempt output: no tax.
    assert cv.quote(conversion(), series, ts, frozenset({B})).margin == 1499 - 1052


def test_quote_needs_every_quoted_leg_to_trade_that_hour_and_a_day_old_consumable_price():
    ts = NEWEST
    series = {
        A: {ts: Bucket(ts, 1000.0, 5, None, 0)},
        B: {ts: Bucket(ts, 1500.0, 5, 1480.0, 5)},
        C: {ts - 24 * HOUR: Bucket(ts - 24 * HOUR, 50.0, 5, 49.0, 5)},
    }
    assert cv.quote(conversion(), series, ts, frozenset()) is not None  # 24 h old: still priced
    assert cv.quote(conversion(legs="PP"), series, ts, frozenset()) is None  # nobody sold A
    stale = series | {C: {ts - 25 * HOUR: Bucket(ts - 25 * HOUR, 50.0, 5, 49.0, 5)}}
    assert cv.quote(conversion(), stale, ts, frozenset()) is None
    assert cv.quote(conversion(), series | {B: {}}, ts, frozenset()) is None


def test_alchemy_pays_coins_untaxed_and_byproducts_sell_at_the_instant_sell_price():
    ts = NEWEST
    alch = conversion(outputs=(), coins_out=9300, consumables=(Leg(C, "Nature rune", 1),))
    series = {A: {ts: Bucket(ts, 8800.2, 5, 8700.0, 5)}, C: {ts: Bucket(ts, 106.5, 5, 100.0, 5)}}
    q = cv.quote(alch, series, ts, frozenset())
    assert q.margin == 9300 - 8801 - 107 == 392
    vial = conversion(byproducts=(Leg(V, "Vial", 1),))
    series = steady(1) | {V: {ts: Bucket(ts, 5.0, 5, 3.9, 5)}}
    with_vial = cv.quote(vial, series, ts, frozenset())
    assert with_vial.margin == cv.quote(conversion(), series, ts, frozenset()).margin + 3


def test_fractional_quantities_stay_exact():
    ts = NEWEST
    glass = conversion(outputs=(Leg(B, "Molten glass", Fraction(144, 5)),), consumables=())
    series = {A: {ts: Bucket(ts, 1000.0, 5, 990.0, 5)}, B: {ts: Bucket(ts, 101.0, 5, 99.0, 5)}}
    q = cv.quote(glass, series, ts, frozenset())
    assert q.margin == Fraction(144, 5) * net_proceeds(100) - 1000 == Fraction(9112, 5)


# --- the trailing statistics -----------------------------------------------------------------


def test_median_and_percentile_are_exact_and_match_linear_interpolation():
    assert cv.median([3, 1, 2]) == 2 and cv.median([1, 2, 3, 4]) == Fraction(5, 2)
    assert cv.percentile(list(range(1, 11)), 95) == Fraction(955, 100)  # numpy: 9.55
    assert cv.percentile([7], 95) == 7 and cv.percentile([1, 2], 100) == 2


# --- the position the threshold is judged on and what the owner can buy -----------------------


def test_caps_take_the_buy_limit_the_legs_volume_and_six_hours_of_clicking():
    series = steady()
    c = conversion()
    # 24 h of 10,000 instant-buys on the input (crossed: 2 h of them), the output's 10,000
    # instant-buys at the touch (5 h x 0.42), the 20,000 limit and 6 h at 1,000 an hour.
    assert cv.caps(c, series, NEWEST, LIMITS) == 6000
    assert cv.caps(conversion(actions_per_hour=5000), series, NEWEST, LIMITS) == 20_000
    resting = conversion(legs="PP", actions_per_hour=10**6)
    assert cv.caps(resting, series, NEWEST, {}) == 2 * Fraction(415, 1000) * 10_000 == 8300
    double = conversion(inputs=(Leg(A, "Input", 2),), actions_per_hour=10**6)
    assert cv.caps(double, series, NEWEST, LIMITS) == 10_000  # the limit buys half the actions


def test_position_takes_one_slot_share_of_the_bankroll_and_actions_allowed_the_coins_and_limit():
    r = reading(margin=500, median=400, cost=1000, caps=Fraction(6000))
    assert cv.position_actions(r, 40_000_000) == 5000  # 5M / 1,000 gp
    assert cv.position_actions(r, 80_000_000) == 6000  # the caps bind
    c = conversion(consumables=(Leg(C, "Rune", 2),))
    assert cv.actions_allowed(c, 1000, 3_000_500, {}) == 3000
    assert cv.actions_allowed(c, 1000, 10**9, {A: 2500, C: 4000}) == 2000  # 2 runes an action
    assert cv.actions_allowed(c, 1000, 10**9, {A: -5}) == 0


# --- the trigger -----------------------------------------------------------------------------


def reading(**kw) -> Reading:
    margin, cost = kw.pop("margin", 900), kw.pop("cost", 1050)
    base = dict(
        ts=NEWEST,
        quote=Quote((cost,), (), (), cost, margin),
        readings=300,
        median=Fraction(420),
        above_quantile=True,
        volume_ok=True,
        caps=Fraction(6000),
    )
    return Reading(**(base | kw))


def test_fires_needs_every_condition():
    bank = 40_000_000  # floor 1.2M; position 5M / 1,050 = 4,761 actions
    assert cv.fires(reading(), bank)
    assert not cv.fires(None, bank)
    assert not cv.fires(reading(median=None), bank)  # under 120 readings: no normal yet
    assert not cv.fires(reading(median=Fraction(0)), bank)  # normally a loss
    assert not cv.fires(reading(above_quantile=False), bank)
    assert not cv.fires(reading(volume_ok=False), bank)
    assert not cv.fires(reading(margin=1261), bank)  # over 3 x 420: a bad print
    assert cv.fires(reading(margin=1260, median=Fraction(420)), bank)
    # The extra over normal for one position must reach 3% of the bankroll.
    assert not cv.fires(reading(margin=672), bank)  # (672 - 420) x 4,761 = 1,199,772
    assert cv.fires(reading(margin=673), bank)  # 1,204,533
    assert not cv.fires(reading(), 200_000_000)  # 6,000 x 480 = 2.9M < 6M
    # Cash unknown (a snapshot with pending changes plans with 0): no position, no alert.
    assert not cv.fires(reading(), 0) and not cv.fires(reading(), 8000)


def test_alert_needs_two_closed_hours_in_a_row():
    assert cv.unusual(reading(), reading(ts=NEWEST - HOUR), 40_000_000)
    assert not cv.unusual(reading(), reading(ts=NEWEST - HOUR, above_quantile=False), 40_000_000)
    assert not cv.unusual(reading(), None, 40_000_000)
    assert not cv.unusual(reading(), reading(ts=NEWEST - 2 * HOUR), 40_000_000)


def spike(*hours, price=1900.0):
    return {NEWEST - h * HOUR: price for h in hours}


def test_readings_from_buckets_end_to_end():
    c = conversion()
    now_r, before = cv.readings(c, steady(out_high=spike(0, 1)), NEWEST, LIMITS, frozenset())
    assert now_r.ts == NEWEST and before.ts == NEWEST - HOUR
    assert now_r.readings == 336 and before.readings == 336  # every hour of the 14 days
    assert 400 < now_r.median < 440 and now_r.above_quantile and now_r.volume_ok
    assert cv.unusual(now_r, before, 40_000_000)
    # One hour alone is not enough.
    one = cv.readings(c, steady(out_high=spike(0)), NEWEST, LIMITS, frozenset())
    assert cv.fires(one[0], 40_000_000) and not cv.unusual(*one, 40_000_000)
    # A jump past 3x the usual margin reads as a bad print.
    wild = cv.readings(c, steady(out_high=spike(0, 1, price=3000.0)), NEWEST, LIMITS, frozenset())
    assert not cv.unusual(*wild, 40_000_000)
    # A thin hour on the sold leg (under half its usual volume, here the hour before the pair).
    thin = steady(out_high=spike(0, 1), out_vol={NEWEST - 2 * HOUR: 4_999})
    assert not cv.unusual(*cv.readings(c, thin, NEWEST, LIMITS, frozenset()), 40_000_000)
    half = steady(out_high=spike(0, 1), out_vol={NEWEST - 2 * HOUR: 5_000})
    assert cv.unusual(*cv.readings(c, half, NEWEST, LIMITS, frozenset()), 40_000_000)
    # Under 120 readings in the window: no normal yet.
    short = cv.readings(c, steady(120, out_high=spike(0, 1)), NEWEST, LIMITS, frozenset())
    assert short[0].median is None and not cv.unusual(*short, 40_000_000)


@pytest.mark.parametrize("missing", [0, 1])
def test_no_reading_without_both_hours(missing):
    series = steady(out_high=spike(0, 1))
    del series[B][NEWEST - missing * HOUR]
    now_r, before = cv.readings(conversion(), series, NEWEST, LIMITS, frozenset())
    assert (now_r is None) == (missing == 0) and (before is None) == (missing == 1)
    assert not cv.unusual(now_r, before, 40_000_000)


def test_floor_precheck_preserves_exact_equality_and_large_integral_buy_limits():
    boundary = reading(cost=100, margin=36, median=12, caps=None)
    assert cv.fires(boundary, 800) and cv.can_reach_floor(boundary.quote)
    assert not cv.can_reach_floor(reading(cost=100, margin=35).quote)
    assert not cv.can_reach_floor(None)
    limit = 2**53 + 3
    assert cv.actions_allowed(conversion(), 1, limit + 100, {A: limit}) == limit


def test_a_fractional_consumable_still_costs_one_whole_purchase():
    c = conversion(consumables=(Leg(C, "Thread", Fraction(1, 5)),))
    q = Quote((1,), (100,), (), 21, 100)
    assert cv.affordable_batch(c, q, 4, 84) == 0
    assert cv.affordable_batch(c, q, 6, 126) == 5


@pytest.mark.parametrize("bad_price", [0, -10])
def test_nonpositive_consumable_quote_never_becomes_a_free_input(bad_price):
    c = conversion()
    series = steady(1)
    series[C][NEWEST] = Bucket(NEWEST, bad_price, 1000, 1, 1000)
    assert cv.quote(c, series, NEWEST, frozenset()) is None
