import time
from datetime import UTC, datetime

import pytest

from ge_advisor.engine.model import Bucket, Params
from ge_advisor.engine.positions import (
    COMEBACK,
    advise_position,
    probable_fill,
)

# overcut_share 0.5, max_hold_h 48; the loss cut on at 5% to test it (off by default, r12).
P = Params(cut_loss_fraction=0.05)
NOW = int(datetime(2026, 11, 17, 12, 0, tzinfo=UTC).timestamp())
PLACED = NOW - 3600


def lows(*prices, start=PLACED):
    """Instant-sell-only buckets, one per 5 min from `start`."""
    return [Bucket(start + 300 * i, None, 0, p, 5) for i, p in enumerate(prices)]


def highs(*prices, start=PLACED):
    return [Bucket(start + 300 * i, p, 5, None, 0) for i, p in enumerate(prices)]


def pos(avg_cost, *market, age_h=1.0, exempt=False, params=P, qty=10):
    # Two distinct five-minute observations are required; duplicate singleton price fixtures
    # so boundary tests exercise tax/hold arithmetic rather than insufficient observations.
    market = market if len(market) != 1 else market * 2
    return advise_position(
        qty=qty,
        avg_cost=avg_cost,
        held_since=NOW - round(age_h * 3600),
        now=NOW,
        buckets=highs(*market, start=NOW - 300 * len(market)),
        params=params,
        exempt=exempt,
    )


def test_suggested_sell_price_cannot_fall_below_one_gp():
    assert pos(2, 1.0).suggested_ask == 1


# --- positions --------------------------------------------------------------------------------


def test_position_sell_when_the_market_clears_break_even():
    a = pos(1000, 1030.0, 1040.0, 1050.0)
    assert (a.verdict, a.break_even, a.market, a.suggested_ask) == ("sell", 1020, 1040.0, 1039)
    assert a.numbers["unit_pnl"] == 1039 - 20 - 1000
    assert a.numbers["capital_tied"] == 10_000
    # best_ask == break-even is still a sell; 1 gp lower isn't.
    assert pos(1000, 1021.0).verdict == "sell"
    assert pos(1000, 1020.0).verdict == "hold"


def test_exempt_break_even_is_cost():
    a = pos(1000, 1001.0, exempt=True)
    assert (a.break_even, a.verdict, a.suggested_ask) == (1000, "sell", 1000)
    assert pos(1000, 1001.0).verdict == "hold"  # taxed, the same market is under break-even


def test_cut_by_loss_at_exact_boundary():
    a = pos(1000, 970.0)  # ask 969 nets 950: loses 50 = 5.0% of cost
    assert (a.verdict, a.suggested_ask) == ("cut", 969)
    assert (a.numbers["loss_per_unit"], a.numbers["loss_fraction"]) == (50, 0.05)
    assert a.numbers["loss_total"] == 500
    assert any("cut threshold" in s for s in a.reasons)
    assert not any("limit" in s for s in a.reasons)
    a = pos(1000, 971.0)  # ask 970 nets 951: loses 49
    assert (a.verdict, a.suggested_ask) == ("hold", 1020)


def test_cut_by_age_at_exact_boundary():
    a = pos(1000, 971.0, age_h=48.0)
    assert (a.verdict, a.suggested_ask, a.numbers["age_h"]) == ("cut", 970, 48.0)
    assert any("48 h limit" in s for s in a.reasons)
    assert not any("cut threshold" in s for s in a.reasons)
    assert pos(1000, 971.0, age_h=47.99).verdict == "hold"


def test_hold_reasons_and_numbers():
    a = pos(1000, 980.0, 990.0, 1000.0, age_h=2.0)  # ask 989 nets 970: loses 30 = 3%
    assert (a.verdict, a.suggested_ask, a.market) == ("hold", 1020, 990.0)
    assert a.numbers["loss_fraction"] == 0.03
    assert a.numbers["gap_sigma"] == pytest.approx((1020 - 990) / (1.4826 * 10))
    assert "loses 30 gp/unit (3.0% of cost)" in a.reasons[0]
    # The same evidence the slot board's Hold shows (research r9), not a per-item claim.
    assert "hold at break-even" in a.reasons[-1]
    assert COMEBACK in a.reasons[-1]


def test_tax_cap_region():
    a = pos(300_000_000, 306_000_000.0)
    # Capped: break-even is cost + 5M, not cost / 0.98 (306,122,449).
    assert (a.break_even, a.verdict, a.suggested_ask) == (305_000_000, "sell", 305_999_999)
    # Ask 301,999,999 pays the 5M cap: loses 3,000,001 (1.0%). At an uncapped 2% it would lose
    # 4,040,000 (1.35%) and cross a 1.2% threshold.
    a = pos(300_000_000, 302_000_000.0, params=Params(cut_loss_fraction=0.012))
    assert (a.verdict, a.suggested_ask, a.numbers["loss_per_unit"]) == (
        "hold",
        305_000_000,
        3_000_001,
    )


def test_position_no_data():
    a = advise_position(
        qty=5,
        avg_cost=1000,
        held_since=NOW - 3600,
        now=NOW,
        buckets=lows(990.0, 980.0),
        params=P,
        exempt=False,
    )
    assert (a.verdict, a.suggested_ask, a.market, a.break_even) == ("no data", None, None, 1020)
    assert a.numbers["n_buckets"] == 0


def test_engine_never_reads_the_clock(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("engine read the clock")

    for name in ("time", "time_ns", "monotonic", "perf_counter"):
        monkeypatch.setattr(time, name, boom)
    assert [pos(1000, m, age_h=h).verdict for m, h in [(1100.0, 1), (900.0, 1), (990.0, 1)]] == [
        "sell",
        "cut",
        "hold",
    ]
    assert pos(1000, 990.0, age_h=100).verdict == "cut"


def test_position_freshness_is_per_item_and_ignores_stale_or_future_prices():
    args = dict(qty=10, avg_cost=1000, held_since=NOW - 3600, now=NOW, params=P, exempt=False)
    old = advise_position(**args, buckets=highs(2000, 2000, start=NOW - 3600))
    assert old.verdict == "no data" and old.suggested_ask is None
    one = advise_position(**args, buckets=highs(2000, start=NOW - 300))
    assert one.verdict == "no data" and one.suggested_ask is None
    recent = advise_position(
        **args,
        buckets=highs(2000, 2000, start=NOW - 3600)
        + highs(990, 990, start=NOW - 600)
        + highs(5000, 5000, start=NOW),
    )
    assert recent.verdict == "hold" and recent.market == 990
    assert recent.numbers["n_buckets"] == 2


@pytest.mark.parametrize(
    "crossing,expected",
    [(None, "unknown"), (0, "unlikely"), (10, "partly"), (100, "likely_filled"), (4, "unlikely")],
)
def test_probable_fill_compares_expected_fills_with_the_remainder(crossing, expected):
    assert probable_fill(crossing=crossing, remaining=20, capture=0.2) == expected


def test_position_advice_asks_off_a_multiple_of_50():
    # Buyers' median 1,101: the 15-min price 1,100 is suggested as 1,099, for the same net.
    a = pos(900, 1101)
    assert (a.verdict, a.suggested_ask) == ("sell", 1_099)
    assert a.numbers["unit_pnl"] == 1_100 - 22 - 900
    assert pos(900, 1101, exempt=True).suggested_ask == 1_100
