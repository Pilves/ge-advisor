"""Average-price responses at a one-hundredth GP resolution."""

from random import Random

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

from ml.checkin_fraction.audit import coefficients, volume  # noqa: E402
from ml.checkin_fraction.settlement import TREATMENTS, Setting, supply, weight  # noqa: E402
from ml.roundtrip.market import STEP  # noqa: E402


@pytest.mark.parametrize(
    "delta,baseline,gradual,cautious,whole",
    [
        (-200, 0, 0, 0, 0),
        (-100, 0, 0, 0, 0),
        (-99, 0, 10, 0, 0),
        (-1, 0, 990, 0, 0),
        (0, 1000, 1000, 1000, 1000),
        (1, 10000, 1090, 1090, 1000),
        (50, 10000, 5500, 5500, 1000),
        (99, 10000, 9910, 9910, 1000),
        (100, 10000, 10000, 10000, 10000),
        (200, 10000, 10000, 10000, 10000),
    ],
)
def test_price_response(delta, baseline, gradual, cautious, whole):
    names = ["original", "gradual", "cautious", "whole"]
    assert [weight(k, delta, 100, 10) for k in names] == [baseline, gradual, cautious, whole]


def test_fractions_aggregate_without_early_rounding():
    assert supply([(1, 50, 1), (2, 50, -1)], 0, ("gradual", 1, 100, 10)) == 1
    assert supply([(1, 50, 1), (2, 50, -1)], 0, ("cautious", 1, 100, 10)) == 0


def test_posting_intervals_and_first_fill_resets():
    bars = [(0, 100, 0), (1, 100, 0), (5, 100, 0), (6, 100, 0), (11, 100, 0), (12, 100, 0)]
    assert supply(bars, 0, Setting(100, 10, 10, "late30").side(True)) == 3
    assert supply(bars, 0, Setting(100, 10, 10, "late60").side(False)) == 1
    assert (
        supply([(1, 50, 0), (2, 250, 0), (50, 1000, 0), (51, 1000, 0)], 3, ("gradual", 1, 100, 10))
        == 6
    )


def test_random_buckets_match_separate_interval_sums_in_both_directions():
    rng = Random(27)
    for rule in TREATMENTS:
        setting = Setting(100, 22, 10, rule)
        for buy in (True, False):
            cfg = setting.side(buy)
            for _ in range(10):
                prints = [(p, rng.randrange(2000), rng.randint(-105, 150)) for p in range(144)]
                active = []
                for pos, q, d in prints:
                    if pos >= cfg[1]:
                        x, y = coefficients(rule, buy, d)
                        active.append((pos * STEP, x * q, y * q))
                cap = rng.randrange(1, 5000) if buy else 0
                assert supply(prints, cap, cfg) == volume(active, cap, cfg[2], cfg[3])


def test_invalid_rates_rejected():
    with pytest.raises(ValueError):
        weight("gradual", 0, 10, 11)
    with pytest.raises(ValueError):
        supply([], -1, ("gradual", 1, 100, 10))
