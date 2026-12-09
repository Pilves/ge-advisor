"""relative_z: the log price-per-dose spread of a convertible pair against its trailing window."""

import math
import statistics

from ge_advisor.engine import indicators
from ge_advisor.engine.indicators import Pair, RelativeValue, Spread, relative_z, spreads, tag
from ge_advisor.engine.model import Bucket

H = 3600
NOW = 1_795_000_000 // H * H + 600  # ten minutes into an hour
LAST = NOW // H * H - H  # the newest closed hour
A, B = 139, 2434  # a (3) and its (4)
PAIR = Pair(A, B, 3, 4)


def two_sided(ts, mid):
    return Bucket(ts, mid + 1, 10, mid - 1, 10)


def history(per_dose_a, per_dose_b=1000.0, hours=200):
    """Hourly two-sided buckets ending at LAST; per_dose_a(k) is A's price per dose k hours back."""
    a = [two_sided(LAST - k * H, 3 * per_dose_a(k)) for k in range(hours)][::-1]
    b = [two_sided(LAST - k * H, 4 * per_dose_b) for k in range(hours)][::-1]
    return {A: a, B: b}


def wobble(k):
    """A's price per dose: 990/1010 around B's 1000, and 960 in the newest hour."""
    return 960.0 if k == 0 else (990.0 if k % 2 else 1010.0)


def test_z_is_the_newest_spread_against_the_window_mean_and_sd_with_beta_one():
    rv = relative_z(history(wobble), [PAIR], NOW)
    window = [math.log(wobble(k) / 1000) for k in range(indicators.WINDOW_H)]
    expected = (window[0] - statistics.fmean(window)) / statistics.stdev(window)
    assert math.isclose(rv[A].z, expected) and rv[A].z < -2
    # The partner takes the opposite sign.
    assert rv[B].partner == A and math.isclose(rv[B].z, -expected)
    assert len(rv[A].spread.values) == indicators.WINDOW_H
    assert rv[A].spread.hours[-1] == LAST


def test_only_the_trailing_window_counts():
    def far_off_before_the_window(k):
        return 2000.0 if k >= indicators.WINDOW_H else wobble(k)

    a = relative_z(history(wobble), [PAIR], NOW)[A].z
    b = relative_z(history(far_off_before_the_window), [PAIR], NOW)[A].z
    assert math.isclose(a, b)


def test_fewer_than_84_hours_of_spread_give_no_z():
    for hours, has_z in ((indicators.MIN_HOURS, True), (indicators.MIN_HOURS - 1, False)):
        data = history(wobble, hours=hours)
        assert (A in relative_z(data, [PAIR], NOW)) is has_z
        (s,) = spreads(data, [PAIR], NOW)
        assert sum(v is not None for v in s.values) == hours


def test_a_leg_mid_is_carried_forward_at_most_six_hours():
    for gap in (indicators.FFILL_H, indicators.FFILL_H + 1):
        data = history(wobble)
        # A did not trade for `gap` hours ending 10 hours ago.
        missing = {LAST - k * H for k in range(10, 10 + gap)}
        data[A] = [b for b in data[A] if b.ts not in missing]
        (s,) = spreads(data, [PAIR], NOW)
        holes = [h for h, v in zip(s.hours, s.values, strict=True) if v is None]
        assert holes == ([] if gap == indicators.FFILL_H else [LAST - 10 * H])


def test_a_one_sided_newest_hour_gives_no_z_and_no_tag():
    data = history(wobble)
    newest = data[A][-1]
    data[A][-1] = Bucket(newest.ts, None, 0, newest.avg_low, newest.low_vol)
    assert relative_z(data, [PAIR], NOW) == {}
    (s,) = spreads(data, [PAIR], NOW)
    # The window is still there (the item page draws it), carried from the hour before.
    assert s.z is None and s.values[-1] is not None


def test_unknown_hours_are_not_evidence_and_a_stale_newest_hour_gives_nothing():
    data = history(wobble)
    known = frozenset(LAST - k * H for k in range(1, 200))  # the newest hour is not known yet
    rv = relative_z(data, [PAIR], NOW, known)
    # The hour before becomes the newest: 990 against 1,000 is inside the usual wobble.
    assert rv[A].spread.hours[-1] == LAST - H and abs(rv[A].z) < 2
    # The newest known hour ended more than MAX_AGE_H hours ago: nothing.
    every = frozenset(b.ts for b in data[A])
    assert relative_z(data, [PAIR], NOW + indicators.MAX_AGE_H * H - 600, every)
    assert relative_z(data, [PAIR], NOW + indicators.MAX_AGE_H * H, every) == {}


def test_a_leg_takes_its_most_extreme_pair():
    one = 143
    data = history(wobble)
    data[one] = [two_sided(b.ts, 990.0 if (LAST - b.ts) // H % 2 else 1010.0) for b in data[B]]
    rv = relative_z(data, [PAIR, Pair(one, B, 1, 4)], NOW)
    assert rv[B].partner == A and rv[B].z > 2
    assert abs(rv[one].z) < 2


def test_tag_wording_and_sign():
    rv = relative_z(history(wobble), [PAIR], NOW)
    z = abs(rv[A].z)
    assert tag(rv[A], "Prayer potion(4)", "(4)") == (
        f"cheap vs (4): its price per dose is {z:.1f} sd under its usual ratio to"
        " Prayer potion(4); such gaps have usually halved within about 5 h"
    )
    dear = tag(rv[B], "Prayer potion(3)", "(3)")
    assert dear.startswith("dear vs (3): its price per dose is") and " over " in dear
    assert dear.startswith(indicators.TAG_PREFIXES)
    # Herbs have no doses: the wording is about the price.
    herb = RelativeValue(207, 257, -2.5, Spread(Pair(207, 257), (), (), 0.0, 1.0, -2.5))
    assert tag(herb, "Ranarr weed", "clean").startswith("cheap vs clean: its price is 2.5 sd under")
    # Under the threshold: no tag.
    small = indicators.RelativeValue(A, B, -1.99, rv[A].spread)
    assert tag(small, "Prayer potion(4)", "(4)") is None
