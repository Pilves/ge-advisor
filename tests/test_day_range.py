"""Near its day high (R26): where stock held, just bought or listed sits in its day's range."""

from ge_advisor.engine import day_range
from ge_advisor.engine.model import Bucket

H = 3600
NOW = 1795035900  # 5m-aligned: Wed 2026-11-18 21:05Z
LAST = NOW // H * H - H
KNOWN = frozenset(range(LAST - 30 * H, LAST + H, H))


def hourly(highs: dict[int, float] | None = None, base=1000.0):
    """24 closed hours whose instant-buy averages climb from `base` to `base` + 100; `highs`
    overrides hours by how many hours back from the last one."""
    out = {}
    for k in range(30):
        ts = LAST - k * H
        hi = (highs or {}).get(k, base + 100 - 100 * min(k, 23) / 23)
        out[ts] = Bucket(ts, hi, 50, hi - 20, 50)
    return out


def recent(price, n=3):
    return [Bucket(NOW - (i + 1) * 300, price, 10, price - 20, 10) for i in range(n)]


def test_near_the_high_is_the_top_tenth_of_the_days_instant_buy_range():
    # The day ran 1,000 to 1,100: the top tenth starts at 1,090.
    at = day_range.day_range(hourly(), KNOWN, recent(1090.0), NOW)
    assert at == day_range.DayRange(low=1000, high=1100, now=1090) and at.near_high
    assert not day_range.day_range(hourly(), KNOWN, recent(1089.0), NOW).near_high
    above = day_range.day_range(hourly(), KNOWN, recent(1130.0), NOW)
    assert above.near_high and above.now > above.high  # past the day's high counts
    # A flat day has no high to be near.
    flat = {ts: Bucket(ts, 1000.0, 50, 990.0, 50) for ts in hourly()}
    assert not day_range.day_range(flat, KNOWN, recent(1000.0), NOW).near_high


def test_the_day_is_the_last_24_known_closed_hours():
    # 24 hours back is outside the day; unknown (suspect or unfetched) hours do not count.
    old_spike = hourly({24: 5000.0})
    assert day_range.day_range(old_spike, KNOWN, recent(1095.0), NOW).high == 1100
    spike = hourly({5: 5000.0})
    assert day_range.day_range(spike, KNOWN, recent(1095.0), NOW).high == 5000
    assert day_range.day_range(spike, KNOWN - {LAST - 5 * H}, recent(1095.0), NOW).high == 1100
    # A bucket still in progress is not part of the day.
    live = hourly() | {LAST + H: Bucket(LAST + H, 9000.0, 50, 8000.0, 50)}
    assert day_range.day_range(live, KNOWN | {LAST + H}, recent(1095.0), NOW).high == 1100


def test_no_range_without_enough_hours_or_a_15_min_price():
    six = {ts: b for ts, b in hourly().items() if (LAST - ts) // H < 6}
    assert day_range.day_range(six, KNOWN, recent(1095.0), NOW) is not None
    five = {ts: b for ts, b in six.items() if ts != LAST - 5 * H}
    assert day_range.day_range(five, KNOWN, recent(1095.0), NOW) is None
    assert day_range.day_range(hourly(), KNOWN, recent(1095.0, n=1), NOW) is None
    stale = [Bucket(NOW - 20 * 60, 1095.0, 10, 1075.0, 10)] * 3
    assert day_range.day_range(hourly(), KNOWN, stale, NOW) is None


SELLING, HELD, MID = 7, 8, 9
