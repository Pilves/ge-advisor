"""No execution by the player during an absence. Market fills continue throughout."""

from collections import Counter
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

from ml.checkin_headroom.panel import CASES, STARTS
from ml.checkin_lunch.wallet import Order
from ml.checkin_missed import audit, replay, schedule
from ml.roundtrip.market import DAY, HOUR, STEP

OPEN = STARTS[0]
HALF = 12 * HOUR
RATE = CASES["original-22"]


def test_all_73_schedules_have_distinct_clocks_and_shared_deadlines():
    patterns = list(schedule.patterns())
    dates = [c.times(OPEN) for c in patterns]
    assert len(set(dates)) == len(patterns) == 73
    assert Counter(c.kind for c in patterns) == {
        "regular": 1,
        "morning": 13,
        "evening": 14,
        "lunch": 13,
        "weekly_lunch": 6,
        "weekly_morning": 6,
        "weekly_evening": 7,
        "day": 13,
    }
    for c, calendar in zip(patterns, dates, strict=True):
        assert calendar[0] == OPEN and calendar[-1] == OPEN + 14 * DAY
        assert list(calendar) == audit.calendar(OPEN, c.kind, c.offset)
        assert all(
            (b - a) // HOUR in (8, 12, 16, 24, 36)
            for a, b in zip(calendar, calendar[1:], strict=False)
        )
        assert all(schedule.length(t) == (8 if t % DAY == 12 * HOUR else 12) for t in calendar)


def test_neither_a_missed_start_nor_replacing_an_evening_with_lunch_is_permitted():
    for idx, delay in ((0, 0), (28, 0), (1, 4 * HOUR), (10, HOUR)):
        with pytest.raises(ValueError):
            schedule.Calendar("miss", idx, (idx,), delay).times(OPEN)
    with pytest.raises(ValueError):
        schedule.length(OPEN + HOUR)


@pytest.mark.parametrize("buy", [False, True])
def test_no_delay_at_the_missed_visit_and_no_reuse_of_first_five_minutes(monkeypatch, buy):
    position = Order(6332, 6332, 10, 100, 150, OPEN, None if buy else 15)
    fake = SimpleNamespace(market=lambda at: SimpleNamespace(market=at))

    def bars(m, t, end, i, p, side):
        assert m == t and i == 6332 and p == (10 if buy else 15) and side == buy
        assert end == t + HALF
        return [(0, 1500, 100), (1, 5, 100)] if t == OPEN else [(0, 5, 100)]

    monkeypatch.setattr(replay, "prints", bars)
    view = replay.Standing(fake)
    assert view.units(position, OPEN + HALF, RATE) == 0
    assert view.units(position, OPEN + DAY, RATE) == 1
    with pytest.raises(ValueError):
        view.units(position, OPEN + HOUR, RATE)


def test_first_fill_clock_can_cross_the_missing_visit(monkeypatch):
    # A full allowance just before the missed check remains capped four hours more.
    first = Order(6332, 6332, 10, 100, 300, OPEN)
    fake = SimpleNamespace(market=lambda at: SimpleNamespace(market=at))

    def bars(m, t, end, i, p, side):
        if t == OPEN:
            return [(HALF // STEP - 1, 2000, 100)]
        return [(0, 1000, 100), (47, 1000, 100), (48, 250, 100)]

    monkeypatch.setattr(replay, "prints", bars)
    view = replay.Standing(fake)
    assert view.units(first, OPEN + HALF, RATE) == 100
    assert view.units(first, OPEN + DAY, RATE) == 125


def test_full_day_away_reserves_cash_and_does_not_create_a_sale_before_return():
    calendar = schedule.Calendar("day", 2, (2, 3))
    bank = replay.Account(OPEN, calendar)
    bank.last = OPEN + HALF
    bank.log = [{}, {}]
    one = Order(6332, 6332, 10, 100, 120, OPEN + HALF)
    two = Order(556, 556, 4, 50, 100, OPEN + HALF, 5)
    bank.orders = {6332: one, 556: two}
    bank.cash -= one.basis + two.basis
    seen = []

    def volume(o, t, rate):
        assert rate == RATE and t == OPEN + 2 * DAY
        seen.append((o.at, o.ask))
        return 95 if o.buying else 100

    def quote(t, i):
        assert t == OPEN + 2 * DAY and i == 6332
        return {"quartile": 14}

    venue = SimpleNamespace(
        exchange=SimpleNamespace(market=lambda _: SimpleNamespace(prices=quote)), units=volume
    )
    assert bank.collect(OPEN + 2 * DAY, venue, RATE) is None
    assert seen == [(OPEN + HALF, None), (OPEN + HALF, 5)]
    assert bank.cnt["occupied_hours"] == 72 and bank.pending["free"] == 7
    assert bank.orders == {6332: one.listed(OPEN + 2 * DAY, 14, 95, 0)}
    assert bank.cash == bank.initial + 100 - 950
    assert bank.pending["capital"] == bank.initial + 100
