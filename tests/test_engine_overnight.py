"""Overnight timing: the unattended buy window and the play session the buys are sold in."""

from datetime import UTC, datetime

import pytest

from ge_advisor.engine.overnight import execution_schedule, window_hours

H = 3600
TZ = "Europe/Tallinn"


def utc(*args) -> int:
    return int(datetime(*args, tzinfo=UTC).timestamp())


@pytest.mark.parametrize(
    ("now", "start_h", "end_h", "hold"),
    [
        (utc(2026, 11, 19, 21), 18, 23, 24),  # back 07:00, play from 18:00
        (utc(2026, 11, 19, 10), 18, 23, 11),  # back 20:00, inside play hours
        (utc(2026, 11, 19, 13, 30), 18, 23, 31.5),  # back 23:30, just after: tomorrow 18:00
        (utc(2026, 11, 19, 15), 20, 2, 9),  # back 01:00, inside a session past midnight
    ],
)
def test_hold_hours(now, start_h, end_h, hold):
    assert execution_schedule(now, 8, start_h, end_h, TZ).hold_h == pytest.approx(hold)


def test_schedule_end_is_exclusive_and_midnight_is_supported():
    exact_end = utc(2026, 11, 19, 13)  # Return exactly at 23:00 Tallinn.
    schedule = execution_schedule(exact_end, 8, 18, 23, TZ)
    assert schedule.sell_start_at == utc(2026, 11, 20, 16)
    assert schedule.sell_end_at == utc(2026, 11, 20, 21)
    midnight = execution_schedule(utc(2026, 11, 19, 10), 8, 18, 24, TZ)
    assert midnight.sell_end_at == utc(2026, 11, 19, 22)
    continuous = execution_schedule(utc(2026, 11, 19, 10), 8, 18, 18, TZ)
    assert continuous.sell_start_at == utc(2026, 11, 19, 18)
    assert continuous.sell_end_at == utc(2026, 11, 20, 16)


def test_schedule_counts_repeated_dst_hour_and_skips_wholly_missing_session():
    fall = execution_schedule(utc(2026, 10, 24, 16), 8, 3, 4, TZ)
    assert (fall.sell_start_at, fall.sell_end_at) == (
        utc(2026, 10, 25, 0),
        utc(2026, 10, 25, 2),
    )
    assert fall.hold_h == 10
    spring = execution_schedule(utc(2026, 3, 28, 15), 8, 3, 4, TZ)
    assert (spring.sell_start_at, spring.sell_end_at) == (
        utc(2026, 3, 30, 0),
        utc(2026, 3, 30, 1),
    )
    assert spring.hold_h == 34


def test_fractional_entry_horizon_never_credits_edge_hours():
    assert list(window_hours(0, 1.25)) == [0]
    assert list(window_hours(H - 1, 1.25)) == [H]
    assert list(window_hours(H - 1, 1)) == []


def test_fractional_remaining_hours_preserve_the_original_deadline():
    now = utc(2026, 11, 19, 13)
    assert execution_schedule(now, 16373 / 3600, 18, 23, TZ).buy_end_at == now + 16373
