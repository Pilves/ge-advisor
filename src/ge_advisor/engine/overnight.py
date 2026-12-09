"""Overnight timing: the unattended buy window and the play session the buys are sold in.
The overnight rule itself is engine/overnight_rule.py."""

import math
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from ge_advisor.engine.features import HOUR


def window_hours(start: int, horizon_h: float) -> range:
    """UTC hour starts whose entire buckets fit inside a historical entry window."""
    first = math.ceil(start / HOUR) * HOUR
    stop = math.floor(start / HOUR + horizon_h) * HOUR
    return range(first, stop, HOUR)


def _local_session(day, start_h: int, end_h: int, zone: ZoneInfo) -> tuple[int, int]:
    # fold=0 makes repeated wall-clock boundaries use their first occurrence. A missing
    # spring-forward hour normalizes forward; a wholly missing session has start == end.
    end_day = day + timedelta(days=1 if end_h % 24 <= start_h else 0)
    start = int(datetime.combine(day, time(start_h), tzinfo=zone).timestamp())
    end = int(datetime.combine(end_day, time(end_h % 24), tzinfo=zone).timestamp())
    return start, end


@dataclass(frozen=True)
class ExecutionSchedule:
    decision_at: int
    buy_end_at: int
    sell_start_at: int
    sell_end_at: int
    schedule_tz: str

    @property
    def hold_h(self) -> float:
        return (self.sell_end_at - self.decision_at) / HOUR


def execution_schedule(
    now: int, horizon_h: float, start_h: int, end_h: int, tz: str
) -> ExecutionSchedule:
    """Buy while unattended, then sell during the containing or next local play session.

    Returning partway through a play session leaves only its remaining time. Endpoints are
    absolute UTC seconds, so DST changes affect the elapsed hold instead of adding fake hours.
    The configured end is exclusive; returning exactly then waits for the next session.
    """
    if not math.isfinite(horizon_h) or horizon_h <= 0:
        raise ValueError("the unattended horizon must be positive and finite")
    if not 0 <= start_h <= 23 or not 1 <= end_h <= 24:
        raise ValueError("invalid play-hour boundaries")
    zone = ZoneInfo(tz)
    # A remaining whole second expressed in hours may round just above that second.
    back = now + max(1, math.ceil(timedelta(hours=horizon_h).total_seconds()))
    day = datetime.fromtimestamp(back, zone).date()
    for offset in range(-1, 4):
        start, end = _local_session(day + timedelta(days=offset), start_h, end_h, zone)
        if end > back and end > start:
            return ExecutionSchedule(now, back, max(back, start), end, tz)
    raise ValueError("no future play interval is available")
