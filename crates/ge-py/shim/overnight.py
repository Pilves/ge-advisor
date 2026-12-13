"""Python record and argument adapters for ge_core::overnight."""

from dataclasses import dataclass
from datetime import datetime as datetime

from ge_advisor.engine._bridge import call

from ge_advisor.engine.features import HOUR


def window_hours(start: int, horizon_h: float) -> range:
    hours = call("overnight.window_hours", start, horizon_h)
    return range(hours[0], hours[-1] + HOUR, HOUR) if hours else range(0, 0, HOUR)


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
    return ExecutionSchedule(
        **call("overnight.execution_schedule", now, horizon_h, start_h, end_h, tz)
    )
