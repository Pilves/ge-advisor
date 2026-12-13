"""Python record and argument adapters for ge_core::fill."""

from collections.abc import Sequence
from functools import lru_cache

from ge_advisor.engine._bridge import call

from ge_advisor.engine.model import Bucket

TOUCH_EDGES_BP = (-100.0, -50.0, -10.0)

TOUCH_CAPTURE = (0.01, 0.05, 0.35, 0.5)


def touch_capture(pos_bp: float) -> float:
    return call("fill.touch_capture", pos_bp)


def touch_volume(recent: Sequence[Bucket], bid: int, ask: int) -> tuple[float, float]:
    return call("fill.touch_volume", recent, bid, ask)


def crossing_volume(recent: Sequence[Bucket], bid: int, ask: int) -> tuple[int, int]:
    return tuple(
        int(x) if x.is_integer() else x for x in call("fill.crossing_volume", recent, bid, ask)
    )


def window_weight(ts_list: Sequence[int], w: Sequence[float], tz: str) -> float:
    return call("fill.window_weight", ts_list, w, tz)


@lru_cache(maxsize=128)
def _future_hours(now: int, horizon_h: float, tz: str) -> tuple[float, ...]:
    return tuple(call("fill.future_hours", now, horizon_h, tz))


def future_weight(now: int, horizon_h: float, w: Sequence[float], tz: str) -> float:
    return call("fill.future_weight", now, horizon_h, w, tz)


def tod_ratio(
    recent_ts: Sequence[int], now: int, horizon_h: float, w: Sequence[float], tz: str
) -> float:
    return call("fill.tod_ratio", recent_ts, now, horizon_h, w, tz)


def flow_blend(trail: float, base: float, weight: float) -> float:
    return call("fill.flow_blend", trail, base, weight)
