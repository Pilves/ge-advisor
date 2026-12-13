"""Python record and argument adapters for ge_core::filters."""

from collections.abc import Sequence

from ge_advisor.engine._bridge import call

from ge_advisor.engine.model import Bucket, Params

FLAG_LIMIT_UNKNOWN = "buy limit unknown"

FLAG_UPDATE_WINDOW = "weekly update window"

FLAG_MARKET_MOVED = "market moved"

FLAG_SELLERS = "sellers dominated the last hour"

FLAG_EDGE_UNDER_MOVE = "margin under one 15-minute price move"

SELLERS_OFI = -0.17

EDGE_MOVES = 1.0

NO_QUOTES = "one side did not trade in the recent window"

NO_BASELINE_MIDS = "no two-sided baseline hours"

MIN_RETURNS = 24

MIN_BASELINE_COVERAGE = 0.8

MAX_BASELINE_AGE_H = 3

TRADEABLE_BOND = 13190

UNTRADEABLE_BOND = 13192


def resale_supported(item_id: int) -> str | None:
    return call("filters.resale_supported", item_id)


def baseline_coverage(observed: int, expected: int, newest_age_h: float) -> str | None:
    return call("filters.baseline_coverage", observed, expected, newest_age_h)


def persistence(n_ok: int, k: int, params: Params) -> str | None:
    return call("filters.persistence", n_ok, k, params)


def persistence_gate(n_ok: int, k: int, params: Params) -> str | None:
    return call("filters.persistence_gate", n_ok, k, params)


def recent_coverage(timestamps: tuple[int, ...] | list[int]) -> str | None:
    return call("filters.recent_coverage", timestamps)


def unit_profit_floor(profit: int, min_profit: int) -> str | None:
    return call("filters.unit_profit_floor", profit, min_profit)


def quotes(bid: int, ask: int, profit: int, min_profit: int) -> str | None:
    return call("filters.quotes", bid, ask, profit, min_profit)


def history(days: float, params: Params) -> str | None:
    return call("filters.history", days, params)


def price_anomaly(z: float, params: Params) -> str | None:
    return call("filters.price_anomaly", z, params)


def volume_spike(ratio: float | None, params: Params) -> str | None:
    return call("filters.volume_spike", ratio, params)


def spread_spike(ratio: float, params: Params) -> str | None:
    return call("filters.spread_spike", ratio, params)


def returns_count(n_low: int, n_high: int) -> str | None:
    return call("filters.returns_count", n_low, n_high)


def sellers_dominated(recent: Sequence[Bucket]) -> str | None:
    return call("filters.sellers_dominated", recent)


def _five_minute_variance(recent: Sequence[Bucket]) -> float | None:
    return call("filters.five_minute_variance", recent)


def edge_under_move(recent: Sequence[Bucket], bid: int, unit_profit: int) -> str | None:
    return call("filters.edge_under_move", recent, bid, unit_profit)


def market_moved(
    latest: tuple[int | None, int | None, int | None, int | None] | None,
    bid: int,
    ask: int,
    since: int,
) -> bool:
    return call("filters.market_moved", latest, bid, ask, since)
