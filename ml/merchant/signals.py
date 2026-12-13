"""Evidence visible to a flipper comparing a quote with the two sides of the tape.

All price thresholds are whole GP. On an average-price bar we round buys up and
sales down. A qualifying bar is evidence of activity, never a promised fill.
"""

import numpy as np
import pandas as pd

from ml.roundtrip.features import history
from ml.roundtrip.market import BAR
from ml.roundtrip.outcomes import net
from ml.roundtrip.wallet import EXEMPT

CHART = (
    "tick_room",
    "low_drift",
    "high_drift",
    "joint_decline",
    "one_sided_spike",
    "rebound",
    "flow_change",
    "recent_pressure",
    "market_slide",
    "relative_slide",
    "free_exit_bars",
    "profit_bars",
    "half_edge_bars",
    "exit_concentration",
    "exit_floor",
    "exit_median",
    "below_floor",
    "clean_retests",
    "stranded_retests",
    "no_print_after_touch",
    "loss_after_touch",
    "gap_after_touch",
    "relief_after_touch",
    "daily_bid_percentile",
    "daily_exit_share",
    "daily_buy_hours",
    "daily_sell_hours",
    "daily_sell_runs",
    "daily_low_room",
    "daily_high_room",
    "daily_range_edge",
    "daily_breakout",
    "weekly_bid_percentile",
    "weekly_exit_share",
    "weekly_low_move",
    "weekly_high_move",
    "prior_days_with_both",
    "same_hour_edge",
    "same_hour_days",
)
# These depths are computed once per quote. Only the relative quantities enter the model.
DEPTHS = ("entry", "target", "fallback", "rebound")
SIZE = tuple(f"depth_{k}" for k in DEPTHS) + ("cycle_pressure", "rescue_pressure")
FIELDS = CHART + SIZE


def _hourly(market, frame):
    """Fixed calendar slots retain gaps and the prior days' UTC phase."""
    grid = market.hour
    ts = frame.ts.to_numpy(dtype=np.int64)
    positions = grid.index(ts)[:, None] - np.arange(168, 0, -1)
    if positions.min() < 0 or positions.max() >= len(grid.seen):
        raise ValueError("Expected a week of hourly history before each quote")
    items = np.fromiter((market.index[i] for i in frame.item_id), dtype=int)
    seen = grid.seen[positions]
    valid = (seen > 0) & (seen < ts[:, None])
    if market.as_of is None:
        bars = grid.bars[positions, items[:, None]]
        bars[~valid] = np.zeros((), dtype=BAR)
        return bars
    if not (ts == market.as_of).all():
        raise ValueError("The checkpoint is restricted to one decision")
    # Single-decision checkpoints defer hourly columns until their IDs are known.
    bars = np.zeros(positions.shape, dtype=BAR)
    if valid[0].any():
        lookup = market.hourly(positions[0, valid[0]], np.unique(items).tolist())
        bars[:, valid[0]] = np.stack([lookup[item] for item in items])
    return bars


def _quantile(points, present, denominator=2):
    """Lower order statistic, retaining integer GP at even sample sizes."""
    counts = present.sum(axis=1)
    values = np.sort(np.where(present, points, np.iinfo(np.int64).max), axis=1)
    picked = values[np.arange(len(points)), (counts - 1).clip(min=0) // denominator]
    return np.where(counts > 0, picked, 0)


def _depth(volume):
    return volume.sum(axis=1) - volume.max(axis=1)


def _direction(prices, traded, old, new, unit):
    a = _quantile(prices[:, old], traded[:, old])
    b = _quantile(prices[:, new], traded[:, new])
    return np.where((a > 0) & (b > 0), (b - a) / unit, 0)


def _flow(bars):
    buy = bars["hv"].sum(axis=1)
    sell = bars["lv"].sum(axis=1)
    return (buy - sell) / np.maximum(1, buy + sell)


def _breadth(market, ts):
    """Fraction of liquid peers with both sides falling in consecutive 15m windows."""
    grid = market.five
    stamps, inverse = np.unique(ts, return_inverse=True)
    by_stamp = np.zeros(len(stamps))
    catalogue = None
    for i, t in enumerate(stamps):
        stamp, entries = market.catalogue(int(t))
        if stamp != catalogue:
            catalogue = stamp
            items = np.fromiter((market.index[e[0]] for e in entries), dtype=int)
        idx = grid.index(t) - np.arange(6, 0, -1)
        if idx.min() < 0 or idx.max() >= len(grid.seen):
            raise ValueError("Missing breadth window")
        visible = (grid.seen[idx] > 0) & (grid.seen[idx] < t)
        if not visible.any() or not items.size:
            continue
        bars = grid.bars[idx[:, None], items]
        both = np.ones(items.size, dtype=bool)
        falling = both.copy()
        for price, volume in (("low", "lv"), ("high", "hv")):
            present = (bars[volume] > 0) & visible[:, None]
            counts = present.reshape(2, 3, -1).sum(axis=1)
            totals = np.where(present, bars[price], 0).reshape(2, 3, -1).sum(axis=1)
            both &= (counts >= 2).all(axis=0)
            falling &= totals[1] * counts[0] < totals[0] * counts[1]
        if both.any():
            by_stamp[i] = falling[both].mean()
    return by_stamp[inverse]


def _range(bars, bid, ask, edge, exempt):
    """Daily and weekly support at the proposed terms and in this UTC hour."""
    low = np.ceil(bars["low"]).astype(np.int64)
    high = net(bars["high"].astype(np.int64), exempt[:, None])
    offered, wanted = bars["lv"] > 0, bars["hv"] > 0
    cheap = (low <= bid[:, None]) & offered
    clears = (high > bid[:, None]) & wanted
    target = (bars["high"] >= ask[:, None]) & wanted
    stats = {}
    for period, k in (("daily", 24), ("weekly", 168)):
        stats[f"{period}_bid_percentile"] = cheap[:, -k:].sum(axis=1) / np.maximum(
            1, offered[:, -k:].sum(axis=1)
        )
        stats[f"{period}_exit_share"] = clears[:, -k:].sum(axis=1) / np.maximum(
            1, wanted[:, -k:].sum(axis=1)
        )
    floor = _quantile(low[:, -24:], offered[:, -24:], 4)
    exit_price = _quantile(high[:, -24:], wanted[:, -24:])
    stats["daily_buy_hours"] = cheap[:, -24:].sum(axis=1)
    stats["daily_sell_hours"] = target[:, -24:].sum(axis=1)
    stats["daily_sell_runs"] = target[:, -24].astype(int) + (
        target[:, -23:] & ~target[:, -24:-1]
    ).sum(axis=1)
    stats["weekly_low_move"] = _direction(low, offered, slice(None, -24), slice(-24, None), edge)
    stats["weekly_high_move"] = _direction(high, wanted, slice(None, -24), slice(-24, None), edge)
    stats["daily_low_room"] = np.where(floor, (floor - bid) / edge, 0)
    stats["daily_high_room"] = np.where(exit_price, (exit_price - bid) / edge, 0)
    stats["daily_range_edge"] = np.where(
        (floor > 0) & (exit_price > 0), (exit_price - floor) / edge, 0
    )
    stats["daily_breakout"] = _direction(low, offered, slice(-24, -6), slice(-6, None), edge)

    def by_day(x):
        return x.reshape(len(x), 7, 24).any(axis=2)

    stats["prior_days_with_both"] = (by_day(cheap) & by_day(clears)).sum(axis=1)
    # First hour of each 24h block is the hour about to start, one to seven days ago.
    historical = _quantile(high[:, ::24], wanted[:, ::24])
    stats["same_hour_edge"] = np.where(historical, (historical - bid) / edge, 0)
    stats["same_hour_days"] = wanted[:, ::24].sum(axis=1)
    return stats


def _after_touch(bars, visible, bid, edge, exempt):
    """Test adverse selection on earlier bids under a fixed quarter-hour deadline.

    Skip the first bar after a touch for reaction time. An absent market receipt
    censors the event. An observed market with no item buyers is a separate outcome.
    """
    eligible = (bars["lv"][:, :-3] > 0) & (bars["low"][:, :-3] <= bid[:, None])
    eligible &= visible[:, 2:-1] & visible[:, 3:]
    high = np.where(bars["hv"] > 0, bars["high"], 0).astype(np.int64)
    best = net(np.maximum(high[:, 2:-1], high[:, 3:]), exempt[:, None])
    supported = eligible & (best > 0)
    den = np.maximum(1, supported.sum(axis=1))
    gap = np.where(supported, bid[:, None] - best, 0)
    return {
        "no_print_after_touch": (eligible & ~supported).sum(axis=1)
        / np.maximum(1, eligible.sum(axis=1)),
        "loss_after_touch": (gap > 0).sum(axis=1) / den,
        "gap_after_touch": np.maximum(0, gap).sum(axis=1) / den / edge,
        "relief_after_touch": (gap < 0).sum(axis=1) / den,
    }


def evidence(market, frame):
    """One row per menu item with neither future path information nor item codes."""
    if frame.empty:
        raise ValueError("No quotes supplied")
    bid, ask, edge = (frame[k].to_numpy(dtype=np.int64) for k in ("bid", "ask", "unit_profit"))
    exempt = frame.item_id.isin(EXEMPT).to_numpy()
    if (bid <= 0).any() or (edge <= 0).any() or not np.array_equal(net(ask, exempt) - bid, edge):
        raise ValueError("Expected exact after-tax trade terms")
    past, visible = history(market, frame, 72)
    bars = past[:, -24:]
    low = np.ceil(bars["low"]).astype(np.int64)
    high = net(bars["high"].astype(np.int64), exempt[:, None])
    lv, hv = bars["lv"], bars["hv"]
    traded_low, traded_high = lv > 0, hv > 0
    cheap = np.where(low <= bid[:, None], lv, 0)
    target = np.where(bars["high"] >= ask[:, None], hv, 0)
    cushion = high - bid[:, None]
    fallback = np.where(cushion > 0, hv, 0)
    recent, preceding = slice(-3, None), slice(-12, -3)
    low_move = _direction(low, traded_low, preceding, recent, edge)
    high_move = _direction(high, traded_high, preceding, recent, edge)
    pre_drop = _direction(low, traded_low, slice(None, -12), preceding, edge)
    pressure = _flow(bars[:, recent])
    breadth = _breadth(market, frame.ts.to_numpy())
    buyers = fallback[:, -12:]
    v = buyers.sum(axis=1)
    base = _quantile(high[:, -12:], traded_high[:, -12:], 4)
    median = _quantile(high[:, -12:], traded_high[:, -12:])
    # Four disjoint half-hour tests. Count only lows followed by later, profitable
    # buyer activity after at least one full reaction interval. A lower ask is allowed.
    entry = cheap.reshape(len(frame), 4, 6)[:, :, :2].sum(axis=2)
    exit_flow = fallback.reshape(len(frame), 4, 6)[:, :, 3:].sum(axis=2)
    complete = visible[:, -24:].reshape(len(frame), 4, 6).all(axis=2)
    entry = np.where(complete, entry, 0)
    pairs = np.minimum(entry, exit_flow)
    stats = {
        "tick_room": (net(ask - 1, exempt) - bid - 1) / edge,
        "low_drift": low_move,
        "high_drift": high_move,
        "joint_decline": np.maximum(0, -np.maximum(low_move, high_move)),
        "one_sided_spike": np.maximum(0, high_move) - np.maximum(0, low_move),
        "rebound": np.maximum(0, np.minimum(-pre_drop, np.minimum(low_move, high_move))),
        "flow_change": pressure - _flow(bars[:, preceding]),
        "recent_pressure": pressure,
        "market_slide": breadth,
        "relative_slide": ((low_move < 0) & (high_move < 0)).astype(float) - breadth,
        "free_exit_bars": ((cushion[:, -12:] >= 0) & traded_high[:, -12:]).sum(axis=1),
        "profit_bars": (buyers > 0).sum(axis=1),
        "half_edge_bars": ((2 * cushion[:, -12:] >= edge[:, None]) & traded_high[:, -12:]).sum(
            axis=1
        ),
        "exit_concentration": buyers.max(axis=1) / np.maximum(1, v),
        "exit_floor": np.where(base, (base - bid) / edge, 0),
        "exit_median": np.where(median, (median - bid) / edge, 0),
        "below_floor": ((cushion[:, -12:] < 0) & traded_high[:, -12:]).sum(axis=1),
        "clean_retests": (pairs > 0).sum(axis=1),
        "stranded_retests": ((entry > 0) & (exit_flow == 0)).sum(axis=1),
        **_after_touch(past, visible, bid, edge, exempt),
        **_range(_hourly(market, frame), bid, ask, edge, exempt),
        "entry": _depth(cheap[:, -12:]),
        "target": _depth(target[:, -12:]),
        "fallback": _depth(buyers),
        "rebound_units": _depth(pairs),
    }
    return pd.DataFrame(stats)


def design(prior, qty):
    """Size against recurring capacity on both legs with the largest bucket removed."""
    qty = np.asarray(qty)
    if qty.shape != (len(prior),) or qty.dtype.kind not in "iu" or (qty <= 0).any():
        raise ValueError("Expected a positive whole stack for each quote")
    depth = {
        k: prior[k if k != "rebound" else "rebound_units"].to_numpy(dtype=float) for k in DEPTHS
    }
    x = {f"depth_{k}": np.log1p(v / qty) for k, v in depth.items()}
    for k, leg in (("cycle_pressure", "target"), ("rescue_pressure", "fallback")):
        # A one-unit pseudocount bounds pressure on a side with no repeating flow.
        x[k] = np.log1p(qty / (1 + depth["entry"]) + qty / (1 + depth[leg]))
    result = pd.concat([prior.loc[:, list(CHART)].reset_index(drop=True), pd.DataFrame(x)], axis=1)
    if tuple(result) != FIELDS or not np.isfinite(result.to_numpy()).all():
        raise ValueError("Invalid trader evidence")
    return result
