"""Build inputs for an ask at 04:00 UTC.

The filled count comes from the order at cancellation. Public prices have a separate
strict receipt deadline, including the seven preceding evenings.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from ml.morning_exit.clock import BARS, BUY, DAY, FIRST_SALE, HISTORY_DAYS, SLOTS, STEP, visible
from ml.morning_exit.ladder import LEVELS, ladder, net_proceeds, reference

# The evening menu's inputs (`ml.overnight.menu.INPUTS`) without the calendar field.
PLAN = (
    "depth",
    "bid",
    "unit_profit",
    "margin",
    "qty",
    "spend_share",
    "limit_share",
    "hourly_buy_vol",
    "hourly_sell_vol",
    "buy_load",
    "sell_load",
    "gp_per_day_7d",
    "two_sided_share_7d",
    "known_hours_7d",
    "z_7d",
    "volume_spike",
    "evening_hours",
    "native_score",
    "native_frequency",
    "nights_used",
    "quoted_spread",
    "recent_low_move",
    "recent_high_move",
    "recent_low_share",
    "recent_high_share",
    "reach",
    "repeat_reach",
    "paired",
    "exit_support",
    "buy_share",
    "both_share",
    "without_best_share",
    "unmatched_share",
    "bad_mark",
    "average_markdown",
)
FILL = ("f_fill", "f_cost_share", "f_limit_share")
PATH = (
    "o_seen",
    "o_hi_prints_1h",
    "o_hi_prints_8h",
    "o_lo_prints_8h",
    "o_ref_window",
    "o_low_missing",
    "o_h_rel_plan",
    "o_refresh_margin",
    "o_l_rel_bid",
    "o_spread",
    "o_trend_8h",
    "o_trend_2h",
    "o_min_low_rel_bid",
    "o_max_high_rel",
    "o_high_iqr",
    "o_cross_bars",
    "o_cross_last_age",
    "o_cross_first_age",
    "o_cross_recent",
    "o_hv_ratio",
    "o_lv_ratio",
    "o_hv_ratio_2h",
    "o_imbalance",
    "o_stack_hours",
    "o_stack_vs_2h",
)
EARLIER = ("h_days", "h_drift_med", "h_drift_min", "h_morn_hv_stack", "h_morn_hv_ratio")
MARKET = ("m_trend_med", "m_trend_p10", "m_cross_share", "m_hv_ratio_med")
ASK = (
    "c_rel_ref",
    "c_rel_plan",
    "c_margin",
    "c_pos_spread",
    "c_cross_1h",
    "c_cross_2h",
    "c_cross_8h",
    "c_vol_2h",
    "c_vol_8h",
    "c_hist_cross",
    "c_hist_vol",
    "c_hist_days_any",
)
PRIMARY = (*PLAN, *FILL, *PATH, *EARLIER, *MARKET, *ASK)
# Only the disclosed exploratory variants read these.
EXTRA = (
    "x_own_share",
    "o_stack_hours_q",
    "o_stack_vs_2h_q",
    "h_morn_hv_stack_q",
    "c_vol_2h_q",
    "c_vol_8h_q",
    "c_hist_vol_q",
)
ALL = (*PRIMARY, *EXTRA)
# Direction of each ask-dependent input as the ask rises, for the monotone constraints.
RISING = ("c_rel_ref", "c_rel_plan", "c_margin", "c_pos_spread")
FALLING = (
    "c_cross_1h",
    "c_cross_2h",
    "c_cross_8h",
    "c_vol_2h",
    "c_vol_8h",
    "c_hist_cross",
    "c_hist_vol",
    "c_hist_days_any",
    "c_vol_2h_q",
    "c_vol_8h_q",
    "c_hist_vol_q",
)
RATIO_CAP = 1e3
STACK_CAP = 1e4
NO_CROSSING = 2.0  # age sentinel when no visible bar reached the bid
SALE_HOURS = (BARS - FIRST_SALE) * STEP / 3600


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return function(*args, **kwargs)


def _or_zero(values):
    return np.where(np.isfinite(values), values, 0.0)


def _clock(night, back):
    """Bars 0..119 of the evening `back` days earlier, as seen at today's decision.

    Returns (high[120, m], low[120, m], hv[120, m], lv[120, m], seen[120]) with NaN prices and
    zero volume wherever a bar is absent, not yet visible, or printed nothing on that side.
    """
    if not len(night.starts):
        raise ValueError("The night holds no bars")
    want = night.at - back * DAY + np.arange(BARS) * STEP
    order = np.argsort(night.starts, kind="stable")
    rows = order[np.minimum(np.searchsorted(night.starts[order], want), len(order) - 1)]
    seen = (night.starts[rows] == want) & visible(
        night.starts[rows], night.receipts[rows], night.at
    )
    hv = np.where(seen[:, None], night.hv[rows], 0)
    lv = np.where(seen[:, None], night.lv[rows], 0)
    high = np.where((hv > 0) & (night.high[rows] > 0), night.high[rows], np.nan)
    low = np.where((lv > 0) & (night.low[rows] > 0), night.low[rows], np.nan)
    return high, low, hv, lv, seen


@dataclass(frozen=True)
class State:
    """Per-item market observations at the decision."""

    seen: np.ndarray  # [96] visible bars before 04:00
    high: np.ndarray  # [96, m] NaN without a visible print
    low: np.ndarray  # [96, m]
    hv: np.ndarray  # [96, m]
    lv: np.ndarray  # [96, m]
    high_ref: np.ndarray  # [m] H, NaN when nothing printed
    high_window: np.ndarray  # [m] hours used for H, 0 when none
    low_ref: np.ndarray  # [m] L, NaN when nothing printed
    trend_8h: np.ndarray  # [m] NaN when undefined
    trend_2h: np.ndarray  # [m]
    # Per earlier day: (morning highs over that day's H [23, m], volume [23, m], has H [m]).
    earlier: tuple


def state(night):
    high, low, hv, lv, seen = (a[:BUY] for a in _clock(night, 0))
    high_ref, high_window = reference(high)
    low_ref, _ = reference(low)
    start = _quiet(np.nanmedian, high[:24], axis=0)
    last = _quiet(np.nanmedian, high[BUY - 12 :], axis=0)
    before = _quiet(np.nanmedian, high[BUY - 36 : BUY - 12], axis=0)
    earlier = []
    for back in range(1, HISTORY_DAYS + 1):
        h, _, v, _, s = _clock(night, back)
        if not s.any():
            continue
        past = h[:BUY].copy()
        past[BUY - 1] = np.nan  # that day's 03:55 bar was not visible at its own 04:00
        ref, _ = reference(past)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = h[FIRST_SALE:] / ref
        earlier.append((ratio, v[FIRST_SALE:], ~np.isnan(ref)))
    with np.errstate(invalid="ignore", divide="ignore"):
        trend_8h = high_ref / start - 1
        trend_2h = last / before - 1
    return State(
        seen, high, low, hv, lv, high_ref, high_window, low_ref, trend_8h, trend_2h, tuple(earlier)
    )


@dataclass(frozen=True)
class Table:
    """The ladder of each position and the inputs of every level."""

    asks: np.ndarray  # [n, K] integer GP
    valid: np.ndarray  # [n, K] the level's reference exists
    distinct: np.ndarray  # [n, K] first occurrence of that price
    margin: np.ndarray  # [n, K] exact (net proceeds - bid) / bid
    x: np.ndarray  # [n, K, F] finite, rounded to single precision
    names: tuple = ALL

    def columns(self, names):
        return self.x[:, :, [self.names.index(k) for k in names]]


def _market_state(st, night, menu):
    """Breadth of the overnight move across the evening menu's items (their 5% bids)."""
    rows = menu.loc[menu.depth == 5].drop_duplicates("item_id")
    cols = night.column(rows.item_id.to_numpy(dtype=np.int64))
    trend = st.trend_8h[cols]
    trend = trend[np.isfinite(trend)]
    reached = (st.low[:, cols] <= rows.bid.to_numpy(dtype=np.int64)).any(axis=0)
    volume = st.hv[:, cols].sum(axis=0) / (
        8 * np.maximum(rows.hourly_sell_vol.to_numpy(float), 1e-9)
    )
    return dict(
        m_trend_med=float(np.median(trend)) if len(trend) else 0.0,
        m_trend_p10=float(np.quantile(trend, 0.1)) if len(trend) else 0.0,
        m_cross_share=float(reached.mean()) if len(rows) else 0.0,
        m_hv_ratio_med=float(np.minimum(np.median(volume), RATIO_CAP)) if len(rows) else 0.0,
    )


def build(offers, bought, night, menu, exempt, st=None):
    """Ladder and inputs for each offer.

    `offers` are menu rows (one per position), `bought` the units each had filled when the
    bids were cancelled, `menu` the whole evening menu, `exempt` the tax-exempt item ids.
    """
    st = state(night) if st is None else st
    n = len(offers)
    item = offers.item_id.to_numpy(dtype=np.int64)
    cols = night.column(item)
    bid = offers.bid.to_numpy(dtype=np.int64)
    planned = offers.ask.to_numpy(dtype=np.int64)
    qty = offers.qty.to_numpy(dtype=np.int64)
    bought = np.asarray(bought, dtype=np.int64)
    if bought.shape != (n,) or (bought < 0).any() or (bought > qty).any():
        raise ValueError("Filled units must lie between zero and the offered quantity")
    free = np.isin(item, np.fromiter(exempt, dtype=np.int64, count=len(exempt)))
    sell_vol = np.maximum(offers.hourly_sell_vol.to_numpy(float), 1e-9)
    buy_vol = np.maximum(offers.hourly_buy_vol.to_numpy(float), 1e-9)
    stack = np.maximum(bought, 1).astype(float)
    order = np.maximum(qty, 1).astype(float)

    high, low, hv, lv = st.high[:, cols], st.low[:, cols], st.hv[:, cols], st.lv[:, cols]
    high_ref, low_ref = st.high_ref[cols], st.low_ref[cols]
    asks, valid, distinct = ladder(high_ref, low_ref, planned, bid, free)
    href = np.where(np.isnan(high_ref), planned, high_ref)
    lref = np.where(np.isnan(low_ref), href, low_ref)

    f = {name: offers[name].to_numpy(dtype=float) for name in PLAN}
    f["f_fill"] = bought / order
    f["f_cost_share"] = bought * bid / (offers.capital.to_numpy(dtype=np.int64) // SLOTS)
    f["f_limit_share"] = bought / np.maximum(offers.buy_limit.to_numpy(dtype=float), 1)

    prints = ~np.isnan(high)
    f["o_seen"] = np.full(n, st.seen.sum() / (BUY - 1))
    f["o_hi_prints_1h"] = prints[BUY - 12 :].sum(axis=0) / 11
    f["o_hi_prints_8h"] = prints.sum(axis=0) / (BUY - 1)
    f["o_lo_prints_8h"] = (~np.isnan(low)).sum(axis=0) / (BUY - 1)
    f["o_ref_window"] = st.high_window[cols]
    f["o_low_missing"] = np.isnan(low_ref).astype(float)
    f["o_h_rel_plan"] = href / planned - 1
    refresh = asks[:, LEVELS.index("refresh")]
    f["o_refresh_margin"] = (net_proceeds(refresh, free) - bid) / bid
    f["o_l_rel_bid"] = lref / bid - 1
    f["o_spread"] = href / lref - 1
    f["o_trend_8h"] = _or_zero(st.trend_8h[cols])
    f["o_trend_2h"] = _or_zero(st.trend_2h[cols])
    deepest = np.where(np.isnan(low), np.inf, low).min(axis=0)
    f["o_min_low_rel_bid"] = np.where(np.isfinite(deepest), deepest / bid - 1, 0.0)
    top = np.where(prints, high, -np.inf).max(axis=0)
    f["o_max_high_rel"] = np.where(np.isfinite(top), top / href - 1, 0.0)
    q75, q25 = _quiet(np.nanpercentile, high, [75, 25], axis=0)
    f["o_high_iqr"] = _or_zero((q75 - q25) / href)

    reached = low <= bid  # NaN compares false: no visible print, no crossing
    count = reached.sum(axis=0)
    some = count > 0
    last = BUY - 1 - reached[::-1].argmax(axis=0)
    first = reached.argmax(axis=0)
    f["o_cross_bars"] = count / (BUY - 1)
    f["o_cross_last_age"] = np.where(some, (BUY - 1 - last) / (BUY - 1), NO_CROSSING)
    f["o_cross_first_age"] = np.where(some, (BUY - 1 - first) / (BUY - 1), NO_CROSSING)
    f["o_cross_recent"] = reached[BUY - 24 :].sum(axis=0) / np.maximum(count, 1)
    hv_8h, lv_8h, hv_2h = hv.sum(axis=0), lv.sum(axis=0), hv[BUY - 24 :].sum(axis=0)
    f["o_hv_ratio"] = np.minimum(hv_8h / (8 * sell_vol), RATIO_CAP)
    f["o_lv_ratio"] = np.minimum(lv_8h / (8 * buy_vol), RATIO_CAP)
    f["o_hv_ratio_2h"] = np.minimum(hv_2h / (2 * sell_vol), RATIO_CAP)
    f["o_imbalance"] = np.where(hv_8h + lv_8h > 0, hv_8h / np.maximum(hv_8h + lv_8h, 1), 0.5)
    for suffix, size in (("", stack), ("_q", order)):
        f["o_stack_hours" + suffix] = np.minimum(size / sell_vol, STACK_CAP)
        f["o_stack_vs_2h" + suffix] = np.minimum(size / np.maximum(hv_2h, 1), STACK_CAP)
    crossing_volume = np.where(reached, lv, 0).sum(axis=0)
    f["x_own_share"] = np.clip(bought / np.maximum(crossing_volume, 1), 0, 5)

    # Earlier days at the same clock, each measured against its own pre-04:00 reference.
    days = len(st.earlier)
    drift = np.full((max(days, 1), n), np.nan)
    morning_volume = np.full((max(days, 1), n), np.nan)
    for d, (ratio, volume, _) in enumerate(st.earlier):
        r = ratio[:, cols]
        printed = ~np.isnan(r)
        drift[d] = np.where(printed.any(axis=0), _quiet(np.nanmedian, r, axis=0) - 1, np.nan)
        morning_volume[d] = volume[:, cols].sum(axis=0)
    usable = ~np.isnan(drift)
    f["h_days"] = usable.sum(axis=0) / HISTORY_DAYS
    f["h_drift_med"] = _or_zero(_quiet(np.nanmedian, drift, axis=0))
    f["h_drift_min"] = _or_zero(_quiet(np.nanmin, drift, axis=0))
    typical = _or_zero(_quiet(np.nanmedian, morning_volume, axis=0))
    f["h_morn_hv_stack"] = np.minimum(typical / stack, RATIO_CAP)
    f["h_morn_hv_stack_q"] = np.minimum(typical / order, RATIO_CAP)
    f["h_morn_hv_ratio"] = np.minimum(typical / (SALE_HOURS * sell_vol), RATIO_CAP)

    f.update({k: np.full(n, v) for k, v in _market_state(st, night, menu).items()})

    levels = asks.shape[1]
    c = {}
    c["c_rel_ref"] = np.clip(asks / href[:, None] - 1, -0.99, 10)
    c["c_rel_plan"] = np.clip(asks / planned[:, None] - 1, -0.99, 10)
    c["c_margin"] = (net_proceeds(asks, free[:, None]) - bid[:, None]) / bid[:, None]
    width = np.maximum(np.maximum(href - lref, 0.005 * href), 1.0)
    c["c_pos_spread"] = np.clip((asks - lref[:, None]) / width[:, None], -10, 10)
    for name, bars in (("1h", 12), ("2h", 24), ("8h", BUY)):
        over = high[BUY - bars :, :, None] >= asks[None, :, :]  # NaN compares false
        seen = np.maximum(prints[BUY - bars :].sum(axis=0), 1)
        c[f"c_cross_{name}"] = over.sum(axis=0) / seen[:, None]
        if name != "1h":
            compatible = (over * hv[BUY - bars :, :, None]).sum(axis=0)
            c[f"c_vol_{name}"] = np.minimum(compatible / stack[:, None], RATIO_CAP)
            c[f"c_vol_{name}_q"] = np.minimum(compatible / order[:, None], RATIO_CAP)
    relative = asks / href[:, None]
    share = np.full((max(days, 1), n, levels), np.nan)
    compatible = np.full((max(days, 1), n, levels), np.nan)
    any_cross = np.full((max(days, 1), n, levels), np.nan)
    for d, (ratio, volume, has_ref) in enumerate(st.earlier):
        r = ratio[:, cols]
        over = r[:, :, None] >= relative[None, :, :]
        printed = (~np.isnan(r)).sum(axis=0)
        known = has_ref[cols]
        share[d] = np.where(
            (printed > 0)[:, None], over.sum(axis=0) / np.maximum(printed, 1)[:, None], np.nan
        )
        compatible[d] = np.where(
            known[:, None], (over * volume[:, cols][:, :, None]).sum(axis=0), np.nan
        )
        any_cross[d] = np.where(known[:, None], over.any(axis=0), np.nan)
    c["c_hist_cross"] = _or_zero(_quiet(np.nanmean, share, axis=0))
    typical = _or_zero(_quiet(np.nanmedian, compatible, axis=0))
    c["c_hist_vol"] = np.minimum(typical / stack[:, None], RATIO_CAP)
    c["c_hist_vol_q"] = np.minimum(typical / order[:, None], RATIO_CAP)
    c["c_hist_days_any"] = _or_zero(_quiet(np.nanmean, any_cross, axis=0))

    x = np.empty((n, levels, len(ALL)))
    for j, name in enumerate(ALL):
        x[:, :, j] = c[name] if name in c else f[name][:, None]
    # One canonical precision, so cached training rows and a fresh quote split identically.
    x = x.astype(np.float32).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite morning inputs")
    return Table(asks, valid, distinct, c["c_margin"], x)
