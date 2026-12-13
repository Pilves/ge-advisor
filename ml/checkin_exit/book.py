"""Price alternatives for a single listing. The inputs end before the player lists."""

from dataclasses import dataclass

import numpy as np

from ge_advisor.engine.tax import break_even_ask, net_proceeds, off_round_ask

DAY_BARS = 288
BASE = "quartile"
FIXED = (BASE, "quartile_floor", "daily_middle", "recent", "premium", "recent_floor")
PROFILES = (*FIXED, "history", "learned", "unrestricted", "safe", "above_step")
SWITCH = 0.001
# Every price-dependent column has its own direction as the ask increases.
STATIC = (
    "hours",
    "hour",
    "bid",
    "qty",
    "cost",
    "tax_exempt",
    "base_margin",
    "recent_margin",
    "daily_margin",
    "recent_low",
    "last_high",
    "last_low",
    "recent_spread",
    "daily_vs_recent",
    "high_range",
    "low_range",
    "supply",
    "demand",
    "volume_skew",
    "traded",
    "active",
    "trade_age",
    "peak",
    "above_cost",
)
RISING = ("price", "ticks", "gross_margin", "net_margin", "vs_recent", "vs_low", "vs_default")
FALLING = tuple(f"{k}_{n}" for n in (12, 72, 288) for k in ("meet", "pass", "hits", "over"))
FEATURES = (*STATIC, *RISING, *FALLING)
DIRECTION = (0,) * len(STATIC) + (1,) * len(RISING) + (-1,) * len(FALLING)


@dataclass(frozen=True)
class Book:
    choices: dict[str, int]
    prices: tuple[int, ...]
    features: np.ndarray
    returns: np.ndarray
    floor: int


def pct(values, percentage):
    if not values:
        raise ValueError("No price observations")
    return sorted(values)[(len(values) - 1) * percentage // 100]


def reference(prices, good):
    """Recent one-hour median with the same fallback windows as the morning study."""
    for size in (12, 24, 48, 96):
        values = prices[-size:][good[-size:]]
        if len(values) >= 3 or (len(values) and size == 96):
            return pct(values.tolist(), 50)
    return 0


def ladder(base, middle, high, low, bid, exempt):
    def adjust(x):
        return off_round_ask(max(1, x), exempt)

    minimum = break_even_ask(bid, exempt)
    recent = adjust(high)
    choices = {
        BASE: base,
        "quartile_floor": max(minimum, base),
        "daily_middle": middle,
        "recent": recent,
        "premium": adjust(high * 101 // 100),
        "recent_floor": max(minimum, recent),
    }
    rest = {minimum, adjust(low), adjust(high - 1), adjust(high + 1)}
    rest.update(adjust(high * n // 1000) for n in (970, 980, 990, 995, 1005, 1010, 1020, 1030))
    return choices, tuple(sorted(set(choices.values()) | rest))


def make(rows, *, base, middle, hours, hour, bid, qty, exempt):
    """Build the whole ladder from a filtered 24-hour chart, with integer price decisions."""
    if len(rows) != DAY_BARS or not 1 <= hours <= 24 or not 0 <= hour < 24:
        raise ValueError("Invalid sale horizon")
    if min(bid, qty) < 1:
        raise ValueError("Missing filled quantity or cost")
    if not base or not middle:
        return None
    h, lows_raw = rows["high"], rows["low"]
    hv, lv = rows["hv"], rows["lv"]
    valid_h, valid_l = (h >= 1) & (hv > 0), (lows_raw >= 1) & (lv > 0)
    high = reference(h.astype(np.int64), valid_h)
    low = reference(lows_raw.astype(np.int64), valid_l)
    if not high or not low:
        return None
    choices, prices = ladder(base, middle, high, low, bid, exempt)
    earnings = np.array([net_proceeds(a, exempt) - bid for a in prices], dtype=float)
    demand, supply = int(hv[valid_h].sum()), int(lv[valid_l].sum())
    highs, lows = h[valid_h], lows_raw[valid_l]
    fixed = (
        hours,
        hour,
        bid,
        qty,
        bid * qty,
        int(exempt),
        (net_proceeds(base, exempt) - bid) / bid,
        (net_proceeds(high, exempt) - bid) / bid,
        (net_proceeds(middle, exempt) - bid) / bid,
        low / bid - 1,
        highs[-1] / bid - 1,
        lows[-1] / bid - 1,
        high / low - 1,
        middle / high - 1,
        (highs.max() - highs.min()) / high,
        (lows.max() - lows.min()) / low,
        supply / qty,
        demand / qty,
        (demand - supply) / (supply + demand),
        valid_h.sum() / DAY_BARS,
        valid_h[-12:].sum() / 12,
        int(np.argmax(valid_h[::-1])),
        int(hv[valid_h].max()) / demand,
        hv[valid_h & (h >= break_even_ask(bid, exempt))].sum() / demand,
    )
    amounts = np.asarray(prices, dtype=np.int64)
    ask = amounts[:, None]
    columns = [
        amounts,
        amounts - base,
        amounts / bid - 1,
        earnings / bid,
        amounts / high - 1,
        amounts / low - 1,
        amounts / base - 1,
    ]
    for n in (12, 72, 288):
        active = valid_h[-n:]
        at = active & (h[-n:] >= ask)
        through = active & (h[-n:] > ask)
        columns.extend(
            [
                (at * hv[-n:]).sum(axis=1) / qty,
                (through * hv[-n:]).sum(axis=1) / qty,
                at.sum(axis=1) / n,
                through.sum(axis=1) / n,
            ]
        )
    features = np.empty((len(prices), len(FEATURES)), dtype=float)
    features[:, : len(STATIC)] = fixed
    features[:, len(STATIC) :] = np.column_stack(columns)
    return Book(choices, prices, features, earnings, break_even_ask(bid, exempt))


def readings(market, at, item, asof):
    """Mask a late bar even when later prices have been written into the archive."""
    from ml.roundtrip.market import HOUR, STEP

    if at % HOUR or not at <= asof <= at + STEP:
        raise ValueError("Use the receipt time at this visit")
    grid = market.five
    stop = grid.index(at)
    if not DAY_BARS <= stop <= len(grid.seen):
        raise ValueError("Require one day of closed bars")
    idx = slice(stop - DAY_BARS, stop)
    seen = grid.seen[idx]
    valid = (seen > 0) & (seen < asof)
    arr = grid.bars[idx, market.index[item]].copy()
    arr[~valid] = np.zeros((), dtype=arr.dtype)
    return arr, int(seen[valid].max(initial=0))


def pick(book, sold, loss, bid):
    """Switch only when the expected net improvement clears the position-cost threshold."""
    if not (len(sold) == len(loss) == len(book.prices)):
        raise ValueError("Estimate every distinct price once")
    sold = np.clip(np.asarray(sold, dtype=float), 0, 1)
    loss = np.clip(np.asarray(loss, dtype=float), 0, 1)
    if (np.diff(sold) > 1e-10).any() or (np.diff(loss) < -1e-10).any():
        raise ValueError("A predicted price direction reversed")
    value = sold * (book.returns / bid) - loss
    if not np.isfinite(value).all():
        raise ValueError("Non-finite sale estimate")
    prior = book.choices[BASE]
    base = book.prices.index(prior)
    best = int(value.argmax())
    selected = best if value[best] - value[base] > SWITCH else base
    return {
        "learned": book.prices[selected],
        "unrestricted": book.prices[best],
        "safe": max(book.prices[selected], book.floor),
        "above_step": book.prices[selected] if bid >= 50 else prior,
    }
