"""Settle the same filled quantity at different morning list prices for training."""

import numpy as np

from ml.morning_exit.clock import BARS, BUY, FIRST_SALE, STEP
from ml.morning_exit.ladder import net_proceeds
from ml.overnight import outcomes
from ml.roundtrip.market import BAR


def control_bars(night, item_ids):
    """Structured [120, n] bars as `outcomes.settle` builds them: late or missing bars zeroed."""
    available, rows = night.settlement()
    cols = night.column(np.asarray(item_ids, dtype=np.int64))
    bars = np.zeros((BARS, len(cols)), dtype=BAR)
    for field, source in (
        ("low", night.low),
        ("lv", night.lv),
        ("high", night.high),
        ("hv", night.hv),
    ):
        bars[field] = source[rows][:, cols]
    bars[~available] = np.zeros((), dtype=BAR)
    return bars, cols


def control(night, frame, capture):
    """The unchanged evening plan for these menu rows: `outcomes.scenario` on the night's bars."""
    if night.marks is None:
        raise ValueError("Night was read without its settlement")
    bars, cols = control_bars(night, frame.item_id.to_numpy())
    return outcomes.scenario(bars, frame, night.marks[cols], capture)


def morning(night, item_ids, bid, bought, asks, exempt, capture):
    """Outcomes for `asks` of shape [n] or [n, K]. Every returned array has the shape of `asks`.

    Positions that bought nothing are never listed: they sell nothing and occupy the buy window.
    """
    if night.marks is None:
        raise ValueError("Night was read without its settlement")
    bars, cols = control_bars(night, item_ids)
    bid = np.asarray(bid, dtype=np.int64)
    bought = np.asarray(bought, dtype=np.int64)
    asks = np.asarray(asks, dtype=np.int64)
    flat = asks.ndim == 1
    asks = asks.reshape(len(bid), -1)
    exempt = np.asarray(exempt, dtype=bool)
    mark = night.marks[cols]
    high = bars["high"][FIRST_SALE:]
    volume = bars["hv"][FIRST_SALE:]
    out = {
        k: np.empty(asks.shape, dtype=np.int64)
        for k in ("sold", "held", "realized", "loss", "gp", "occupied_s")
    }
    for k in range(asks.shape[1]):
        ask = asks[:, k]
        cumulative = np.where(high >= ask, volume, 0).cumsum(axis=0) * capture // 100
        sold = np.minimum(bought, cumulative[-1])
        held = bought - sold
        final = np.where(held > 0, BARS, (cumulative >= bought).argmax(axis=0) + BUY + 2)
        loss = held * np.maximum(0, bid - mark)
        realized = sold * (net_proceeds(ask, exempt) - bid)
        out["sold"][:, k] = sold
        out["held"][:, k] = held
        out["realized"][:, k] = realized
        out["loss"][:, k] = loss
        out["gp"][:, k] = realized - loss
        out["occupied_s"][:, k] = np.where(bought == 0, BUY, final) * STEP
    return {k: v[:, 0] if flat else v for k, v in out.items()}
