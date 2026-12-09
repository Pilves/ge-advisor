"""Fixed price-trend indicators for twelve closed, chronological Wiki hourly bars."""

import numpy as np


def features(low, sell, high, buy):
    """Return per-item indicators of the funded instant-sell average, in input column order.

    Eight-step Cutler RSI uses the gains and losses of eight adjacent log returns.
    The moving-average spread is SMA(3) / SMA(8) - 1. The z-score uses the latest
    price, the eight-price mean and the population standard deviation. Each window
    must be contiguous and fully funded. A missing window produces the same indicator
    values as a flat window (RSI 50, spread and z zero), with a separate missing flag.

    The two buyer-side arrays share the hourly tape interface. The caller is responsible
    for passing only observations eligible at its forecast time.
    """
    low = np.asarray(low, dtype=float)
    if low.ndim != 2 or low.shape[0] != 12:
        raise ValueError("expected 12 chronological hourly rows and one column per item")
    if any(np.shape(side) != low.shape for side in (sell, high, buy)):
        raise ValueError("all hourly side arrays must have the same shape")

    price = low[-9:]
    volume = np.asarray(sell)[-9:]
    funded = np.isfinite(price) & (price > 0) & np.isfinite(volume) & (volume > 0)
    valid9 = funded.all(axis=0)
    valid8 = funded[-8:].all(axis=0)
    # The placeholder keeps vectorized arithmetic finite. Affected indicators use neutral values.
    price = np.where(funded, price, 1.0)
    returns = np.diff(np.log(price), axis=0)
    movement = np.abs(returns).sum(axis=0)
    gains = np.maximum(returns, 0).sum(axis=0)
    rsi = np.divide(
        100 * gains, movement, out=np.full(low.shape[1], 50.0), where=valid9 & (movement > 0)
    )

    # Center before subtracting means so that a repeated fractional price gives exact zeros.
    centered = price[-8:] - price[-1]
    mean_delta = centered.mean(axis=0)
    spread = (centered[-3:].mean(axis=0) - mean_delta) / price[-8:].mean(axis=0)
    sd = centered.std(axis=0)
    z = np.divide(-mean_delta, sd, out=np.zeros_like(sd), where=valid8 & (sd > 0))
    return {
        "ta_rsi8": rsi,
        "ta_sma3_8": np.where(valid8, spread, 0.0),
        "ta_z8": z,
        "ta_missing9": ~valid9,
        "ta_missing8": ~valid8,
    }
