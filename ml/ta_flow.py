"""Deterministic seller-volume and market-breadth features for closed hourly Wiki bars."""

import numpy as np

FEATURES = [
    "ta_sell_persistence",
    "ta_down_volume",
    "ta_peer_breadth",
    "ta_breadth_persistence",
    "ta_persistence_missing",
    "ta_down_volume_missing",
    "ta_breadth_missing",
]


def features(low, sell, high, buy):
    """Return one feature vector per column of a 12-hour, full-market history.

    A signed imbalance is positive when instant sellers supply more units. Persistence is the
    average signed overlap of successive imbalances across the last four funded two-sided hours.
    Down-volume is the volume-weighted direction of the last three seller-price changes.
    The breadth universe requires at least eight two-sided observations in the first ten hours
    and both final hours. It measures other items' last-hour geometric-midpoint directions,
    with equal weights and at least twenty peers. Each unsupported measurement is set to zero
    and accompanied by its missingness indicator. The interaction uses the neutralized values.
    """
    low, sell, high, buy = (np.asarray(a, dtype=float) for a in (low, sell, high, buy))
    if low.ndim != 2 or low.shape[0] != 12 or any(a.shape != low.shape for a in (sell, high, buy)):
        raise ValueError("Expected four aligned arrays of shape (12, number of market items)")

    seller = np.isfinite(low) & (low > 0) & np.isfinite(sell) & (sell > 0)
    buyer = np.isfinite(high) & (high > 0) & np.isfinite(buy) & (buy > 0)
    both = seller & buyer
    persistence_known = both[-4:].all(axis=0)
    sold = sell[-4:, persistence_known]
    bought = buy[-4:, persistence_known]
    imbalance = (sold - bought) / (sold + bought)
    previous, current = imbalance[:-1], imbalance[1:]
    overlap = np.minimum(np.abs(previous), np.abs(current))
    persistence = np.zeros(low.shape[1])
    persistence[persistence_known] = np.mean(
        np.where(np.sign(previous) == np.sign(current), np.sign(current) * overlap, 0.0), axis=0
    )

    down_volume_known = seller[-4:].all(axis=0)
    prices = low[-4:, down_volume_known]
    units = sell[-3:, down_volume_known]
    down_volume = np.zeros(low.shape[1])
    down_volume[down_volume_known] = (np.sign(prices[:-1] - prices[1:]) * units).sum(
        axis=0
    ) / units.sum(axis=0)

    peer = (both[:10].sum(axis=0) >= 8) & both[-2:].all(axis=0)
    peer_move = np.zeros(low.shape[1])
    # The product of two funded prices orders their geometric means without square roots.
    midpoint_squared = low[-2:, peer] * high[-2:, peer]
    peer_move[peer] = np.sign(midpoint_squared[0] - midpoint_squared[1])
    other_count = peer.sum() - peer.astype(int)
    breadth_known = other_count >= 20
    breadth = np.divide(
        peer_move.sum() - peer_move,
        other_count,
        out=np.zeros(low.shape[1]),
        where=breadth_known,
    )

    return {
        "ta_sell_persistence": persistence,
        "ta_down_volume": down_volume,
        "ta_peer_breadth": breadth,
        "ta_breadth_persistence": breadth * persistence,
        "ta_persistence_missing": (~persistence_known).astype(float),
        "ta_down_volume_missing": (~down_volume_known).astype(float),
        "ta_breadth_missing": (~breadth_known).astype(float),
    }
