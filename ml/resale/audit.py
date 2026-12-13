"""Measure prediction errors on identical funded boards under the archived manager."""

import numpy as np

from ml.merchant import compare, forward, model
from ml.resale import model as resale
from ml.roundtrip import grade, managed, selection
from ml.roundtrip.market import HOUR, STEP
from ml.roundtrip.outcomes import HORIZON


def error_stats(predicted, actual):
    difference = predicted - actual
    return {
        "mean_prediction": float(predicted.mean()),
        "bias": float(difference.mean()),
        "mae": float(np.abs(difference).mean()),
        "rmse": float(np.sqrt(np.mean(difference**2))),
    }


def assess(market, models, orders):
    """Test identical original market-only boards, with no mid-horizon replacements."""
    if orders.empty:
        return {"boards": 0}
    original, _, refits = models
    qty = orders.qty.to_numpy(dtype=np.int64)
    positions = np.arange(len(orders))
    forecasts = compare.forecasts(market, (original, None, refits), orders, positions, qty)
    terms, x = model.inputs(market, orders, positions, qty)
    predictions = {
        ("public_priority" if k == "priority" else k): (v.gp, v.hours) for k, v in forecasts.items()
    }
    for k, v in resale.estimates(refits["resale"], terms, x, qty).items():
        predictions[k] = (v.gain_gp - v.loss_gp, v.hours)
    clocks = orders.ts.to_numpy()
    stop = int(clocks.max() + HORIZON)
    if stop >= market.stop or not (market.five.seen >= stop - 30).any():
        raise ValueError("Insufficient follow-up")
    factory = managed.wrapper(market, stop)
    realized = []
    for at, group in orders.groupby("ts"):
        at = int(at)
        if at % grade.SESSION != 30:
            raise ValueError("Expected initial terms for each separately funded session")
        wallet = factory(forward.CAPITAL, forward.SLOTS, "g0b")
        wallet.place(
            at,
            [
                selection.Offer(r.item_id, r.family, r.bid, r.ask, r.qty, r.buy_limit)
                for r in group.itertuples(index=False)
            ],
        )
        for ts in range(at + STEP, at + HORIZON + STEP, STEP):
            wallet.advance(market, ts, final=ts == at + HORIZON)
        state = wallet.equity(market, at + HORIZON)
        realized.append((state["gp"], state["occupied_s"] / HOUR))
    gp, hours = np.asarray(realized).T
    return {
        "boards": len(realized),
        "orders": len(orders),
        "mean_net_gp": float(gp.mean()),
        "mean_slot_hours": float(hours.mean()),
        "models": {
            name: {
                "net_gp": error_stats(p.groupby(clocks).sum().to_numpy(), gp),
                "slot_hours": error_stats(h.groupby(clocks).sum().to_numpy(), hours),
            }
            for name, (p, h) in predictions.items()
        },
    }
