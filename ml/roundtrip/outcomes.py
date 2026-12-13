"""Two-hour after-tax results for historical orders. Only this module reads future bars."""

import numpy as np
import pandas as pd

from ge_advisor import reference_data
from ge_advisor.engine.tax import TAX_CAP, TAX_RATE_PERCENT
from ml.roundtrip.features import history
from ml.roundtrip.liquidity import accessible, queue
from ml.roundtrip.market import STEP

HORIZON = 24 * STEP
BID_BARS = 3
# Exact touches only. The participation assumptions apply to qualifying public volume.
CAPTURES = (10, 25, 50)


def net(prices, exempt):
    tax = np.minimum(TAX_CAP, prices * TAX_RATE_PERCENT // 100)
    return prices - np.where(exempt, 0, tax)


def scenario(bars, bid, ask, qty, capture):
    """A fixed bid on three future whole bars, one reaction bar, then the quoted ask.

    Cumulative integer rounding allows e.g. two qualifying five-unit prints at 10% to
    supply one unit. No purchase means no sale, even when the buyer side was active.
    """
    low = np.where(bars["low"][:, :BID_BARS] <= bid[:, None], bars["lv"][:, :BID_BARS], 0)
    bought_path = np.cumsum(low, axis=1) * capture // 100
    bought = np.minimum(qty, bought_path[:, -1])
    filled = bought_path >= qty[:, None]
    last_bid = np.where(filled.any(axis=1), filled.argmax(axis=1), BID_BARS - 1)
    ages = np.arange(bars.shape[1])
    selling = (ages >= last_bid[:, None] + 2) & (bars["high"] >= ask[:, None])
    sold_path = np.cumsum(np.where(selling, bars["hv"], 0), axis=1) * capture // 100
    sold = np.minimum(sold_path[:, -1], bought)
    # First eligible outcome starts one interval *after* the placement bucket.
    last_sell = np.where(sold == bought, (sold_path >= bought[:, None]).argmax(axis=1), ages[-1])
    duration = (np.where(bought > 0, last_sell, last_bid) + 2) * STEP
    return bought, sold, duration


def _arrival(past, bars, limits, buy, starts, scale, elapsed):
    p, v = ("low", "lv") if buy else ("high", "hv")
    prior = accessible(past[p], past[v], limits, buy)
    ahead = queue(past[p], past[v], limits, buy, prior)
    volume = bars[v].copy()
    if buy:
        # Only the fraction after placement can trade in the opening bucket.
        volume[:, 0] = volume[:, 0] * (STEP - elapsed) // STEP
    flow = accessible(bars[p], volume, limits, buy)
    flow[np.arange(flow.shape[1]) < starts[:, None]] = 0
    before = np.cumsum(flow, axis=1) - flow
    eligible = np.maximum(0, flow - np.maximum(0, ahead[:, None] - before))
    factor = np.where(limits < 1000, 0.5, 1.0) * scale
    return np.cumsum(np.floor(eligible * factor[:, None]).astype(np.int64), axis=1)


def queued(past, bars, bid, ask, qty, elapsed, scale):
    """Rest empty bids for ten minutes. Give partial buys two more intervals.

    The first possible sale follows a full reaction bucket. Each side pays its
    issue-time queue once. The limit prices remain fixed throughout this label.
    """
    starts = np.zeros(len(bid), dtype=np.int64)
    path = _arrival(past, bars[:, :4], bid, True, starts, scale, elapsed)
    full = path >= qty[:, None]
    last_bid = np.where(path[:, 1] == 0, 1, np.where(full.any(axis=1), full.argmax(axis=1), 3))
    bought = np.minimum(qty, path[np.arange(len(bid)), last_bid])
    sales = _arrival(past, bars, ask, False, last_bid + 2, scale, elapsed)
    sold = np.minimum(bought, sales[:, -1])
    last_sell = np.where(
        sold == bought, (sales >= bought[:, None]).argmax(axis=1), sales.shape[1] - 1
    )
    duration = (np.where(bought > 0, last_sell, last_bid) + 1) * STEP
    return bought, sold, duration


def label(market, frame, qty, cutoff, *, execution="cross"):
    """Censor incomplete market paths and all labels not fully published before cutoff."""
    ts = frame.ts.to_numpy(dtype=np.int64)
    bid, ask = frame.bid.to_numpy(), frame.ask.to_numpy()
    qty = np.asarray(qty, dtype=np.int64)
    first = market.five.index(ts)
    if execution not in ("cross", "queue") or qty.shape != ts.shape or (qty <= 0).any():
        raise ValueError("Invalid execution or quantities")
    idx = first[:, None] + np.arange(int(execution == "cross"), HORIZON // STEP)
    if idx.min() < 0 or idx.max() >= len(market.five.seen):
        raise ValueError("Outcome window outside the archive")
    receipts = market.five.seen[idx]
    valid = ((receipts > 0) & (receipts < cutoff)).all(axis=1) & (ts + HORIZON < cutoff)
    # Unsupported rows are never read from the outcome tape.
    items = np.fromiter((market.index[i] for i in frame.item_id), dtype=np.int64)
    bars = market.five.bars[idx[valid], items[valid, None]]
    bid, ask, qty = bid[valid], ask[valid], qty[valid]
    traded = bars["lv"] > 0
    last = bars.shape[1] - 1 - traded[:, ::-1].argmax(axis=1)
    price = np.floor(bars["low"][np.arange(len(last)), last]).astype(np.int64)
    exempt = frame.item_id.isin(reference_data.load_tax_exempt()).to_numpy()[valid]
    # A supported horizon with no sell-side price cannot mark residual stock above zero.
    markdown = np.maximum(0, bid - net(price, exempt)) / bid
    if execution == "cross":
        captures = [scenario(bars, bid, ask, qty, scale) for scale in CAPTURES]
    else:
        past, _ = history(market, frame, 12)
        captures = [
            queued(past[valid], bars, bid, ask, qty, ts[valid] % STEP, scale)
            for scale in (0.5, 1.0)
        ]
    bought, sold, seconds = np.mean(captures, axis=0)
    # Count events within each path before averaging. A small remainder
    # occupies one slot just like a completely unsold stack.
    buys, sales, _ = np.asarray(captures).transpose(1, 0, 2)
    events = {
        "arrive": (buys > 0).mean(axis=0),
        "pending": (buys > sales).mean(axis=0),
        "sales": (sales > 0).mean(axis=0),
    }
    held = (bought - sold) / qty
    return pd.DataFrame(
        {
            "sold": sold / qty,
            "held": held,
            "loss": held * markdown,
            "hours": seconds / 3600,
            "available": receipts[valid].max(axis=1),
            **events,
        },
        index=np.flatnonzero(valid),
    )
