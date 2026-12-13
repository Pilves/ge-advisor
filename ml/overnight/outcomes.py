"""Settle only after the evening orders have been chosen. Times are UTC seconds."""

import numpy as np
import pandas as pd

from ml.overnight.menu import START
from ml.roundtrip.market import DAY, HOUR, STEP
from ml.roundtrip.wallet import mark_price

HORIZON = 10 * HOUR
BUY = 8 * HOUR // STEP
RESET = 4 * HOUR // STEP
BARS = HORIZON // STEP
TRAIN = (10, 25, 50)
TEST = (10, 2, 20, 50)


def window(market, at):
    """Use each interval only if its good publication arrived before the next check."""
    grid = market.five
    first = grid.index(at)
    stop = first + BARS
    if at % DAY != START or first < 0 or stop > len(grid.seen):
        raise ValueError("Incomplete overnight archive")
    receipts = grid.seen[first:stop]
    deadlines = at + (np.arange(BARS) + 1) * STEP + 30
    available = (receipts > 0) & (receipts < deadlines)
    stats = dict(
        expected=BARS,
        available=int(available.sum()),
        last_receipt=int(receipts[available].max(initial=0)),
        complete_at=at + HORIZON + 30,
    )
    return slice(first, stop), available, stats


def buy_path(flow, qty, limit, capture):
    """Set the four-hour clock at the *end* of the first bar with a whole fill."""
    if not isinstance(capture, int) or not 1 <= capture <= 100:
        raise ValueError("Use an integer participation percentage from 1 through 100")
    if flow.shape != (BUY, len(qty)) or limit.shape != qty.shape:
        raise ValueError("Expected an eight-hour buying window")
    if (qty <= 0).any() or (qty > 2 * limit).any() or (flow < 0).any():
        raise ValueError("Unfunded quantity or invalid volume")
    buying = np.zeros_like(qty)
    room = limit.copy()
    reset = np.full_like(qty, -1)
    carry = np.zeros_like(qty)
    for i, volume in enumerate(flow):
        renew = reset == i
        room[renew] = limit[renew]
        reset[renew] = -1
        whole, carry = np.divmod(carry + volume * capture, 100)
        take = np.minimum(np.minimum(whole, room), qty - buying)
        reset[(take > 0) & (reset == -1)] = i + 1 + RESET
        buying += take
        room -= take
        carry[room == 0] = 0
    return buying


def scenario(bars, frame, mark, capture):
    """No morning sale until a full five-minute reaction interval has passed."""
    qty, bid, ask, limit, edge = (
        frame[k].to_numpy(dtype=np.int64) for k in ("qty", "bid", "ask", "buy_limit", "unit_profit")
    )
    if bars.shape != (BARS, len(frame)):
        raise ValueError("Expected complete ten-hour paths")
    resting = bars[:BUY]
    sale = bars[BUY + 1 :]
    supplies = np.where((resting["low"] > 0) & (resting["low"] <= bid), resting["lv"], 0)
    bought = buy_path(supplies, qty, limit, capture)
    demand = np.where(sale["high"] >= ask, sale["hv"], 0)
    cumulative = demand.cumsum(axis=0) * capture // 100
    sold = np.minimum(bought, cumulative[-1])
    held = bought - sold
    final = np.where(held > 0, BARS, (cumulative >= bought).argmax(axis=0) + BUY + 2)
    occupied = np.where(bought == 0, BUY, final) * STEP
    loss = held * np.maximum(0, bid - mark)
    pnl = sold * edge - loss
    return pd.DataFrame(
        dict(
            bought=bought,
            sold=sold,
            held=held,
            basis=held * bid,
            marked=held * bid - loss,
            realized=sold * edge,
            gp=pnl,
            occupied_s=occupied,
        ),
        index=frame.index,
    )


def settle(market, at, frame, captures):
    idx, available, stats = window(market, at)
    if not (frame.ts == at).all():
        raise ValueError("Mismatched evening")
    cols = [market.index[i] for i in frame.item_id]
    bars = market.five.bars[idx, cols].copy()
    bars[~available] = np.zeros((), dtype=bars.dtype)
    marks = {i: mark_price(market, stats["complete_at"], i) for i in frame.item_id.unique()}
    mark = frame.item_id.map(marks).to_numpy(dtype=np.int64)
    return {p: scenario(bars, frame, mark, p) for p in captures}, stats


def labels(market, at, frame, cutoff):
    """Average fractions of offered units. Censor entire unsupported training nights."""
    _, available, stats = window(market, at)
    if stats["complete_at"] >= cutoff or not available.all() or frame.empty:
        return None, stats
    paths, _ = settle(market, at, frame, TRAIN)
    average = sum(paths.values()) / len(TRAIN)
    return pd.DataFrame(
        dict(
            purchased=average.bought / frame.qty,
            leftover=average.held / frame.qty,
            damage=(average.basis - average.marked) / (frame.bid * frame.qty),
        ),
        index=frame.index,
    ), stats
