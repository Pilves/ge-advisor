"""Rank current bids by their ability to complete on already observable prices.

No trained predictor, historical order label or owner information enters these scores.
The price chart, tax and common cash/limit rules are sufficient.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ge_advisor.engine.tax import TAX_CAP, TAX_RATE_PERCENT
from ml.merchant_rules import SLOTS
from ml.roundtrip import features, selection
from ml.roundtrip.market import HOUR, STEP
from ml.roundtrip.wallet import EXEMPT

LENGTH = 72
WIDTH = 24
STARTS = np.arange(1, 49)
DIVISORS = (10, 4)
PER_HOUR = HOUR // STEP
CARRY = 3
TERMS = ("ts", "item_id", "family", "buy_limit", "bid", "ask", "unit_profit", "qty", "cost")


@dataclass(frozen=True)
class Book:
    """One row per item and price, shared by every offered quantity."""

    supply: np.ndarray
    demand: np.ndarray
    mark: np.ndarray


@dataclass(frozen=True)
class Paths:
    """One row per current order. Columns are 48 overlapping historical start times."""

    bought: np.ndarray
    sold: np.ndarray
    gp: np.ndarray
    ticks: np.ndarray


def tape(bars, bid, ask, exempt):
    """Eligible flow and the last after-tax low price as of each interval."""
    if bars.shape != (len(bid), LENGTH) or bid.shape != ask.shape or exempt.shape != bid.shape:
        raise ValueError("Expected six hours of paired price and volume history")
    low, high = bars["low"], bars["high"]
    printed = (bars["lv"] > 0) & (low > 0)
    supply = np.where(printed & (low <= bid[:, None]), bars["lv"], 0)
    demand = np.where((bars["hv"] > 0) & (high >= ask[:, None]), bars["hv"], 0)
    source = np.maximum.accumulate(np.where(printed, np.arange(LENGTH), -1), axis=1)
    mark = np.take_along_axis(low, np.maximum(source, 0), axis=1)
    mark = np.where(source >= 0, np.floor(mark), 0).astype(np.int64)
    tax = np.minimum(TAX_CAP, mark * TAX_RATE_PERCENT // 100)
    return Book(supply, demand, mark - np.where(exempt[:, None], 0, tax))


def rate(profit, ticks):
    return PER_HOUR * profit / ticks


def flow(book, index, bid, qty, edge):
    """Two hours of activity with the largest burst removed on each side.

    Remaining units / 20 is an hourly rate at a tenth of the observed volume.
    Round each waiting time up to an entire five-minute interval.
    """

    def depth(volume):
        tail = volume[:, -WIDTH:]
        return (tail.sum(axis=1) - tail.max(axis=1))[index]

    buy = depth(book.supply)
    sell = depth(book.demand)
    scale = 20 * PER_HOUR
    bought = np.minimum(qty, 3 * buy // scale)
    entry = np.minimum(3, 1 + (scale * qty - 1) // np.maximum(1, buy))
    sold = np.minimum(bought, (WIDTH - entry - 1) * sell // scale)
    listing = 1 + (scale * bought - 1) // np.maximum(1, sell)
    held = bought - sold
    gp = sold * edge - held * np.maximum(0, bid - book.mark[index, -1])
    ticks = np.where(bought == 0, 3, np.where(held > 0, WIDTH + CARRY, entry + 1 + listing))
    return rate(gp, ticks)


def first_sale_end(cumulative, begin, end, target):
    """First cumulative-volume boundary at which all bought units are sold.

    Row-specific binary searches need at most five comparisons within 24 intervals.
    Only a full sale uses this boundary. Incomplete sales are charged to the horizon.
    """
    low = begin + 1
    high = np.broadcast_to(end, begin.shape)
    for _ in range((WIDTH - 1).bit_length()):
        center = (low + high) // 2
        reached = np.take_along_axis(cumulative, center, axis=1) >= target
        high = np.where(reached, center, high)
        low = np.where(reached, low, np.minimum(high, center + 1))
    return high


def replay(book, index, bid, qty, edge, divisor):
    """Use a three-interval buy, a reaction interval and up to the two-hour endpoint."""
    if divisor not in DIVISORS:
        raise ValueError("Expected one tenth or one quarter of qualifying volume")
    supply = book.supply[index]
    first = supply[:, 1:49]
    second = first + supply[:, 2:50]
    total = second + supply[:, 3:51]
    goal = qty[:, None] * divisor
    bought = np.minimum(qty[:, None], total // divisor)
    buy_time = np.where(first >= goal, 1, np.where(second >= goal, 2, 3))
    begin = STARTS + buy_time + 1
    end = STARTS + WIDTH
    cumulative = np.zeros((len(index), LENGTH + 1), dtype=np.int64)
    np.cumsum(book.demand[index], axis=1, out=cumulative[:, 1:])
    before = np.take_along_axis(cumulative, begin, axis=1)
    available = cumulative[:, end] - before
    sold = np.minimum(bought, available // divisor)
    finish = first_sale_end(cumulative, begin, end, before + bought * divisor)
    held = bought - sold
    ticks = np.where(bought == 0, 3, np.where(held > 0, WIDTH + CARRY, finish - STARTS))
    downside = np.maximum(0, bid[:, None] - book.mark[index, WIDTH:])
    return Paths(bought, sold, edge[:, None] * sold - held * downside, ticks)


def scores(paths):
    """Pool net GP and elapsed time. Stress each participation level by omitting one hour."""
    rates = []
    total_gp = total_ticks = 0
    for p in paths:
        gp = p.gp.reshape(-1, 4, PER_HOUR).sum(axis=2)
        time = p.ticks.reshape(-1, 4, PER_HOUR).sum(axis=2)
        all_gp, all_time = gp.sum(axis=1), time.sum(axis=1)
        rates.append(rate(all_gp[:, None] - gp, all_time[:, None] - time))
        total_gp = total_gp + all_gp
        total_ticks = total_ticks + all_time
    stresses = np.concatenate(rates, axis=1)
    return rate(total_gp, total_ticks), stresses


def evaluate(market, frame, index, qty, *, explain=False):
    """Score common choices or an exact order from the original placement audit."""
    if (
        len(index) != len(qty)
        or np.any(qty < 1)
        or qty.dtype.kind not in "iu"
        or index.dtype.kind not in "iu"
        or (index < 0).any()
        or (index >= len(frame)).any()
    ):
        raise ValueError("Expected positive integer quantities")
    if any(frame[k].dtype.kind not in "iu" for k in TERMS[:-2]):
        raise ValueError("Quotes must use integer terms")
    ask = frame.ask.to_numpy(dtype=np.int64)
    exempt = frame.item_id.isin(EXEMPT).to_numpy()
    tax = np.where(exempt, 0, np.minimum(TAX_CAP, ask * TAX_RATE_PERCENT // 100))
    if (ask <= 0).any() or not np.array_equal(ask - tax - frame.bid.to_numpy(), frame.unit_profit):
        raise ValueError("Quote differs from after-tax margin")
    bars, valid = features.history(market, frame, LENGTH)
    orders = frame.iloc[index].reset_index(drop=True)
    terms = orders[list(TERMS[:-2])].copy()
    bid = terms.bid.to_numpy(dtype=np.int64)
    edge = terms.unit_profit.to_numpy(dtype=np.int64)
    if (qty > terms.buy_limit.to_numpy()).any() or (bid < 1).any() or (edge <= 0).any():
        raise ValueError("Invalid bid, limit or tax-adjusted margin")
    book = tape(bars, frame.bid.to_numpy(), ask, exempt)
    terms["qty"] = qty
    terms["cost"] = qty * bid
    terms["same_sizes"] = selection.native_ranks(orders, qty, np.iinfo(np.int64).max)
    terms["flow"] = flow(book, index, bid, qty, edge)
    paths = [replay(book, index, bid, qty, edge, k) for k in DIVISORS]
    pooled, omitted = scores(paths)
    terms["all_paths"] = pooled
    terms["repeat"] = omitted.min(axis=1)
    if explain:
        terms["known_bars"] = valid.sum(axis=1)[index]
        terms["worst_share"] = np.take([10, 25], omitted.argmin(axis=1) // 4)
        terms["omitted_hour"] = 1 + omitted.argmin(axis=1) % 4
        for label, p in zip(("10", "25"), paths, strict=True):
            terms["filled_" + label] = (p.bought > 0).sum(axis=1)
            terms["exited_" + label] = ((p.bought > 0) & (p.sold == p.bought)).sum(axis=1)
            terms["pending_" + label] = (p.bought > p.sold).sum(axis=1)
            terms["gp_" + label] = p.gp.sum(axis=1)
            terms["ticks_" + label] = p.ticks.sum(axis=1)
    return terms


def ranked(market, frame, capital, *, slots=SLOTS, explain=False, batch=1024):
    """Apply the same feasible order ladder and funding terms as the ML comparison."""
    if frame.empty:
        return pd.DataFrame(columns=["ts"])
    if (frame.bid <= 0).any() or batch < 1:
        raise ValueError("Expected positive bids and batch size")
    raw, indices, qty = selection.sizes(frame, capital, slots)
    if raw.empty:
        return pd.DataFrame(columns=["ts"])
    parts = []
    for start in range(0, len(raw), batch):
        stop = min(len(raw), start + batch)
        left, right = np.searchsorted(indices, [start, stop])
        parts.append(
            evaluate(
                market,
                raw.iloc[start:stop],
                indices[left:right] - start,
                qty[left:right],
                explain=explain,
            )
        )
    return pd.concat(parts, ignore_index=True)
