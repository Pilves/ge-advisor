"""Overnight: deep resting bids in equal slots, chosen by a walk-forward backtest of
the same rule on each item (R3 overnight study, REPORT.md "Recommended overnight rule").

Every input is an hourly bucket that ends at or before the decision hour. Unknown (unfetched or
suspect) hours are not evidence; a known hour without an item row means no trades. The study
found that the comparable-window engine selects its stalest quotes and loses; this rule bids a
fixed depth below this evening's instant-sell price and keeps items whose own last 14 nights
would have made money under exactly this rule.
"""

import math
import statistics
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import lru_cache

from ge_advisor.engine import filters
from ge_advisor.engine.features import HOUR
from ge_advisor.engine.max_order import plan_slots, selection_key, slot_cash
from ge_advisor.engine.model import Bucket, Candidate, Context, ItemData, Params
from ge_advisor.engine.overnight import execution_schedule, window_hours
from ge_advisor.engine.tax import off_round_ask, tax

# R3 constants. The score is simulated at capture 0.2 whatever the calibrated capture: a score
# built at 0.2 stayed within about 20k gp per night of one built at the true capture.
UNITS_PER_CAPTURE = 5
SCORE_CAPTURE = 1 / UNITS_PER_CAPTURE
LIMIT_WINDOW = 4 * HOUR
EVENING_HOURS = 4
TRAIL_DAYS = 7
MIN_TURNOVER_SHARE = 0.5  # trailing gp traded per day, as a share of bankroll
MIN_TWO_SIDED = 0.5  # share of known trailing hours with trades on both sides
MIN_KNOWN_HOURS = 24
MAX_Z = 3.0
MAX_VOLUME_SPIKE = 3.0
MIN_NIGHTS = 7
EXIT_KNOWN_SHARE = 0.8  # a usable night has its whole buy window and 4 of 5 exit hours known
# A filled lot whose unsold units have no exit instant-sell price is marked at a 5% loss of the
# whole lot's cost, dropping any units that did sell: the study's convention, kept for parity.
NO_EXIT_MARK = 0.05


def net(price: float, exempt: bool) -> int:
    """Seller's proceeds per unit at the integer price below `price`."""
    p = math.floor(price)
    return p - tax(p, exempt)


def _evening(by_ts: Mapping[int, Bucket], known: frozenset[int], t: int) -> list[Bucket]:
    return [
        b
        for h in range(t - EVENING_HOURS * HOUR, t, HOUR)
        if h in known and (b := by_ts.get(h)) is not None
    ]


def horizon_limit_qty(
    limit: int, used: int, now: int, buy_end: int, reset_at: int | None = None
) -> int:
    """Order capacity before the exclusive deadline, assuming enough volume and no other buys.

    With a fresh limit, each allowance needs a first purchase to start its timer. An active
    window with an uncertain start is modeled conservatively: existing used units release
    by reset_at, and new purchases each get four hours before their units can be reused.
    """
    limit = max(0, limit)
    occupied = min(limit, max(0, used))
    release = reset_at if reset_at is not None else now + LIMIT_WINDOW

    def windows(start: int) -> int:
        seconds = max(0, buy_end - max(now, start))
        return (seconds + LIMIT_WINDOW - 1) // LIMIT_WINDOW

    return (limit - occupied) * windows(now) + occupied * windows(release)


def _night_bought(
    by_ts: Mapping[int, Bucket],
    buy_hours: Sequence[int],
    bid: int,
    qty: int,
    limit: int,
    used: int,
    reset_at: int,
) -> int:
    """Whole captured units on a single standing order, with no fills after its buy window.

    Until an uncertain prior window is clear, charge each new purchase for four hours
    from its bucket end. When fresh, the first fill starts the item timer. Its actual minute
    is unknown, so we skip the hour in which that timer might expire. Excess crossing flow
    while saturated never becomes a purchase on a later reset.
    """
    occupied = min(limit, max(0, used))
    pending: deque[tuple[int, int]] = deque()
    outstanding = 0
    available = limit
    earliest_reset = None
    carry = bought = 0
    for h in buy_hours:
        if occupied and h >= reset_at:
            occupied = 0
        while pending and pending[0][0] <= h:
            outstanding -= pending.popleft()[1]
        uncertain = bool(occupied or pending)
        if uncertain:
            available = limit - occupied - outstanding
        elif earliest_reset is None or h >= earliest_reset + HOUR:
            available = limit
            earliest_reset = None
        elif h >= earliest_reset:
            carry = 0
            continue
        row = by_ts.get(h)
        if not available or row is None or row.avg_low is None or row.avg_low > bid:
            continue
        captures, carry = divmod(carry + row.low_vol, UNITS_PER_CAPTURE)
        fill = min(available, captures, qty - bought)
        if not fill:
            continue
        bought += fill
        if bought >= qty:
            break
        if fill == available:
            carry = 0
        if uncertain:
            pending.append((h + HOUR + LIMIT_WINDOW, fill))
            outstanding += fill
        else:
            if earliest_reset is None:
                earliest_reset = h + LIMIT_WINDOW
            available -= fill
    return bought


def night_pnl(
    by_ts: Mapping[int, Bucket],
    exempt: bool,
    t: int,
    buy_hours: Sequence[int],
    exit_hours: Sequence[int],
    known: frozenset[int],
    depth: float,
    limit: int,
    qty: int,
    *,
    used: int = 0,
    reset_after: int = LIMIT_WINDOW,
) -> tuple[float, bool] | None:
    """(P&L, filled) of one slot placed at decision time `t` under this rule, or None if the item
    had no evening instant-sell price to bid from. The posted quantity is identical in every
    scenario. Bought units sell at the median exit instant-buy price, up to captured volume.
    The remaining units sell at the volume-weighted instant-sell price."""
    # Price the bid from hours closed at placement. Limit resets still start at the exact clock.
    lows = [b.avg_low for b in _evening(by_ts, known, t // HOUR * HOUR) if b.avg_low is not None]
    if not lows:
        return None
    bid = math.floor(statistics.median(lows) * (1 - depth))
    if bid < 1:
        return None
    bought = _night_bought(by_ts, buy_hours, bid, qty, limit, used, t + reset_after)
    if bought <= 0:
        return 0.0, False
    rows = [b for h in exit_hours if h in known and (b := by_ts.get(h)) is not None]
    highs = [b.avg_high for b in rows if b.avg_high is not None]
    low_vol = sum(b.low_vol for b in rows if b.avg_low is not None)
    sold = min(bought, math.floor(SCORE_CAPTURE * sum(b.high_vol for b in rows))) if highs else 0
    pnl = sold * (net(statistics.median(highs), exempt) - bid) if sold else 0.0
    rest = bought - sold
    if rest:
        if not low_vol:
            return -NO_EXIT_MARK * bought * bid, True
        dump = sum(b.avg_low * b.low_vol for b in rows if b.avg_low is not None) / low_vol
        pnl += rest * (net(dump, exempt) - bid)
    return pnl, True


@lru_cache(maxsize=8)
def usable_nights(
    decision_at: int, params: Params, tz: str, known: frozenset[int]
) -> tuple[tuple[int, range, range], ...]:
    """Historical placement clocks and whole buy/sell buckets for this decision's schedule."""
    out = []
    horizon = params.horizon_h
    for d in range(1, params.comparable_days + 1):
        t = decision_at - d * 86400
        schedule = execution_schedule(t, horizon, params.play_start_h, params.play_end_h, tz)
        buy = window_hours(t, horizon)
        sell = window_hours(
            schedule.sell_start_at, (schedule.sell_end_at - schedule.sell_start_at) / HOUR
        )
        if not buy or not sell or schedule.sell_end_at > decision_at:
            continue
        exit_known = sum(h in known for h in sell)
        if all(h in known for h in buy) and exit_known >= EXIT_KNOWN_SHARE * len(sell):
            out.append((t, buy, sell))
    return tuple(out)


def evaluate(
    item: ItemData, params: Params, ctx: Context, standing_qty: int | None = None
) -> Candidate:
    """Score a new cash-funded bid or the units remaining in an already funded order."""
    nums: dict = {}
    flags: list[str] = []

    def result(reasons: Sequence[str], **fields) -> Candidate:
        return Candidate(
            item_id=item.item_id,
            name=item.name,
            passed=not reasons,
            reasons=tuple(reasons),
            flags=tuple(flags),
            numbers=nums,
            buy_limit_group=item.buy_limit_group,
            **fields,
        )

    if item.members and not params.members:
        return result(["members-only item (free-to-play account)"])
    if r := filters.resale_supported(item.item_id):
        return result([r])
    scope = "shared buy-limit family" if item.buy_limit_group is not None else "item"
    if item.active_buy:
        return result([f"buy already active for this {scope}"])
    if item.held_inventory:
        nums["held_inventory"] = 1
        return result([f"inventory already recorded or observed for this {scope}"])
    if item.buy_limit is None:
        return result(["buy limit unknown; cannot size an overnight slot"])

    t0 = ctx.now // HOUR * HOUR
    by_ts = {b.ts: b for b in item.baseline}
    known = item.baseline_ts if item.baseline_ts is not None else frozenset(by_ts)
    evening = _evening(by_ts, known, t0)
    lows = [b.avg_low for b in evening if b.avg_low is not None]
    highs = [b.avg_high for b in evening if b.avg_high is not None]
    trail = [h for h in range(t0 - TRAIL_DAYS * 24 * HOUR, t0, HOUR) if h in known]
    rows = [b for h in trail if (b := by_ts.get(h)) is not None]
    traded = sum((b.avg_low or 0) * b.low_vol + (b.avg_high or 0) * b.high_vol for b in rows)
    gp_per_day = traded / (max(len(trail), 1) / 24)
    two_sided = [b for b in rows if b.avg_low is not None and b.avg_high is not None]
    slot = slot_cash(params, ctx)
    nums.update(
        max_order=1,
        overnight_rule=1,
        depth=params.overnight_depth,
        evening_hours=min(len(lows), len(highs)),
        gp_per_day_7d=gp_per_day,
        two_sided_share_7d=len(two_sided) / len(trail) if trail else 0.0,
        known_hours_7d=len(trail),
        cash_per_slot=slot,
        buy_limit=item.buy_limit,
        hourly_buy_vol=sum(b.low_vol for b in rows) / max(len(trail), 1),
        hourly_sell_vol=sum(b.high_vol for b in rows) / max(len(trail), 1),
    )
    if min(len(lows), len(highs)) < 2:
        return result(["fewer than 2 of the last 4 hours with trades on each side"])
    if len(trail) < MIN_KNOWN_HOURS:
        return result(["under 24 known hours in the last 7 days"])
    if gp_per_day < MIN_TURNOVER_SHARE * max(0, ctx.bankroll):
        return result(["trades under half your bankroll per day (7-day average)"])
    if nums["two_sided_share_7d"] < MIN_TWO_SIDED:
        return result(["both sides traded in under half of the last 7 days' hours"])

    ev_lo, ev_hi = statistics.median(lows), statistics.median(highs)
    bid = math.floor(ev_lo * (1 - params.overnight_depth))
    ask = off_round_ask(round(ev_hi) - 1, item.exempt)
    profit = net(ask, item.exempt) - bid
    nums.update(evening_low=ev_lo, evening_high=ev_hi, bid=bid, ask=ask, unit_profit=profit)
    quote = {"bid": bid, "ask": ask, "unit_profit": profit}
    if bid < 1:
        return result(["evening instant-sell price too low to bid below"], **quote)
    if r := filters.unit_profit_floor(profit, params.min_unit_profit):
        return result([r], **quote)
    mids = [(b.avg_low + b.avg_high) / 2 for b in two_sided]
    mid7 = statistics.median(mids)
    sigma7 = 1.4826 * statistics.median(abs(m - mid7) for m in mids)
    z = ((ev_lo + ev_hi) / 2 - mid7) / max(sigma7, 1.0)
    nums["z_7d"] = z
    if abs(z) > MAX_Z:
        return result([f"price anomaly (z = {z:.1f} against 7 days > {MAX_Z:g})"], **quote)
    same_hours = []
    for d in range(1, TRAIL_DAYS + 1):
        hours = range(t0 - d * 86400 - EVENING_HOURS * HOUR, t0 - d * 86400, HOUR)
        if all(h in known for h in hours):
            same_hours.append(
                sum(b.low_vol + b.high_vol for h in hours if (b := by_ts.get(h)) is not None)
            )
    if same_hours and (base := statistics.median(same_hours)) > 0:
        spike = sum(b.low_vol + b.high_vol for b in evening) / base
        nums["volume_spike"] = spike
        if spike > MAX_VOLUME_SPIKE:
            return result([f"volume spike ({spike:.1f}x the same hours > 3x)"], **quote)

    remaining = max(0, item.buy_limit - max(0, item.limit_used))
    schedule = execution_schedule(
        ctx.now, params.horizon_h, params.play_start_h, params.play_end_h, ctx.display_tz
    )
    capacity = horizon_limit_qty(
        item.buy_limit, item.limit_used, ctx.now, schedule.buy_end_at, item.limit_reset_at
    )
    cash_qty = slot // bid
    order_bound = "cash" if standing_qty is None else "standing order"
    qty = min(capacity, cash_qty if standing_qty is None else standing_qty)
    nums.update(
        horizon_limit_qty=capacity,
        limit_reset_at=item.limit_reset_at,
        limit_remaining=remaining,
        cash_qty_cap=cash_qty,
        offer_qty=qty,
        quantity_bound="buy limit" if qty == capacity else order_bound,
        capital_tied=bid * qty,
        profit_if_filled=qty * profit,
        roi=profit / bid,
        # The capture the score assumed, saved with the recommendation.
        capture=SCORE_CAPTURE,
        buy_end_at=schedule.buy_end_at,
        sell_start_at=schedule.sell_start_at,
        sell_end_at=schedule.sell_end_at,
        schedule_tz=ctx.display_tz,
        hold_h=schedule.hold_h,
        buy_time_h=(schedule.buy_end_at - ctx.now) / HOUR,
        exit_window_h=(schedule.sell_end_at - schedule.sell_start_at) / HOUR,
        sell_time_h=(schedule.sell_end_at - schedule.sell_start_at) / HOUR,
        cycle_h=schedule.hold_h,
        penalty=0,
        plan_min_ep=0,
    )
    if qty < 1:
        reason = (
            "buy limit used up for this window"
            if capacity == 0
            else "one unit costs more than one slot's share of cash"
        )
        return result([reason], **quote)

    nights = usable_nights(ctx.now, params, ctx.display_tz, known)
    reset_after = item.limit_reset_at - ctx.now if item.limit_reset_at is not None else LIMIT_WINDOW
    results = [
        r
        for t, buy, sell in nights
        if (
            r := night_pnl(
                by_ts,
                item.exempt,
                t,
                buy,
                sell,
                known,
                params.overnight_depth,
                item.buy_limit,
                qty,
                used=item.limit_used,
                reset_after=reset_after,
            )
        )
        is not None
    ]
    nums.update(usable_nights=len(nights), nights_used=len(results))
    if len(nights) < MIN_NIGHTS or len(results) < MIN_NIGHTS:
        return result([f"too few backtest nights ({len(results)} of {MIN_NIGHTS} needed)"], **quote)
    pnls = [p for p, _ in results]
    # Without the item's single best night: one spike must not carry the score.
    score = (math.fsum(pnls) - max(pnls)) / (len(pnls) - 1)
    fill_frequency = sum(filled for _, filled in results) / len(results)
    nums.update(score=score, rank_ep=score, ep=score, fill_frequency=fill_frequency)
    if score <= 0:
        return result(["trailing simulated profit per night is not positive"], ep=score, **quote)

    flags.append("trailing backtest, not a forecast")
    return result(
        [],
        **quote,
        qty=qty,
        capital_tied=bid * qty,
        ep=score,
        ep_per_capital=score / (bid * qty),
        t_roundtrip_h=schedule.hold_h,
    )


def plan(
    cands: Sequence[Candidate], params: Params, ctx: Context, slots: int
) -> tuple[list[Candidate], dict]:
    """The top `slots` items by trailing score, at most one per buy-limit family, each in an equal
    slot. No top-up and no single large order; slots without a positive score stay empty."""
    slots = max(0, slots)
    passed = sorted((c for c in cands if c.passed), key=lambda c: (-c.ep, c.item_id))
    chosen, taken = set(), set()
    for c in passed:
        if len(chosen) >= slots:
            break
        if c.qty > 0 and c.ep > 0 and selection_key(c) not in taken:
            chosen.add(c.item_id)
            taken.add(selection_key(c))
    ranked = [replace(c, selected=c.item_id in chosen) for c in passed]
    selected = [c for c in ranked if c.selected]
    budget = max(0, ctx.liquid)
    capital = sum(c.capital_tied for c in selected)
    meta = {
        "plan_min_ep": 0.0,
        "plan_ep_before_minimum": math.fsum(c.ep for c in selected),
        "plan_below_minimum": False,
        "plan_budget": budget,
        "plan_slots": slots,
        "plan_slot_cash": slot_cash(params, replace(ctx, slots=plan_slots(params, ctx))),
        "plan_selected": len(selected),
        "plan_capital": capital,
        "plan_profit_if_filled": sum(c.qty * (c.unit_profit or 0) for c in selected),
        "plan_ep": math.fsum(c.ep for c in selected),
        "plan_budget_used": capital / budget if budget else 0.0,
    }
    return ranked + [c for c in cands if not c.passed], meta
