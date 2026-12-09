"""Flip now scoring: fresh quotes, filters, one slot-sized offer per item scored by expected sales
this session with unsold stock left resting (engine/max_order.py), plus the screener's entry
points `prefilter`, `evaluate` and `rank_plan`."""

import math
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from ge_advisor.engine import features, filters, max_order, overnight_rule, positions, risk
from ge_advisor.engine.features import BUCKET_5M, HOUR
from ge_advisor.engine.fill import (
    TOUCH_CAPTURE,
    crossing_volume,
    flow_blend,
    future_weight,
    tod_ratio,
    touch_volume,
)
from ge_advisor.engine.model import Bucket, Candidate, Context, ItemData, Params, UpdateWindow
from ge_advisor.engine.tax import off_round_ask, tax, unit_profit

Numbers = dict[str, float | int | str | None]
DAY = 86400


def session_quotes(recent: Sequence[Bucket]) -> tuple[float, float, int, int] | None:
    """(med_low, med_high, bid, ask) from bucket medians, never a single /latest print."""
    lows, highs = features.lows(recent), features.highs(recent)
    if not lows or not highs:
        return None
    med_low, med_high = statistics.median(lows), statistics.median(highs)
    # One tick inside historical typical prices; aggregate prints cannot establish queue priority.
    return med_low, med_high, round(med_low) + 1, round(med_high) - 1


def in_update_window(now: int, hold_h: float, window: UpdateWindow) -> bool:
    """Whether [now, now + hold) overlaps an occurrence of the weekly update window."""
    tz = ZoneInfo(window.tz)
    local = datetime.fromtimestamp(now, tz)
    hh, mm = (int(x) for x in window.start.split(":"))
    week_start = local.date() - timedelta(days=local.weekday())
    end = now + hold_h * HOUR
    # Adjacent weeks too: a hold can start before this week's occurrence of the weekday or run
    # into next week's.
    for weeks in (-1, 0, 1):
        day = week_start + timedelta(weeks=weeks, days=window.weekday)
        # Wall-clock time in the window's tz, so zoneinfo shifts the UTC start across DST.
        start = datetime.combine(day, time(hh, mm), tzinfo=tz).timestamp()
        if start < end and now < start + window.duration_h * HOUR:
            return True
    return False


def _recent_stage(
    item: ItemData,
    params: Params,
    nums: Numbers,
    flags: list[str] | None = None,
    *,
    now: int | None = None,
) -> tuple[list[str], int | None, int | None, int | None]:
    """Stage 1 from the recent window only. prefilter and evaluate share it so they can't disagree.
    Returns (reasons, bid, ask, unit_profit)."""
    if item.members and not params.members:
        return ["members-only item (free-to-play account)"], None, None, None
    if r := filters.resale_supported(item.item_id):
        return [r], None, None, None
    scope = "shared buy-limit family" if item.buy_limit_group is not None else "item"
    if item.active_buy:
        return [f"buy already active for this {scope}"], None, None, None
    if item.held_inventory:
        nums["held_inventory"] = 1
        return [f"inventory already recorded or observed for this {scope}"], None, None, None
    if item.buy_limit_group is not None and item.buy_limit is None:
        return ["shared buy limit unavailable or inconsistent"], None, None, None
    if item.buy_limit is None:
        return ["buy limit unknown; cannot size a maximum order"], None, None, None
    k = len(item.recent_ts)
    n_ok = features.persistent_count(item.recent_ts, item.recent, item.exempt)
    nums["K"] = k
    nums["persistent_share"] = n_ok / k if k else 0.0
    if n_ok > 0 and (r := filters.persistence(n_ok, k, params)):
        if flags is not None:
            flags.append(r)
    reasons = [
        r
        for r in (
            filters.recent_coverage(item.recent_ts),
            filters.persistence_gate(n_ok, k, params),
        )
        if r
    ]
    quotes = session_quotes(item.recent)
    if quotes is None:
        return [*reasons, filters.NO_QUOTES], None, None, None
    med_low, med_high, bid, ask = quotes
    bid, ask, fresh = fresh_quote(item, med_low, med_high, bid, ask, now=now)
    nums.update(fresh)
    profit = unit_profit(bid, ask, item.exempt)
    joined = join_quote(item, params, fresh, bid, profit)
    if joined is not None:
        bid, ask = joined
        profit = unit_profit(bid, ask, item.exempt)
    min_profit = JOIN_MIN_UNIT_PROFIT if joined else params.min_unit_profit
    nums.update(
        med_low=med_low,
        med_high=med_high,
        bid=bid,
        ask=ask,
        tax_on_ask=tax(ask, item.exempt),
        unit_profit=profit,
        min_unit_profit=min_profit,
        quote_join=int(joined is not None),
    )
    if r := filters.quotes(bid, ask, profit, min_profit):
        reasons.append(r)
    if flags is not None:  # display only (R9 §2-D)
        toxic = (
            filters.sellers_dominated(item.recent),
            filters.edge_under_move(item.recent, bid, profit),
        )
        flags.extend(f for f in toxic if f)
    # A persistent hour-old spread can survive a recent downward move. Require the newest
    # sell-side observations to still support the entry price after tax. At least two of the
    # newest three buckets must have exit-side trades; missing evidence is not a stable spread.
    recent_ask = supported_exit(
        fresh.get("recent_high_15m"), fresh["recent_exit_observations"], joined is not None
    )
    if recent_ask is None and not reasons:
        reasons.append(
            "too little recent sell evidence (need 2 observations in the last 15 minutes)"
        )
    if recent_ask is not None:
        margin_now = unit_profit(bid, min(ask, recent_ask), item.exempt)
        nums["margin_now"] = margin_now
        if profit >= min_profit and margin_now < min_profit:
            reasons.append("recent sell prices no longer support the quoted profit")
    return reasons, bid, ask, profit


# R1: a resting ask more than this share of the spread above the last 15 minutes filled 21% of
# the time, against 48% for a competitive one.
STALE_SPREAD_SHARE = 0.10


def fresh_quote(
    item: ItemData, med_low: float, med_high: float, bid: int, ask: int, *, now: int | None = None
) -> tuple[int, int, Numbers]:
    """The Flip now quote rule, kept in one place so it can be refined. `bid` and `ask` are one
    tick inside the hour-long medians; a side without the fresh print below keeps them.

    The offer bids one tick over the newest traded instant-sell average and asks one tick under
    the median instant-buy price of the three newest buckets: with unsold stock left resting
    rather than dumped, the freshest prints beat the medians (R4 §6). The ranking measures
    crossing volume at the previous rule's quote (`rank_bid`, `rank_ask`): the median bid, and
    the median ask moved to the 15-minute one only when stale by more than STALE_SPREAD_SHARE of
    the spread. R4 selected the rule scored that way; scoring at the fresh quote instead picked
    other items and made less (R7). Callers re-apply the margin filters to the returned quote."""
    if now is None:
        now = max(item.recent_ts, default=0) + BUCKET_5M
    newest = max((t for t in item.recent_ts if t + BUCKET_5M <= now), default=0)
    highs = positions.recent_prices(item.recent, "sell", now, since=newest - 2 * BUCKET_5M)
    traded_low = [
        b for b in item.recent if b.avg_low is not None and b.low_vol > 0 and b.ts <= newest
    ]
    newest_low = max(traded_low, key=lambda b: b.ts).avg_low if traded_low else None
    out: Numbers = {
        "rank_bid": bid,
        "rank_ask": ask,
        "newest_low": newest_low,
        "recent_exit_observations": len(highs),
    }
    if newest_low is not None:
        bid = round(newest_low) + 1
    if highs:
        recent_high = statistics.median(highs)
        out["recent_high_15m"] = recent_high
        if med_high > med_low and ask - recent_high > STALE_SPREAD_SHARE * (med_high - med_low):
            out["rank_ask"] = round(recent_high) - 1
        ask = round(recent_high) - 1
    return bid, ask, out


def supported_exit(median_high: float | None, observations: int, joined: bool) -> int | None:
    """After two traded intervals, use the original exit gate’s rounding for this quote type."""
    if observations < positions.MIN_OBSERVATIONS or median_high is None:
        return None
    if joined:
        return round(median_high)
    return max(1, math.floor(median_high) - 1)


# R19 Q1: where 1 gp is at least this many basis points of the bid, the +1 / -1 quote can eat the
# whole spread (a 1-3 gp spread on a 5-300 gp item), so such items may join the queues instead.
JOIN_TICK_BP = 10
# A joined quote needs only a positive margin: it stands in the queue rather than 1 gp inside it,
# so min_unit_profit's room for a 1 gp overcut on each side does not apply. R19 replayed it so.
JOIN_MIN_UNIT_PROFIT = 1
# A side is pinned when at least 9 in 10 of its traded buckets in the window (and at least
# PINNED_MIN_BUCKETS of them) sit on one whole-gp price: such a queue never emptied in R19's
# 4 days of hold-out, so how long a joined order waits there is unknown.
PINNED_SHARE = (9, 10)
PINNED_MIN_BUCKETS = 6


def pinned(recent: Sequence[Bucket]) -> bool:
    """Either side of the window pinned to one whole-gp price (see PINNED_SHARE)."""
    for prices in (features.lows(recent), features.highs(recent)):
        if len(prices) < PINNED_MIN_BUCKETS:
            continue
        price, n = Counter(prices).most_common(1)[0]
        num, den = PINNED_SHARE
        if price == int(price) and den * n >= num * len(prices):
            return True
    return False


def join_quote(
    item: ItemData, params: Params, fresh: Numbers, bid: int, profit: int
) -> tuple[int, int] | None:
    """(bid, ask) joining the queues, for an item whose +1 / -1 quote (`bid`, `profit`) misses
    Buy now's floors (min_unit_profit, min_margin_fraction of the bid) where 1 gp is at least
    JOIN_TICK_BP of the bid: the bid at the newest instant-sell price and the ask at the median
    instant-buy of the three newest buckets, both rounded as fresh_quote rounds them. None when
    that earns no more, leaves no room inside the spread, or a side is pinned (R19 `join1np`)."""
    low, high = fresh.get("newest_low"), fresh.get("recent_high_15m")
    if low is None or high is None or bid * JOIN_TICK_BP > 10_000:
        return None
    if profit >= params.min_unit_profit and profit >= params.min_margin_fraction * bid:
        return None
    join_bid, join_ask = round(low), round(high)
    if join_ask <= join_bid or unit_profit(join_bid, join_ask, item.exempt) <= profit:
        return None
    return None if pinned(item.recent) else (join_bid, join_ask)


def prefilter(item: ItemData, params: Params, now: int | None = None) -> bool:
    """Cheap stage 1 for the whole item universe, before baselines are loaded."""
    return not _recent_stage(item, params, {}, now=now)[0]


def baseline_stage(
    item: ItemData, params: Params, ctx: Context, nums: Numbers, flags: list[str] | None = None
) -> tuple[list[str], float]:
    """Stage 2: history, anomaly checks against the 1h baseline (flags, apart from the price
    anomaly evaluate stops on), and enough returns for sigma. Returns (reasons, the larger per-side
    sigma). Needs a two-sided recent bucket, which the persistence check guarantees."""
    base = item.baseline
    k = len(item.recent_ts)
    days = (ctx.now - base[0].ts) / DAY if base else 0.0
    nums["history_days"] = days
    if r := filters.history(days, params):
        return [r], 0.0
    # A very old row plus a day of returns is not a week of usable history. When fetch
    # coverage exists it distinguishes no trades from no observation; direct engine callers
    # without it conservatively count only the item's observed hours.
    known = item.baseline_ts if item.baseline_ts is not None else {b.ts for b in base}
    known = {ts for ts in known if base[0].ts <= ts <= ctx.now - HOUR}
    expected = max(1, math.floor((ctx.now - base[0].ts) / HOUR))
    feed_age_h = (ctx.now - max(known)) / HOUR if known else math.inf
    price_age_h = (ctx.now - base[-1].ts) / HOUR
    age_h = max(feed_age_h, price_age_h)
    nums.update(
        baseline_hours_observed=len(known),
        baseline_hours_expected=expected,
        baseline_coverage=len(known) / expected,
        baseline_age_h=age_h,
        baseline_last_trade_age_h=price_age_h,
    )
    if r := filters.baseline_coverage(len(known), expected, age_h):
        return [r], 0.0
    base_mids = features.mids(base)
    if not base_mids:
        return [filters.NO_BASELINE_MIDS], 0.0
    recent_mid = statistics.median(features.mids(item.recent))  # stage 1 found a two-sided bucket
    base_mid = statistics.median(base_mids)
    # Floored at one tick: a flat-priced item would otherwise turn a 1 gp move into z = inf.
    sigma_mid = max(features.mad_sigma(base_mids), 1.0)
    z = abs(recent_mid - base_mid) / sigma_mid
    recent_vol = features.hourly_volume(item.recent, k)
    base_vol = features.median_hourly_volume(
        base, frozenset(known) if item.baseline_ts is not None else None
    )
    vol_ratio = recent_vol / base_vol if base_vol > 0 else None
    recent_spread = features.vw_spread(item.recent)  # not None: stage 1 found both sides
    # Floored at one tick, the smallest spread the GE can show, so a sub-gp baseline spread (or a
    # crossed one, <= 0) doesn't blow up the ratio or flip its sign.
    base_spread = max(statistics.median(features.spreads(base)), 1.0)
    spread_ratio = recent_spread / base_spread
    ret_low, ret_high = features.log_returns(base)
    sigma_low = features.mad_sigma(ret_low) if ret_low else None
    sigma_high = features.mad_sigma(ret_high) if ret_high else None
    nums.update(
        recent_mid=recent_mid,
        base_mid=base_mid,
        sigma_mid=sigma_mid,
        z=z,
        recent_hourly_vol=recent_vol,
        base_hourly_vol=base_vol,
        vol_ratio=vol_ratio,
        recent_spread=recent_spread,
        base_spread=base_spread,
        spread_ratio=spread_ratio,
        n_returns_low=len(ret_low),
        n_returns_high=len(ret_high),
        sigma_low=sigma_low,
        sigma_high=sigma_high,
    )
    anomalies = (
        filters.price_anomaly(z, params),
        filters.volume_spike(vol_ratio, params),
        filters.spread_spike(spread_ratio, params),
    )
    if flags is not None:
        flags.extend(r for r in anomalies if r)
    r = filters.returns_count(len(ret_low), len(ret_high))
    # With no reasons, both sides have >= MIN_RETURNS returns, so both sigmas exist.
    return [r] if r else [], max(sigma_low or 0.0, sigma_high or 0.0)


def _max_order_session(
    item: ItemData,
    params: Params,
    ctx: Context,
    nums: Numbers,
    flags: list[str],
    ratio: float,
    quote: tuple[int, int, int, int, float, float],
) -> tuple[list[str], dict]:
    """Size a Flip now offer to one slot and score it by EP2 with unsold stock left resting.
    Returns (reasons, Candidate fields)."""
    bid, profit, xvol_buy, xvol_sell, touch_buy, touch_sell = quote
    horizon = params.horizon_h
    nums.update(max_order.slot_numbers(item, bid, params, ctx))
    qty = nums["q_slot"]
    nums.update(
        offer_qty=qty,
        quantity_bound="buy limit" if qty == nums["limit_remaining"] else "cash",
    )
    schedule = max_order.handoff(
        ctx.now, horizon, params.reaction_minutes, ctx.display_tz, params.bid_life_min
    )
    if schedule is None:
        return ["no complete buy and sell windows fit the session and reaction time"], {}
    nums.update(schedule)
    # Expected flow over each handoff phase: crossing volume at the fixed ranking capture for the
    # rank (the rule R4 selected), the touch curve for the fills and times the page shows.
    flow_buy = xvol_buy * ratio * schedule["buy_phase"]
    flow_sell = xvol_sell * ratio * schedule["sell_phase"]
    nums.update(
        horizon_h=horizon,
        capture=TOUCH_CAPTURE[-1],
        rank_capture=max_order.RANK_CAPTURE,
        reaction_minutes=params.reaction_minutes,
        roi=profit / bid,
        margin_fraction=profit / bid,
        xvol_buy=xvol_buy,
        xvol_sell=xvol_sell,
        tod_ratio=ratio,
        E_buy_rank=max_order.RANK_CAPTURE * flow_buy,
        E_sell_rank=max_order.RANK_CAPTURE * flow_sell,
        E_buy=touch_buy * ratio * schedule["buy_phase"],
        E_sell=touch_sell * ratio * schedule["sell_phase"],
        # Units per hour at the touch curve, time-of-day adjusted, for the fill times shown.
        touch_rate_buy=touch_buy * ratio / horizon,
        touch_rate_sell=touch_sell * ratio / horizon,
        beta=max_order.BETA,
        alpha=max_order.ALPHA,
        penalty=0,
        plan_min_ep=0,
        # Every check but the margin floor and the score passed: a volume-flip candidate.
        volume_flip_ok=1,
    )
    # The historical exit reference is shown for information; it does not cap the offer.
    nums.update(risk.exit_scenario(item, bid))
    if in_update_window(ctx.now, schedule["hold_h"], ctx.update_window):
        flags.append(filters.FLAG_UPDATE_WINDOW)
    ranked = max_order.ep2(qty, profit, nums["E_buy_rank"], nums["E_sell_rank"])
    nums["rank_ep"] = ranked["EP"]
    reasons = []
    if profit < params.min_margin_fraction * bid:
        reasons.append(
            f"margin below {params.min_margin_fraction:.1%} of the buy price ({profit / bid:.1%})"
        )
    elif qty <= 0:
        reasons.append(
            "buy limit used up for this window"
            if nums["limit_remaining"] == 0
            else "one unit costs more than one slot's share of cash"
        )
    elif ranked["EP"] <= 0:
        reasons.append("no recent trades reached the quote on one side")
    if reasons:
        return reasons, {"ep": ranked["EP"]}
    candidate = Candidate(item.item_id, item.name, True, (), (), bid=bid, unit_profit=profit)
    nums.update(max_order.size_numbers(replace(candidate, numbers=nums), qty, params))
    sold = nums["expected_sold_units"]
    if sold < 1 or sold * max_order.MAX_ORDER_PER_SOLD_UNIT < qty:
        reason = f"too little expected to sell this session ({sold:,} of {qty:,})"
        return [reason], {"ep": ranked["EP"]}
    if params.rank_hold_floor_h > 0:
        nums["rank_per_hold_h"] = ranked["EP"] / max(params.rank_hold_floor_h, nums["cycle_h"])
    capital = bid * qty
    return [], {
        "qty": qty,
        "capital_tied": capital,
        "ep": nums["ep"],
        "ep_per_capital": nums["ep"] / capital,
        "t_roundtrip_h": nums["cycle_h"],
    }


def evaluate(item: ItemData, params: Params, ctx: Context) -> Candidate:
    nums: Numbers = {}
    if item.buy_limit_group is not None:
        nums.update(
            buy_limit_group=item.buy_limit_group,
            shared_limit=item.buy_limit,
            shared_used=item.limit_used,
        )
    flags: list[str] = []
    if item.buy_limit is None and item.buy_limit_group is None:
        flags.append(filters.FLAG_LIMIT_UNKNOWN)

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

    # Stage 1: persistent spread and touch quotes.
    reasons, bid, ask, profit = _recent_stage(item, params, nums, flags, now=ctx.now)
    # The ask shown and recorded: 1 gp under a multiple of 50 nets the same (tax.off_round_ask).
    # Fills and the score stay at the rule's ask, so picks, order and sizes are unchanged.
    shown = ask if ask is None else off_round_ask(ask, item.exempt)
    if shown != ask:
        nums.update(ask=shown, tax_on_ask=tax(shown, item.exempt))
    quote = {"bid": bid, "ask": shown, "unit_profit": profit}
    if bid is not None and item.recent_ts:
        window_end = item.recent_ts[-1] + BUCKET_5M
        if filters.market_moved(item.latest, bid, ask, window_end):
            flags.append(filters.FLAG_MARKET_MOVED)
    if reasons:
        return result(reasons, **quote)

    # Stage 2: anomaly checks against the 1h baseline.
    reasons, side_sigma = baseline_stage(item, params, ctx, nums, flags)
    if reasons:
        return result(reasons, **quote)
    if r := filters.price_anomaly(nums["z"], params):
        # A price far from its baseline stays a hard stop for Flip now offers (R2: it lost at
        # every capture); volume and spread spikes remain flags.
        flags.remove(r)
        return result([r], **quote)
    # Floored at one tick in relative terms, so a sticky-priced item (MAD 0) still carries risk.
    sigma = max(side_sigma, 1 / bid)
    nums["sigma"] = sigma
    base = item.baseline  # not empty: stage 2 found baseline mids
    days = (ctx.now - base[0].ts) / DAY

    # Stage 3: expected flow and the slot-sized offer.
    horizon = params.horizon_h
    available = (
        frozenset(ts for ts in item.baseline_ts if base[0].ts <= ts <= ctx.now - HOUR)
        if item.baseline_ts is not None
        else None
    )
    w = features.tod_profile(
        base, ctx.display_tz, flat=days < params.min_history_days, available=available
    )
    observed_times = available if available is not None else (b.ts for b in base)
    if len({features.local_hour(ts, ctx.display_tz) for ts in observed_times}) < 24:
        flags.append("missing clock-hour observations use average baseline activity")
    xvol_buy, xvol_sell = crossing_volume(item.recent, nums["rank_bid"], nums["rank_ask"])
    touch_buy, touch_sell = touch_volume(item.recent, bid, ask)
    # The empirical pace groups and dip label compare the displayed quote with the actual
    # trailing buckets. Only the forward fill estimates below use the baseline blend.
    observed_sell = touch_sell if shown == ask else touch_volume(item.recent, bid, shown)[1]
    nums.update(touch_buy=touch_buy, touch_sell=observed_sell)
    nums.update(features.side_hourly_volumes(item.recent, len(item.recent_ts)))
    ratio = tod_ratio(item.recent_ts, ctx.now, horizon, w, ctx.display_tz)
    g = params.trailing_flow_weight
    if g < 1:  # 1 is the trailing hour alone, exactly as before the blend
        usual_buy, usual_sell = features.median_hourly_side_volumes(base, available)
        future = future_weight(ctx.now, horizon, w, ctx.display_tz)
        scale_buy = flow_blend(
            sum(b.low_vol for b in item.recent) * ratio, usual_buy * 24 * future, g
        )
        scale_sell = flow_blend(
            sum(b.high_vol for b in item.recent) * ratio, usual_sell * 24 * future, g
        )
        # The touch curve's weighting by price is kept; only the level of the flow moves.
        xvol_buy, touch_buy = xvol_buy * scale_buy, touch_buy * scale_buy
        xvol_sell, touch_sell = xvol_sell * scale_sell, touch_sell * scale_sell
        nums.update(flow_scale_buy=scale_buy, flow_scale_sell=scale_sell)
    reasons, sized = _max_order_session(
        item,
        params,
        ctx,
        nums,
        flags,
        ratio,
        (bid, profit, xvol_buy, xvol_sell, touch_buy, touch_sell),
    )
    return result(reasons, **quote, **sized)


def rank_plan(
    cands: Sequence[Candidate],
    params: Params,
    ctx: Context,
    free_slots: int | None = None,
    mode: str = "session",
) -> tuple[list[Candidate], dict]:
    """One offer per free slot: max_order.plan for Flip now, overnight_rule.plan for Overnight."""
    slots = params.slots if free_slots is None else free_slots
    if not params.members:
        slots = min(slots, 3)
    planner = overnight_rule.plan if mode == "overnight" else max_order.plan
    return planner(cands, params, ctx, slots)
