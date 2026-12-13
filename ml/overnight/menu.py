"""One fixed evening screen, derived from closed, previously received hourly data."""

import math
from dataclasses import replace
from statistics import median

import numpy as np
import pandas as pd

from ge_advisor import settings
from ge_advisor.engine import filters
from ge_advisor.engine import overnight_rule as native
from ge_advisor.engine.model import Context
from ge_advisor.engine.tax import off_round_ask, unit_profit
from ml.roundtrip.market import DAY, HOUR
from ml.roundtrip.quotes import _buckets, templates
from ml.roundtrip.selection import family

CAPITALS = (14_000_000, 100_000_000, 250_000_000)
DEPTHS = (5, 1, 3, 8)
START = 20 * HOUR
SLOTS = 8
INPUTS = (
    "depth",
    "bid",
    "unit_profit",
    "margin",
    "qty",
    "spend_share",
    "limit_share",
    "hourly_buy_vol",
    "hourly_sell_vol",
    "buy_load",
    "sell_load",
    "gp_per_day_7d",
    "two_sided_share_7d",
    "known_hours_7d",
    "z_7d",
    "volume_spike",
    "evening_hours",
    "native_score",
    "native_frequency",
    "nights_used",
    "weekday",
    "quoted_spread",
    "recent_low_move",
    "recent_high_move",
    "recent_low_share",
    "recent_high_share",
    "reach",
    "repeat_reach",
    "paired",
    "exit_support",
    "buy_share",
    "both_share",
    "without_best_share",
    "unmatched_share",
    "bad_mark",
    "average_markdown",
)
COLUMNS = ("ts", "capital", "item_id", "family", "buy_limit", "ask", "native_pick", *INPUTS)


def _evening(by_ts, known, t):
    """The known hourly buckets of the evening that ends at t, as the rule defines it."""
    return [
        b
        for h in range(t - native.EVENING_HOURS * HOUR, t, HOUR)
        if h in known and (b := by_ts.get(h)) is not None
    ]


def _night_history(item, at, params):
    """Analogous price crossings on prior nights. These are features, never settlements."""
    by_ts = {b.ts: b for b in item.baseline}
    rows = []
    for t, buy, sell in native.usable_nights(at, params, "UTC", item.baseline_ts):
        evening = _evening(by_ts, item.baseline_ts, t)
        lows = [b.avg_low for b in evening if b.avg_low]
        highs = [b.avg_high for b in evening if b.avg_high]
        if not lows or not highs:
            continue
        low = median(lows)
        ask = off_round_ask(max(1, round(median(highs)) - 1), item.exempt)
        buyers = [by_ts[h] for h in buy if h in by_ts and by_ts[h].avg_low]
        morning = [by_ts[h] for h in sell if h in by_ts]
        demand = sum(b.high_vol for b in morning if b.avg_high and b.avg_high >= ask)
        last = next((b.avg_low for b in reversed(morning) if b.avg_low), 0)
        rows.append((low, buyers, demand, native.net(last, item.exempt)))
    return rows


def _analog(history, depth, qty):
    """Use 10% of observed hourly volume as a capacity proxy, ignoring queue priority."""
    reach = pair = exit_ok = bad = repeated = 0
    entered = cleared = best = downside = 0
    for low, buyers, demand, mark in history:
        bid = math.floor(low * (1 - depth / 100))
        flow = [b.low_vol for b in buyers if b.avg_low <= bid and b.low_vol]
        can_buy = min(qty, sum(flow) // 10)
        can_sell = min(can_buy, demand // 10)
        reach += bool(can_buy)
        repeated += len(flow) >= 2
        pair += bool(can_sell)
        exit_ok += demand >= 10 * qty
        entered += can_buy
        cleared += can_sell
        best = max(best, can_sell)
        bad += can_buy > can_sell and mark < bid
        downside += (can_buy - can_sell) * max(0, bid - mark) / max(1, bid)
    n = max(1, len(history))
    return dict(
        reach=reach / n,
        repeat_reach=repeated / n,
        paired=pair / n,
        exit_support=exit_ok / n,
        buy_share=entered / (n * qty),
        both_share=cleared / (n * qty),
        without_best_share=(cleared - best) / (max(1, n - 1) * qty),
        unmatched_share=(entered - cleared) / max(1, entered),
        bad_mark=bad / n,
        average_markdown=downside / max(1, entered - cleared),
    )


def _recent(item, at, candidate):
    observations = [b for b in item.baseline if b.ts >= at - DAY]
    nums = candidate.numbers
    lo = [b.avg_low for b in observations if b.avg_low]
    hi = [b.avg_high for b in observations if b.avg_high]
    return dict(
        recent_low_move=nums["evening_low"] / median(lo) - 1,
        recent_high_move=nums["evening_high"] / median(hi) - 1,
        recent_low_share=sum(p <= candidate.bid for p in lo) / len(lo),
        recent_high_share=sum(p >= candidate.ask for p in hi) / len(hi),
    )


def options(item, candidate, params, ctx, history):
    n = candidate.numbers
    recent = _recent(item, ctx.now, candidate)
    for depth in DEPTHS:
        bid = math.floor(n["evening_low"] * (1 - depth / 100))
        if bid < 1:
            continue
        edge = unit_profit(bid, candidate.ask, item.exempt)
        qty = min(2 * item.buy_limit, ctx.bankroll // SLOTS // bid)
        if filters.unit_profit_floor(edge, params.min_unit_profit) or qty < 1:
            continue
        if depth == 5 and (bid, edge, qty) != (candidate.bid, candidate.unit_profit, candidate.qty):
            raise ValueError("The reference order changed")
        yield dict(
            ts=ctx.now,
            capital=ctx.bankroll,
            item_id=item.item_id,
            family=family(item.item_id),
            buy_limit=item.buy_limit,
            bid=bid,
            ask=candidate.ask,
            qty=qty,
            native_pick=candidate.selected,
            depth=depth,
            unit_profit=edge,
            margin=edge / bid,
            spend_share=qty * bid / (ctx.bankroll // SLOTS),
            limit_share=qty / item.buy_limit,
            hourly_buy_vol=n["hourly_buy_vol"],
            hourly_sell_vol=n["hourly_sell_vol"],
            buy_load=qty / max(1, 8 * n["hourly_buy_vol"]),
            sell_load=qty / max(1, 2 * n["hourly_sell_vol"]),
            gp_per_day_7d=n["gp_per_day_7d"],
            two_sided_share_7d=n["two_sided_share_7d"],
            known_hours_7d=n["known_hours_7d"],
            z_7d=n["z_7d"],
            volume_spike=n.get("volume_spike", -1.0),
            evening_hours=n["evening_hours"],
            native_score=candidate.ep,
            native_frequency=n["fill_frequency"],
            nights_used=n["nights_used"],
            weekday=(ctx.now // DAY + 3) % 7,
            quoted_spread=n["evening_high"] / n["evening_low"] - 1,
            **recent,
            **_analog(history, depth, qty),
        )


def _screen(market, at, params, contexts):
    stamp, entries = market.catalogue(at)
    items = templates(market, entries)
    idx = market.hour.known(at, 15 * DAY)
    clock = idx * HOUR + market.hour.start
    times = tuple(clock.tolist())
    known = frozenset(times)
    data = market.hourly(idx, list(items))
    trail = clock >= at - 7 * DAY
    eve = clock >= at - 4 * HOUR
    rows = {c: [] for c in contexts}
    passing = {}
    for j, template in items.items():
        bars = data[j]
        if min(np.count_nonzero(bars[k][eve]) for k in ("low", "high")) < 2:
            continue
        both = np.count_nonzero((bars["low"] > 0) & (bars["high"] > 0) & trail)
        if both < native.MIN_TWO_SIDED * int(trail.sum()):
            continue
        item = replace(template, baseline=_buckets(times, bars), baseline_ts=known)
        for capital, ctx in contexts.items():
            c = native.evaluate(item, params, ctx)
            if c.passed:
                rows[capital].append(c)
                passing[item.item_id] = item
    return stamp, idx, passing, rows


def menu(market, at, capitals=CAPITALS):
    if at % DAY != START or at < market.hour.start + 15 * DAY or at > market.stop:
        raise ValueError("Need 15 days of history ending at 20:00 UTC")
    if not capitals or len(set(capitals)) != len(capitals) or min(capitals) < SLOTS:
        raise ValueError("Choose distinct funded accounts")
    params = replace(settings.load_params("overnight"), play_start_h=4, play_end_h=6)
    if (params.horizon_h, params.overnight_depth, params.comparable_days) != (8, 0.05, 14):
        raise ValueError("Unexpected overnight configuration")
    contexts = {c: Context(at, c, c, display_tz="UTC", slots=SLOTS) for c in capitals}
    stamp, idx, passing, rows = _screen(market, at, params, contexts)
    history = {i: _night_history(item, at, params) for i, item in passing.items()}
    result = []
    for capital, ctx in contexts.items():
        ranked, meta = native.plan(rows[capital], params, ctx, SLOTS)
        for c in ranked:
            result.extend(options(passing[c.item_id], c, params, ctx, history[c.item_id]))
        if (
            sum(r["capital"] == capital and r["native_pick"] and r["depth"] == 5 for r in result)
            != meta["plan_selected"]
        ):
            raise ValueError("The reference board changed")
    frame = pd.DataFrame(result, columns=COLUMNS)
    if not np.isfinite(frame[list(INPUTS)].to_numpy(float)).all():
        raise ValueError("Nonfinite overnight features")
    audit = dict(catalogue=stamp, hours=len(idx), latest=int(market.hour.seen[idx].max(initial=0)))
    return frame, audit
