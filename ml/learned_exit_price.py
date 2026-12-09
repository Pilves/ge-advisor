"""Choose one exit price from receipt-qualified buyer prints and the frozen ask trajectories."""

import math
from dataclasses import dataclass
from statistics import median

from ge_advisor.engine.tax import net_proceeds
from ml.frozen_ask import prior

DELAY_S = 1800
HORIZON_S = 5400
TIE_GP = 0.000001


@dataclass(frozen=True)
class QuoteDecision:
    ask: int
    reason: str
    salvage_net: int | None = None
    # Price, expected sold units, and expected ticket gain incl marked unsold units (GP).
    candidates: tuple[tuple[int, float, float], ...] = ()


def decision(
    model, ts, item_id, bid, native_ask, qty, exempt, known, bars, *, allow_retrospective=False
):
    """Assess each alternative once at the native planned size using only facts known at ts."""
    if (
        model is None
        or type(exempt) is not bool
        or not all(type(v) is int and v > 0 for v in (ts, item_id, bid, native_ask, qty))
        or net_proceeds(native_ask, exempt) <= bid
    ):
        return QuoteDecision(native_ask, "unsupported_terms")
    if tuple(known) != tuple(prior(ts)) or any(b.ts not in known for b in bars):
        return QuoteDecision(native_ask, "market_coverage")
    highs = sorted(b.avg_high for b in bars if b.high_vol > 0 and b.avg_high is not None)
    lows = [b.avg_low for b in bars if b.low_vol > 0 and b.avg_low is not None]
    if min(len(highs), len(lows)) < 6:
        return QuoteDecision(native_ask, "side_coverage")
    low = math.floor(highs[(len(highs) - 1) // 4])
    high = math.floor(highs[-2])
    prices = [native_ask]
    if low < native_ask and net_proceeds(low, exempt) > bid:
        prices.append(low)
    if high > native_ask:
        prices.append(high)
    salvage = min(bid, net_proceeds(math.floor(median(lows)), exempt))
    if len(prices) == 1:
        return QuoteDecision(native_ask, "one_legal_price", salvage)
    scores = []
    for price in prices:
        sold = model.scenario_units(
            ts,
            item_id,
            price,
            qty,
            HORIZON_S,
            known,
            bars,
            start_after_seconds=DELAY_S,
            allow_retrospective=allow_retrospective,
        )
        if sold is None or not math.isfinite(sold) or not 0 <= sold <= qty:
            return QuoteDecision(native_ask, "model_abstained", salvage)
        scores.append((price, sold, sold * (net_proceeds(price, exempt) - salvage)))
    best = max(score for _, _, score in scores)
    tied = [p for p, _, score in scores if best - score <= TIE_GP]
    chosen = min(tied, key=lambda p: (p != native_ask, abs(p - native_ask), p))
    reason = (
        "native_won" if chosen == native_ask else "raised" if chosen > native_ask else "lowered"
    )
    common = qty * (salvage - bid)
    return QuoteDecision(chosen, reason, salvage, tuple((p, s, v + common) for p, s, v in scores))


def choose(
    model, ts, item_id, bid, native_ask, qty, exempt, known, bars, *, allow_retrospective=False
):
    """Return one integer ask, keeping the native price whenever the registered model abstains."""
    return decision(
        model,
        ts,
        item_id,
        bid,
        native_ask,
        qty,
        exempt,
        known,
        bars,
        allow_retrospective=allow_retrospective,
    ).ask
