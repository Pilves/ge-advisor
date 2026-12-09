"""Open-offer checks and held-position advice (PLAN §5.8). The v1 rule is deliberately simple until
the trade log has data to calibrate a better one; the numbers a smarter rule would use (gap in sigma
units, age, capital tied up) are returned alongside so the owner can judge.
Pure: no I/O, no clock."""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from ge_advisor.engine.features import mad_sigma
from ge_advisor.engine.model import Bucket, Params
from ge_advisor.engine.tax import break_even_ask, net_proceeds, off_round_ask

HOUR = 3600
BUCKET_S = 300
RECENT_S = 900
MIN_OBSERVATIONS = 2
# Research r9 (s07, hold-out): of 51,635 asks the slot verdict called Behind, the market traded at
# the ask again within 2 h in 76% (73% of the asks never reached since listing; 75-77% in every
# liquidity band). The owner's own lowered asks: 78% of 50. A market-wide figure, not per item.
COMEBACK = "buyers return to a price like this within 2 h about 3 times in 4"


@dataclass(frozen=True)
class PositionAdvice:
    break_even: int  # smallest ask that recovers avg cost after tax
    suggested_ask: int | None
    market: float | None  # recent median instant-buy price (avg_high), the price buyers pay
    verdict: str  # "sell" | "hold" | "cut" | "no data"
    reasons: tuple[str, ...]
    numbers: dict[str, float | int | None]


@dataclass(frozen=True)
class CutCheck:
    loss: int  # gp per unit lost selling at the market ask
    loss_fraction: float  # loss / cost
    age_h: float | None  # None when the buy time is unknown
    too_lossy: bool
    too_old: bool

    @property
    def cut(self) -> bool:
        return self.too_lossy or self.too_old


def cut_check(
    *,
    unit_cost: int,
    ask: int,
    exempt: bool,
    held_since: int | None,
    now: int,
    params: Params,
) -> CutCheck:
    """Whether to sell under break-even now instead of waiting: selling at `ask` loses at least
    `params.cut_loss_fraction` of the cost, or the units have been held at least
    `params.max_hold_h` (with `held_since` None, the loss alone decides)."""
    loss = unit_cost - net_proceeds(ask, exempt)
    fraction = loss / unit_cost if unit_cost > 0 else 0.0
    age_h = None if held_since is None else (now - held_since) / HOUR
    return CutCheck(
        loss,
        fraction,
        age_h,
        fraction >= params.cut_loss_fraction,
        age_h is not None and age_h >= params.max_hold_h,
    )


def market_ask(buckets: Sequence[Bucket], now: int) -> int | None:
    """The 15-min price: 1 gp under the median instant-buy average of the closed buckets ending in
    the last 15 minutes (the screener's fresh-ask anchor), None with fewer than MIN_OBSERVATIONS.
    The one list-price anchor for held stock, on the slot board and on Your items."""
    prices = recent_prices(buckets, "sell", now)
    if len(prices) < MIN_OBSERVATIONS:
        return None
    return max(1, round(statistics.median(prices)) - 1)  # floored at a valid GE price


def recent_prices(buckets: Sequence[Bucket], side: str, now: int, since: int = 0) -> list[float]:
    """Prices from closed intervals ending within fifteen minutes, one observation per bucket.

    Global feed freshness does not establish freshness of this item's exit market. Averages
    are only references; two observed intervals still do not establish executable liquidity.
    """
    seen = {}
    for b in buckets:
        if b.ts < since or not 0 <= now - (b.ts + BUCKET_S) <= RECENT_S:
            continue
        price, volume = (b.avg_low, b.low_vol) if side == "buy" else (b.avg_high, b.high_vol)
        if price is not None and price > 0 and volume > 0:
            seen[b.ts] = price
    return list(seen.values())


def advise_position(
    *,
    qty: int,
    avg_cost: int,
    held_since: int,
    now: int,
    buckets: Sequence[Bucket],
    params: Params,
    exempt: bool,
) -> PositionAdvice:
    """Sell, hold or cut a held position. `buckets` are the item's most recent `params.k_recent`
    usable 5m buckets, ascending."""
    be = break_even_ask(avg_cost, exempt)
    age_h = (now - held_since) / HOUR
    prices = recent_prices(buckets, "sell", now)
    numbers: dict[str, float | int | None] = {
        "qty": qty,
        "avg_cost": avg_cost,
        "capital_tied": qty * avg_cost,
        "held_since": held_since,
        "age_h": age_h,
        "break_even": be,
        "n_buckets": len(prices),
        "cut_loss_fraction": params.cut_loss_fraction,
        "max_hold_h": params.max_hold_h,
    }
    if len(prices) < MIN_OBSERVATIONS:
        reasons = (
            f"Only {len(prices)} recent instant-buy trade intervals; need {MIN_OBSERVATIONS} "
            f"closed intervals ending within 15 minutes to price an exit. Break-even is {be:,} gp.",
        )
        return PositionAdvice(be, None, None, "no data", reasons, numbers)

    market = statistics.median(prices)
    best_ask = off_round_ask(market_ask(buckets, now), exempt)
    unit_pnl = net_proceeds(best_ask, exempt) - avg_cost
    sigma = mad_sigma(prices)
    numbers.update(
        market=market,
        best_ask=best_ask,
        unit_pnl=unit_pnl,
        sigma_high=sigma,
        gap_sigma=(be - market) / sigma if sigma else None,
    )

    if best_ask >= be:
        reasons = (
            f"Buyers' median {market:,.0f} gp clears your break-even of {be:,} gp: ask "
            f"{best_ask:,} gp for {unit_pnl:,} gp/unit after tax.",
        )
        return PositionAdvice(be, best_ask, market, "sell", reasons, numbers)

    # avg_cost > 0 here: a free position always clears break-even.
    check = cut_check(
        unit_cost=avg_cost,
        ask=best_ask,
        exempt=exempt,
        held_since=held_since,
        now=now,
        params=params,
    )
    loss, loss_fraction = check.loss, check.loss_fraction
    numbers.update(loss_per_unit=loss, loss_total=loss * qty, loss_fraction=loss_fraction)
    too_lossy, too_old = check.too_lossy, check.too_old
    out = [
        f"Buyers' median {market:,.0f} gp is under your break-even of {be:,} gp: selling at "
        f"{best_ask:,} gp loses {loss:,} gp/unit ({loss_fraction:.1%} of cost)."
    ]
    if too_lossy:
        out.append(f"That's at least the {params.cut_loss_fraction:.1%} cut threshold.")
    if too_old:
        out.append(f"Held {age_h:.1f} h, at least the {params.max_hold_h:g} h limit.")
    if too_lossy or too_old:
        # v1: past either limit, waiting for a rebound is a bet the data can't back yet, so take
        # the loss and free the capital and the slot.
        out.append(f"Cut: ask {best_ask:,} gp, accept the loss and free the capital.")
        return PositionAdvice(be, best_ask, market, "cut", tuple(out), numbers)
    out.append(
        (
            "The loss cut is off"
            if params.cut_loss_fraction >= 1
            else f"Under the {params.cut_loss_fraction:.1%} cut threshold"
        )
        + f" and held {age_h:.1f} of {params.max_hold_h:g} h: hold at break-even; {COMEBACK}."
    )
    return PositionAdvice(be, be, market, "hold", tuple(out), numbers)


def probable_fill(*, crossing: int | None, remaining: int, capture: float) -> str:
    """Estimate, not an observation, of what an offer did while it was not observed: compare the
    fills `capture` x crossing volume would give with the remaining quantity. "likely_filled",
    "partly", "unlikely" (less than one unit expected) or "unknown" (no complete market data)."""
    if crossing is None:
        return "unknown"
    expected = capture * crossing
    if expected >= remaining:
        return "likely_filled"
    if expected >= 1:
        return "partly"
    return "unlikely"
