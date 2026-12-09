"""One call per GE slot and per held item: is the offer filling, is its price where trades are
happening, and the single next step with a number to copy.

Rules for an active offer, first match wins (research r5 replayed them on the owner's own offers):
  filling    a fill in the last FILLING_S
  at_market  a trade on the offer's side reached its price in the last RECENT_S
  behind     the freshest trade on its side (within LOOKBACK_S) is beyond its price: move 1 gp past
             that trade. A buy whose new price would keep less than the buy list's own floor at
             the exit price (buy_exit) becomes no_margin (cancel). A bid placement test buy
             (engine/placement.py) is held at its price instead until `test_until`, while that
             price still keeps the minimum unit profit at the exit price: raising it to 1 gp over
             the market would undo the test. A sell is first held at
             its ask (hold) until SELL_PATIENCE_S have passed without a fill or a trade at its
             price since it was placed; then it is lowered, but under its known break-even only
             to break-even (hold; an ask already at or under it is kept). When
             positions.cut_check says so it is cut to the market at once (the loss is shown),
             patience or not.
  no_trades  nothing on its side recently; dead (free the slot) once without a fill for
             DEAD_BUY_S / DEAD_SELL_S (since placement or the last fill)
With Params.bid_life_min set, a session buy (not overnight, not in a running placement test)
that has rested that long since placement and has not filled in FILLING_S comes first: life_over
(cancel), so the slot goes to the next pick.
With Params.bank_relist set, a sell past its patience is neither lowered nor held: bank (cancel,
keep the rest off the GE, free the slot), and relist_call says when those units list again.
Market evidence from before the offer was placed counts: it says where the market is.
Every margin a buy's call states or checks is at buy_exit, the price its units would list at.
Cancelling a Filling or At market buy whose own price keeps under a floor there was replayed on
the owner's offers (research r23) and cost money at every floor tried, so those stay Keep with
the margin shown; refusing a raise under the buy list's own floor paid.
Held and just-bought items list at the higher of the ask quoted with the buy and the 15-min price,
with the same hold / cut rule under break-even (see held_call). Research r9 (s06, s07, s10)
replaced lowering a sell under break-even: the market comes back to such asks about 3 times in 4
within 2 h, and a break-even floor beat lowering in every replay cell.

Buy offers fill against instant-sells (bucket avg_low, /latest low); sell offers against
instant-buys (avg_high, high). Pure: no I/O, no clock.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

from ge_advisor.engine import filters
from ge_advisor.engine.end_of_session import cancel_cash, freed_gp
from ge_advisor.engine.model import Bucket, Params
from ge_advisor.engine.positions import COMEBACK, CutCheck, cut_check, market_ask
from ge_advisor.engine.start_of_day import open_bid_call
from ge_advisor.engine.tax import (
    TAX_CAP,
    TAX_RATE_PERCENT,
    break_even_ask,
    net_proceeds,
    off_round_ask,
    tax,
)

BUCKET_S = 300
FILLING_S = 600
RECENT_S = 900
LOOKBACK_S = 1800
# Research r11 (s05, thin evidence: one day of real offers): of 24 bids still at zero fills
# 15 min after placement, 2 ever filled; in session the owner already cancels them, so this
# mostly frees cash in bids left resting. Only reached when nothing better applies (filling,
# at market, a raise or a no-margin cancel come first). Sells keep 30 min.
DEAD_BUY_S = 900
DEAD_SELL_S = 1800
# Research r12 (s13, the r9 s06 replay): among holding a Behind sell for 0, 30 min, 1 h, 2 h, 3 h
# or for good before lowering it, 2 h was within noise of the best rule in every cell with an
# evidence-based fill model (both plans, 2 h and 6 h deadlines), chosen on TRAIN, confirmed on TEST.
SELL_PATIENCE_S = 2 * 3600
# Bank and relist (Params.bank_relist), as registered in research r35's bank-relist-protocol: banked
# units stay off the GE at least RELIST_REST_S; a relist is judged on the buyer flow of the last
# RELIST_WINDOW_S and comes off again once it has rested that long without a trade at its ask.
RELIST_REST_S = 1800
RELIST_WINDOW_S = 1800
FINISHED = ("BOUGHT", "SOLD", "CANCELLED_BUY", "CANCELLED_SELL")

Latest = tuple[int | None, int | None, int | None, int | None]  # high, high_time, low, low_time


@dataclass(frozen=True)
class Trade:
    at: int  # end of the 5m bucket, or the time of a single /latest print
    price: float  # the bucket's average, or the print


@dataclass(frozen=True)
class Call:
    """verdict: filling | at_market | behind | hold | cut | no_margin | no_trades | dead |
    window_over | life_over | bank | stale | no_price | personal_buy (active offers),
    buy_complete | sell_complete (finished slots), list | hold | cut | no_trades | stale
    (held items), banked (relist_call: units off the GE that stay off). action: None |
    "reprice" (move the offer to `price`) | "cancel" (free the slot) | "list" (sell `qty` at
    `price`) | "collect"."""

    verdict: str
    action: str | None = None
    price: int | None = None
    qty: int | None = None
    unit_profit: int | None = None  # after tax, at `price`, else at the offer's own price
    total_gp: int | None = None  # unit_profit x qty; negative is a loss
    break_even: int | None = None
    collect_gp: int | None = None
    collect_qty: int | None = None
    market: int | None = None  # the freshest trade on the offer's side, rounded
    market_age_s: int | None = None
    exit_price: int | None = None  # buys: what the items would list at now
    idle_s: int | None = None  # time since the last fill, or since placement
    reasons: tuple[str, ...] = ()
    note: str | None = None  # hold and cut: the short reason shown next to the step
    # held and bought stock: "planned" | "market" | "break_even" | "relist"
    basis: str | None = None
    collect_minimum: bool = False  # aggregate sale prices permit more than one after-tax return


def fund_bid_raise(call: Call, bid: int, escrow: int, cash: int) -> tuple[Call, int]:
    """Size a replacement buy using its refundable escrow and the uncommitted carried coins.

    Return the call and how many carried coins it uses. Excess escrow stays out of the
    new-buy budget until the snapshot confirms collection.
    """
    price = call.price
    qty = min(call.qty, (escrow + cash) // price)
    reserved = max(0, qty * price - escrow)
    if qty == call.qty:
        return call, reserved
    reason = f"The bid returns {escrow:,} gp and {cash:,} gp is available from carried coins."
    if qty == 0:
        unit = None if call.unit_profit is None else call.unit_profit + price - bid
        return replace(
            call,
            verdict="hold",
            action=None,
            price=None,
            qty=None,
            unit_profit=unit,
            total_gp=None,
            note="insufficient coins to raise",
            reasons=(
                reason,
                f"Keep the bid at {bid:,} gp until one unit at {price:,} is affordable.",
            ),
        ), 0
    return replace(
        call,
        qty=qty,
        total_gp=None if call.unit_profit is None else qty * call.unit_profit,
        reasons=(*call.reasons, reason, f"Replace the bid with {qty:,} units at {price:,} gp."),
    ), reserved


def trades(
    buckets: Sequence[Bucket], latest: Latest | None, *, fills: str, now: int
) -> list[Trade]:
    """Trades that fill offers on side `fills` ("buy": instant-sells, "sell": instant-buys) in
    the last LOOKBACK_S, oldest first. Open buckets and future prints are ignored."""
    buy = _side(fills)
    out = []
    for b in buckets:
        price, volume = (b.avg_low, b.low_vol) if buy else (b.avg_high, b.high_vol)
        end = b.ts + BUCKET_S
        if price is not None and price > 0 and volume > 0 and 0 <= now - end <= LOOKBACK_S:
            out.append(Trade(end, price))
    if latest is not None:
        high, high_time, low, low_time = latest
        price, at = (low, low_time) if buy else (high, high_time)
        if price is not None and price > 0 and at is not None and 0 <= now - at <= LOOKBACK_S:
            out.append(Trade(at, float(price)))
    out.sort(key=lambda t: t.at)
    return out


def is_finished(state: str, qty: int, filled: int) -> bool:
    """A finished offer, also one GE Bridge still reports as BUYING or SELLING with every unit
    filled (seen live: a sell at 132 / 132 still SELLING)."""
    return state in FINISHED or 0 < qty <= filled


def list_price(buckets: Sequence[Bucket], latest: Latest | None, now: int) -> Trade | None:
    """1 gp under the freshest instant-buy (what a quick sell lists at), with that trade's time;
    None without one in LOOKBACK_S."""
    sold = trades(buckets, latest, fills="sell", now=now)
    return Trade(sold[-1].at, _past(sold[-1].price, buy=False)) if sold else None


@dataclass(frozen=True)
class Exit:
    price: int
    basis: str  # "planned" | "market" | "print"
    at: int | None = None  # basis "print": the time of that trade


def buy_exit(
    buckets: Sequence[Bucket], latest: Latest | None, quoted_ask: int | None, now: int
) -> Exit | None:
    """The price a buy's units would list at now: what held_call lists them at before its
    break-even floor, the higher of the ask quoted with the buy (a linked app pick, "planned")
    and the 15-min price (positions.market_ask, "market"). Without either, 1 gp under the
    freshest instant-buy in LOOKBACK_S ("print": one trade, so noisy, but the only evidence);
    None without that either."""
    market = market_ask(buckets, now)
    if quoted_ask is not None and (market is None or quoted_ask >= market):
        return Exit(quoted_ask, "planned")
    if market is not None:
        return Exit(market, "market")
    newest = list_price(buckets, latest, now)
    return None if newest is None else Exit(newest.price, "print", newest.at)


def floor_gp(bid: int, params: Params) -> int:
    """The least gp after tax a unit bought at `bid` must keep for Buy now to list it: the minimum
    unit profit, and min_margin_fraction of the bid (taken in whole basis points and rounded up to
    the gp, so the comparison is exact)."""
    bp = round(params.min_margin_fraction * 10_000)
    return max(params.min_unit_profit, -(-bid * bp // 10_000))


def slot_call(
    *,
    side: str,
    state: str,
    price: int,
    qty: int,
    filled: int,
    spent: int,
    placed_at: int,
    last_fill_at: int | None,
    now: int,
    buckets: Sequence[Bucket],
    latest: Latest | None,
    stale: bool,
    unit_cost: int | None,
    held_since: int | None,
    exempt: bool,
    params: Params,
    collected_qty: int | None = 0,
    collected_gp: int | None = 0,
    history: Sequence[Bucket] = (),
    placed_known: bool = True,
    quoted_ask: int | None = None,
    test_until: int | None = None,
    window_end: int | None = None,
    item_id: int | None = None,
    relist: bool = False,
) -> Call:
    """The call for one GE slot. `unit_cost`: sells, the listed units' average cost (None when
    unknown); finished buys, the average price paid. `held_since`: sells, when the oldest listed
    unit was bought (None when unknown). `spent` is the slot's cumulative gp (paid for buys,
    received before tax for sells). `history`: sells, the item's closed buckets since the offer was
    placed or for the last SELL_PATIENCE_S, whichever is shorter, so the patience clock sees a
    trade at the ask older than `buckets` reach; without them it runs from placement or the last
    fill. `placed_known` False: `placed_at` is only when the slot was last seen, so patience can't
    be timed and a Behind sell is lowered at once, as before patience. `quoted_ask`: buys, the
    ask the app quoted with the buy when it was a linked pick (see buy_exit and held_call).
    `test_until`: buys placed at a bid placement test row's bid, the end of the test's horizon.
    `window_end`: buys linked to an overnight pick, the end of its recorded buy window.
    `item_id`: identifies GE bond purchases, which only receive collection instructions.
    `relist`: sells, the listing of units banked before (Params.bank_relist), so its patience is
    RELIST_WINDOW_S."""
    buy = _side(side)
    bond_purchase = buy and item_id == filters.TRADEABLE_BOND
    if bond_purchase:
        reason = "GE-bought bonds arrive untradeable. Conversion costs 10% of the GE guide price."
        if not is_finished(state, qty, filled):
            return Call("personal_buy", reasons=(reason,))
        unit_cost = None  # Collection is possible, ordinary resale is not.
    min_unit_profit = params.min_unit_profit
    if is_finished(state, qty, filled):
        call = _finished(
            buy, price, qty, filled, spent, now, buckets, stale, unit_cost, exempt, params,
            quoted_ask, collected_qty, collected_gp,
        )  # fmt: skip
        return replace(call, reasons=(*call.reasons, reason)) if bond_purchase else call
    if price <= 0:
        return Call("no_price", reasons=("GE Bridge reported no price for this offer.",))
    # An overnight pick is left at its price while its buy window runs and cancelled once it has
    # ended, as the Start of day checklist decides (start_of_day.open_bid_call): by the clock, so
    # also while prices are stale.
    night = None
    if buy and window_end is not None:
        night = open_bid_call(
            price, qty, spent, window_end, now, filled=filled, collected_gp=collected_gp
        )
    if stale and not (night is not None and night.action == "cancel"):
        return Call("stale", reasons=("Market prices are stale, so this offer isn't judged.",))
    remaining = qty - filled
    idle = now - (last_fill_at if last_fill_at is not None else placed_at)
    same = trades(buckets, latest, fills=side, now=now)
    fresh = same[-1] if same else None
    exit_at = buy_exit(buckets, latest, quoted_ask, now) if buy else None
    exit_price = exit_at.price if exit_at is not None else None
    be = break_even_ask(unit_cost, exempt) if not buy and unit_cost is not None else None
    who = "Sellers filled bids at" if buy else "Buyers paid"
    context = dict(
        break_even=be,
        market=round(fresh.price) if fresh else None,
        market_age_s=now - fresh.at if fresh else None,
        exit_price=exit_price,
        idle_s=idle,
    )

    def earn(at: int) -> int | None:
        if buy:
            return None if exit_price is None else net_proceeds(exit_price, exempt) - at
        return None if unit_cost is None else net_proceeds(at, exempt) - unit_cost

    def call(verdict, reasons, action=None, at=None, n=None, note=None, **extra):
        unit = earn(at if at is not None else price)
        total = None if unit is None or n is None else unit * n
        return Call(
            verdict, action, at, n, unit, total, reasons=tuple(reasons), note=note, **context,
            **extra,
        )  # fmt: skip

    def selling_at(verb: str = "selling") -> str:
        why = "the 15-min price"
        if exit_at.basis == "planned":
            why = "the ask this buy was planned at"
        elif exit_at.basis == "print":
            why = f"no 15-min price yet: 1 gp under the instant-buy {_ago(now - exit_at.at)}"
        return f"{verb} at {exit_price:,} ({why})"

    def margin_note(at: int) -> str | None:
        if not buy:
            return None
        if exit_at is None:
            return "No instant-buys in 30 min, so the margin can't be checked."
        return f"{selling_at('Selling')} leaves {earn(at):,} gp each after tax."

    def bought_listing() -> list[str]:
        """Where the units a buy has bought so far list (held_call), for a call to cancel it."""
        in_box = max(0, filled - collected_qty) if collected_qty is not None else 0
        if not in_box or spent <= 0:
            return []
        bought = held_call(
            qty=in_box, unit_cost=-(-spent // filled), now=now, buckets=buckets, stale=False,
            exempt=exempt, held_since=None, params=params, quoted_ask=quoted_ask,
        )  # fmt: skip
        if bought.price is None:
            return []
        return [f"List the {in_box:,} bought so far at {bought.price:,}."]

    if night is not None and night.action == "cancel":
        why = [
            f"This overnight pick's buy window ended {_ago(now - window_end)}: cancel what is "
            f"left; that returns {'at least ' if collected_gp is None else ''}{night.frees:,} gp "
            "for today's picks."
        ]
        return call(
            "window_over", why + bought_listing(), "cancel", n=remaining, collect_gp=night.frees
        )
    life = params.bid_life_min * 60
    testing = test_until is not None and now < test_until
    ends = (
        life_ends_at(placed_at, params, placed_known=placed_known, test_until=test_until,
                     window_end=window_end)
        if buy
        else None
    )  # fmt: skip
    if (
        ends is not None
        and now >= ends
        and (last_fill_at is None or now - last_fill_at > FILLING_S)
    ):
        frees = cancel_cash(price, qty, filled, spent, collected_gp)
        why = [
            f"Placed {_ago(now - placed_at)} and {filled:,} of {qty:,} filled; the bid was "
            f"planned to rest {_span(round(life))}: cancel what is left and use the slot for "
            f"the next pick. That returns {'at least ' if collected_gp is None else ''}"
            f"{frees:,} gp."
        ]
        return call("life_over", why + bought_listing(), "cancel", n=remaining, collect_gp=frees)
    if night is not None:
        left = _span(window_end - now)
        overnight_why = (
            f"An overnight pick, bid low on purpose: keep it at {price:,} while its buy window "
            f"runs ({left} more), then cancel what is left."
        )
        overnight_note = f"overnight pick, buy window {left} more"

    reached = [t for t in same if now - t.at <= RECENT_S and _reaches(t.price, price, buy)]
    if last_fill_at is not None and 0 <= now - last_fill_at <= FILLING_S:
        why = [f"Last fill {_ago(now - last_fill_at)}; {filled:,} of {qty:,} filled."]
        return call("filling", why + _some(margin_note(price)))
    if reached:
        level = reached[-1]
        why = [
            f"{who} {round(level.price):,} {_ago(now - level.at)}: your "
            f"{'bid' if buy else 'ask'} of {price:,} is at or past that, so you're in the queue."
        ]
        if not _reaches(fresh.price, price, buy):
            why.append(
                f"The newest trade, {round(fresh.price):,} {_ago(now - fresh.at)}, is past "
                "your price: if the market stays there, you'll be behind."
            )
        return call("at_market", why + _some(margin_note(price)))
    # The hold clock (Params.hold_market_h, hold_dump_h) moves a sell nobody is buying at: not
    # one still filling or at market, nor one whose break-even is unknown.
    step = None if buy or be is None else hold_step(params, held_since, now)
    clock = market_ask(buckets, now) if step is not None else None
    if clock is not None:
        clock = off_round_ask(clock, exempt)
        floor = be if step == "market" else 0
        to = max(clock, floor)
        if to < price:
            why = [_clock_why(step, held_since, now, params)]
            if to < be:
                unit = net_proceeds(to, exempt) - unit_cost
                why.append(
                    f"{to:,} is under your break-even of {be:,}: the {remaining:,} left lose "
                    f"{-unit * remaining:,} gp."
                )
                return call(
                    "cut", why, "reprice", to, remaining, f"held over {params.hold_dump_h:g} h"
                )
            if to == be and to > clock:
                why.append(
                    f"The 15-min price is {clock:,}, under your break-even: lower only to {be:,}."
                )
            return call("behind", why, "reprice", to, remaining)
    if fresh is not None and not _reaches(fresh.price, price, buy):
        past = _past(fresh.price, buy)
        target = past if buy else off_round_ask(past, exempt)
        why = [
            f"No trade reached your {price:,} in 15 min. {who} {round(fresh.price):,} "
            f"{_ago(now - fresh.at)}; {past:,} is 1 gp past that"
            + (f", and {target:,} nets the same." if target != past else ".")
        ]
        if night is not None:
            why.append(overnight_why)
            return call("hold", why + _some(margin_note(price)), n=remaining, note=overnight_note)
        if buy and testing and (exit_price is None or earn(price) >= min_unit_profit):
            left = _span(test_until - now)
            why.append(
                f"This bid is in the bid placement test: keep it at {price:,} for {left} more so "
                "the test sees how it fills; then the usual call applies."
            )
            note = f"the placement test has {left} left"
            return call("hold", why + _some(margin_note(price)), n=remaining, note=note)
        need = floor_gp(target, params) if buy else 0
        if buy and exit_price is not None and earn(target) < need:
            keep = earn(target)
            why.append(
                f"At {target:,}, {selling_at()} keeps {keep:,} gp each after tax; "
                f"Buy now needs {need:,} ({params.min_margin_fraction * 100:g}% of the bid, at "
                f"least {min_unit_profit:,} gp): cancel rather than chase."
            )
            why.append(
                f"The {remaining:,} left would lose {-keep * remaining:,} gp."
                if keep < 0
                else f"The {remaining:,} left would keep {keep * remaining:,} gp, "
                f"{(need - keep) * remaining:,} under that floor."
            )
            if earn(price) >= min_unit_profit:
                why.append(f"Left at {price:,} it keeps {earn(price):,} each if it ever fills.")
            why += bought_listing()
            note = f"Buy now's floor {need:,}"
            return call("no_margin", why, "cancel", target, remaining, note)
        check = None
        if be is not None and target < be:
            check = cut_check(
                unit_cost=unit_cost,
                ask=target,
                exempt=exempt,
                held_since=held_since,
                now=now,
                params=params,
            )
            if check.cut:
                why.append(
                    f"{target:,} is under your break-even of {be:,}: selling the {remaining:,} "
                    f"left there loses {check.loss * remaining:,} gp."
                )
                why.append(_cut_why(check, params))
                return call("cut", why, "reprice", target, remaining, _cut_note(check))
        # Bank and relist: past its patience the sell comes off the GE and is neither lowered nor
        # held at break-even, so every sell of known placement and cost is timed. Units of
        # unknown cost have no mark to judge a relist by and keep today's call.
        if not buy and placed_known and params.bank_relist and unit_cost is not None:
            since = max(
                placed_at,
                last_fill_at or placed_at,
                last_reach(price, placed_at, now, [*buckets, *history], latest) or placed_at,
            )
            patience = RELIST_WINDOW_S if relist else SELL_PATIENCE_S
            wait = since + patience - now
            if wait > 0:
                why.append(
                    f"{'Relisted' if relist else 'Placed'}, last filled or last traded at "
                    f"{price:,} {_ago(now - since)}. Hold {_span(patience)} without a trade, then "
                    f"take what is left off the GE: {_span(wait)} to go."
                )
                note = f"off the GE in {_span(wait)} if it hasn't traded"
                return call("hold", why, n=remaining, note=note)
            why.append(
                f"No buyer paid {price:,} in {_span(now - since)}: cancel it, keep the "
                f"{remaining:,} left in your inventory and use the slot for the next pick. They "
                f"list at {price:,} again once buyers pay it."
            )
            note = f"relist at {price:,} when buyers pay it"
            return call("bank", why, "cancel", n=remaining, note=note)
        # Patience needs the placement time; an ask at break-even won't be lowered anyway.
        if not buy and placed_known and (check is None or price > be):
            since = max(
                placed_at,
                last_fill_at or placed_at,
                last_reach(price, placed_at, now, [*buckets, *history], latest) or placed_at,
            )
            wait = since + SELL_PATIENCE_S - now
            if wait > 0:
                why.append(
                    f"Placed, last filled or last traded at {price:,} {_ago(now - since)}. Hold "
                    f"{_span(SELL_PATIENCE_S)} without a trade before lowering: "
                    f"{_span(wait)} to go."
                )
                why += [_comeback_why()] + ([_cut_why(check, params)] if check else [])
                note = f"{COMEBACK}; lower in {_span(wait)} if it hasn't traded"
                return call("hold", why, n=remaining, note=note)
        if check is not None:
            # The tested policy (r9 s06) moved a Behind ask to max(market, break-even): an ask
            # above break-even comes down to it. An ask already at or under break-even (an earlier
            # cut, or one set by hand) is kept: the replay never had one, and raising is untested.
            hold = min(price, be)
            why.append(
                f"{target:,} is under your break-even of {be:,}, so "
                + (f"lower only to {be:,}." if hold < price else f"keep {price:,}.")
            )
            why += [_comeback_why(), _cut_why(check, params)]
            if hold < price:
                return call("hold", why, "reprice", hold, remaining, COMEBACK)
            return call("hold", why, n=remaining, note=COMEBACK)
        if not buy and unit_cost is None:
            why.append("Cost unknown, so no profit is claimed.")
        return call("behind", why + _some(margin_note(target)), "reprice", target, remaining)
    quiet = f"No {'instant-sells' if buy else 'instant-buys'} for this item in 30 min."
    if same:  # only trades at the price, and none of them in the last 15 min
        quiet = f"No {'instant-sells' if buy else 'instant-buys'} for this item in 15 min."
    if night is not None:
        return call("hold", [quiet, overnight_why], n=remaining, note=overnight_note)
    if idle >= (DEAD_BUY_S if buy else DEAD_SELL_S):
        why = [f"No fill in {_mins(idle)}. {quiet}"]
        return call("dead", why, "cancel")
    return call("no_trades", [quiet])


def hold_step(params: Params, held_since: int | None, now: int) -> str | None:
    """The hold clock's step for units held since `held_since`: "dump" from Params.hold_dump_h
    hours, "market" from Params.hold_market_h hours, else None (also with the age unknown)."""
    if held_since is None:
        return None
    age_h = (now - held_since) / 3600
    if 0 < params.hold_dump_h <= age_h:
        return "dump"
    if 0 < params.hold_market_h <= age_h:
        return "market"
    return None


def _clock_why(step: str, held_since: int, now: int, params: Params) -> str:
    hours = params.hold_dump_h if step == "dump" else params.hold_market_h
    floor = ", under break-even if need be" if step == "dump" else ""
    return f"Held {_span(now - held_since)}: past {hours:g} h, so list at the 15-min price{floor}."


def life_ends_at(
    placed_at: int,
    params: Params,
    *,
    placed_known: bool = True,
    test_until: int | None = None,
    window_end: int | None = None,
) -> int | None:
    """When a session bid's life (Params.bid_life_min) runs out, so that slot_call calls it
    life_over unless it filled in the last FILLING_S: its placement plus the life, or the end of a
    running placement test if later. None without a bid life, for an overnight pick (`window_end`)
    or an unknown placement time. The Sell & offers timer marks the same second."""
    if params.bid_life_min <= 0 or window_end is not None or not placed_known:
        return None
    end = math.ceil(placed_at + params.bid_life_min * 60)
    return end if test_until is None else max(end, test_until)


def held_call(
    *,
    qty: int,
    unit_cost: int | None,
    now: int,
    buckets: Sequence[Bucket],
    stale: bool,
    exempt: bool,
    held_since: int | None,
    params: Params,
    quoted_ask: int | None = None,
) -> Call:
    """Where to list `qty` carried or just-bought units of average `unit_cost` (None when unknown),
    bought from `held_since` on (None when unknown). `quoted_ask`: the ask the app quoted with the
    buy, when the buy was a linked app pick.

    The list price is the highest of the quoted ask, the 15-min price (positions.market_ask) and
    break-even, so never under break-even unless a cut condition holds (then the 15-min price).
    Research r12 (s15): re-pegging a buy to the newest print as it fills lists low, just when
    buyers pull back after the owner's buys fill (r9 s01). The higher of the quoted ask and the
    15-min price was within noise of the best in 7 of 8 evidence cells, chosen on TRAIN and
    confirmed on TEST, and beat no repricing at a 6 h deadline. Without a quoted ask, the 15-min
    price floored at break-even was within noise of the best fallback in every TRAIN cell.
    `basis` says which number won."""
    be = break_even_ask(unit_cost, exempt) if unit_cost is not None else None
    if stale:
        why = ("Market prices are stale, so there's no list price.",)
        return Call("stale", break_even=be, reasons=why)
    market = market_ask(buckets, now)
    if market is None and quoted_ask is None:
        why = "Fewer than two instant-buy buckets in 15 min, so there's no list price."
        return Call("no_trades", break_even=be, reasons=(why,))
    step = hold_step(params, held_since, now) if market is not None else None
    if step is not None:
        quoted_ask = None  # past the hold clock the ask planned with the buy no longer counts
    why = []
    if market is not None:
        why.append(f"The 15-min price is {market:,}: 1 gp under the median instant-buy.")
    if quoted_ask is not None:
        why.append(f"This buy was planned to sell at {quoted_ask:,}.")
    if step is not None:
        why.append(_clock_why(step, held_since, now, params))
    price, basis = max(
        (x for x in ((quoted_ask, "planned"), (market, "market")) if x[0] is not None),
        key=lambda x: x[0],
    )
    listed = off_round_ask(price, exempt)
    if listed != price:
        why.append(f"{listed:,} nets the same as {price:,}.")
    price = listed
    if unit_cost is None:
        why.append("Cost unknown, so no profit is claimed.")
        return Call("list", "list", price, qty, reasons=tuple(why), basis=basis)
    check = None
    if market is not None and market < be:  # a cut sells at the market, whatever was planned
        check = cut_check(
            unit_cost=unit_cost,
            ask=market,
            exempt=exempt,
            held_since=held_since,
            now=now,
            params=params,
        )
        if check.cut:
            market = off_round_ask(market, exempt)
            unit = net_proceeds(market, exempt) - unit_cost
            why.append(
                f"That's under your break-even of {be:,}: listing at {market:,} loses "
                f"{-unit * qty:,} gp."
            )
            why.append(_cut_why(check, params))
            reasons, note = tuple(why), _cut_note(check)
            return Call(
                "cut", "list", market, qty, unit, unit * qty, be, reasons=reasons, note=note,
                basis="market",
            )  # fmt: skip
    if price >= be:
        unit = net_proceeds(price, exempt) - unit_cost
        reasons = tuple(why)
        return Call("list", "list", price, qty, unit, unit * qty, be, reasons=reasons, basis=basis)
    if step == "dump":
        unit = net_proceeds(price, exempt) - unit_cost
        why.append(
            f"That's under your break-even of {be:,}: listing at {price:,} loses "
            f"{-unit * qty:,} gp."
        )
        return Call(
            "cut", "list", price, qty, unit, unit * qty, be, reasons=tuple(why),
            note=f"held over {params.hold_dump_h:g} h", basis="market",
        )  # fmt: skip
    why.append(f"That's under your break-even of {be:,}, so list at break-even instead.")
    if check is not None:
        why += [_comeback_why(), _cut_why(check, params)]
    unit = net_proceeds(be, exempt) - unit_cost
    return Call(
        "hold", "list", be, qty, unit, unit * qty, be, reasons=tuple(why), note=COMEBACK,
        basis="break_even",
    )  # fmt: skip


def relist_call(
    *,
    qty: int,
    ask: int,
    unit_cost: int,
    banked_at: int,
    now: int,
    buckets: Sequence[Bucket],
    stale: bool,
    exempt: bool,
) -> tuple[Call, int]:
    """Whether `qty` units kept off the GE list again (Params.bank_relist): they were taken off a
    sell at `ask` at `banked_at`. Returns the call and its score, which orders several lots.

    The registered rule (research r35, bank-relist-protocol, "recent buyer flow"): once the units
    have rested RELIST_REST_S, count half the volume of each closed five-minute bucket ending in
    the last RELIST_WINDOW_S (the newest six) whose instant-buy average reached `ask`, capped at
    `qty`; the score is those
    units times what `ask` keeps after tax over the units' mark, the lower of their cost and the
    newest instant-sell price after tax. A positive score lists at `ask` (verdict list, basis
    relist); anything else, missing prices included, stays off (verdict banked)."""
    be = break_even_ask(unit_cost, exempt)

    def wait(why: str) -> tuple[Call, int]:
        return Call("banked", break_even=be, reasons=(why,)), 0

    if stale:
        return wait("Market prices are stale, so no relist is judged.")
    rested = now - banked_at
    if rested < RELIST_REST_S:
        return wait(
            f"Taken off the GE {_ago(rested)}: a relist is looked at after "
            f"{_span(RELIST_REST_S)}, {_span(RELIST_REST_S - rested)} to go."
        )
    closed = [b for b in buckets if b.ts + BUCKET_S <= now]
    lows = [b.avg_low for b in closed if b.avg_low is not None]
    if not lows:
        return wait("No instant-sell price in the last hour, so no relist is judged.")
    window = [b for b in closed if b.ts > now - RELIST_WINDOW_S - BUCKET_S]
    paid = sum(b.high_vol for b in window if b.avg_high is not None and b.avg_high >= ask)
    units = min(
        qty, sum(b.high_vol // 2 for b in window if b.avg_high is not None and b.avg_high >= ask)
    )
    span = _span(RELIST_WINDOW_S)
    if not units:
        return wait(
            f"No buyer paid {ask:,} in the last {span}: it stays off the GE and lists at "
            f"{ask:,} again once buyers pay it."
        )
    mark = min(unit_cost, net_proceeds(math.floor(lows[-1]), exempt))
    gain = net_proceeds(ask, exempt) - mark
    if gain <= 0:
        return wait(
            f"Buyers paid {ask:,}, but after tax that keeps no more than the units' mark of "
            f"{mark:,}: it stays off the GE."
        )
    why = (
        f"Buyers paid {ask:,} or more for {paid:,} in the last {span}; half of each bucket, "
        f"{units:,} of your {qty:,}, counts as within reach.",
        f"List at {ask:,}. If it hasn't traded there in {span}, take it off again.",
    )
    unit = net_proceeds(ask, exempt) - unit_cost
    note = f"buyers paid your ask; off again after {span} without a trade"
    call = Call(
        "list", "list", ask, qty, unit, unit * qty, be, reasons=why, note=note, basis="relist"
    )
    return call, units * gain


def last_reach(
    price: int, placed_at: int, now: int, buckets: Sequence[Bucket], latest: Latest | None
) -> int | None:
    """When an instant-buy last reached a sell's `price` after it was placed: the end of a closed
    bucket that started after placement and whose average did, or a /latest print; None if none
    did. A bucket that straddles placement may average trades from before it, so it is left out."""
    times = [
        b.ts + BUCKET_S
        for b in buckets
        if b.avg_high is not None
        and b.high_vol > 0
        and placed_at <= b.ts
        and b.ts + BUCKET_S <= now
        and _reaches(b.avg_high, price, False)
    ]
    if latest is not None:
        high, high_time = latest[0], latest[1]
        if high is not None and high_time is not None and placed_at < high_time <= now:
            if high >= price:
                times.append(high_time)
    return max(times, default=None)


def _comeback_why() -> str:
    return (
        "Of 51,635 past asks this check called Behind, 76% were traded at again within 2 h "
        "(78% of your own lowered asks). A market-wide figure, not one for this item."
    )


def _cut_why(check: CutCheck, params: Params) -> str:
    held = (
        "the buy time is unknown"
        if check.age_h is None
        else f"held {check.age_h:.1f} h of the {params.max_hold_h:g} h limit"
    )
    if not check.cut:
        limit = (
            "the loss cut is off"
            if params.cut_loss_fraction >= 1
            else f"under the {params.cut_loss_fraction:.1%} cut threshold"
        )
        return (
            f"Selling at the market would lose {check.loss_fraction:.1%} of cost ({limit}); {held}."
        )
    out = []
    if check.too_lossy:
        out.append(
            f"selling at the market loses {check.loss_fraction:.1%} of cost, at least the "
            f"{params.cut_loss_fraction:.1%} cut threshold"
        )
    if check.too_old:
        out.append(f"held {check.age_h:.1f} h, at least the {params.max_hold_h:g} h limit")
    return "Cut: " + " and ".join(out) + ". Take the loss and free the capital."


def _cut_note(check: CutCheck) -> str:
    if check.too_lossy:
        return f"cut at {check.loss_fraction:.1%} of cost"
    return f"cut after {check.age_h:.0f} h held"


def _sale_tax_bounds(limit: int, n: int, gross: int, exempt: bool) -> tuple[int, int]:
    """Bounds on the sum of n per-unit taxes when only the sell limit and gross are known."""
    base = tax(limit, exempt)
    if exempt or not n or base == TAX_CAP:
        return n * base, n * base
    extra = gross - n * limit
    step = 100 // TAX_RATE_PERCENT
    first = step - limit % step
    # For maximum tax, pay for the cheaper first increment on each unit before the next.
    increments = min(n, extra // first)
    high = min(n * TAX_CAP, n * base + increments + (extra - increments * first) // step)
    # For minimum tax, use all tax-free headroom, then concentrate the surplus on one unit.
    taxable = max(0, extra - n * (first - 1))
    low = n * base + min(TAX_CAP - base, -(-taxable // step))
    return low, high


def _finished(
    buy,
    price,
    qty,
    filled,
    spent,
    now,
    buckets,
    stale,
    unit_cost,
    exempt,
    params,
    quoted_ask,
    collected_qty,
    collected_gp,
):
    if collected_qty is None or collected_gp is None:
        return Call(
            "buy_complete" if buy else "sell_complete",
            "collect",
            reasons=("Collection balance unknown; check the slot before using its returns.",),
        )

    if not buy:
        returned = max(0, qty - filled - collected_qty)
        limit = max(1, price)
        if spent < limit * filled or (not filled and spent):
            return Call("sell_complete", "collect", collect_qty=returned)
        low, high = _sale_tax_bounds(limit, filled, spent, exempt)
        cash = max(0, spent - high - collected_gp)
        return Call(
            "sell_complete",
            "collect",
            collect_gp=cash,
            collect_qty=returned,
            collect_minimum=cash < max(0, spent - low - collected_gp),
        )
    refund = freed_gp(price, qty, spent, collected_gp)
    in_box = max(0, filled - collected_qty)
    listing = None
    if in_box and unit_cost is not None:
        # The slot doesn't say when its units were bought, so only the loss can make this a cut.
        listing = held_call(
            qty=in_box,
            unit_cost=unit_cost,
            now=now,
            buckets=buckets,
            stale=stale,
            exempt=exempt,
            held_since=None,
            params=params,
            quoted_ask=quoted_ask,
        )
    if listing is None or listing.action != "list":
        why = listing.reasons if listing is not None else ()
        return Call("buy_complete", "collect", collect_gp=refund, collect_qty=in_box, reasons=why)
    return Call(
        "buy_complete",
        "list",
        listing.price,
        in_box,
        listing.unit_profit,
        listing.total_gp,
        listing.break_even,
        collect_gp=refund,
        collect_qty=in_box,
        reasons=listing.reasons,
        note=listing.note,
        basis=listing.basis,
    )


def _side(side: str) -> bool:
    if side not in ("buy", "sell"):
        raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
    return side == "buy"


def _reaches(level: float, price: int, buy: bool) -> bool:
    """A trade at `level` (rounded to the gp grid) would have filled an offer at `price`."""
    return round(level) <= price if buy else round(level) >= price


def _past(level: float, buy: bool) -> int:
    """1 gp better than a trade level: ahead of the queue there."""
    return round(level) + 1 if buy else max(1, round(level) - 1)


def _mins(seconds: int) -> str:
    return f"{max(1, round(seconds / 60))} min"


def _span(seconds: int) -> str:
    """'45 min', '2 h', '1 h 25 min'."""
    h, m = divmod(max(1, round(seconds / 60)), 60)
    return f"{m} min" if not h else f"{h} h" if not m else f"{h} h {m} min"


def _ago(seconds: int) -> str:
    return "just now" if seconds < 60 else f"{_mins(seconds)} ago"


def _some(text: str | None) -> list[str]:
    return [text] if text else []
