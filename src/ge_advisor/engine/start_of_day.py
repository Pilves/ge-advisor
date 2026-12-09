"""Start of day: what last night left in the GE, the morning counterpart of end_of_session ("Done
for today").

The night is the latest logged-out stretch of at least NIGHT_GAP_S in the GE Bridge event log. In
the log's first two days (11-17 to 11-19) the owner logged out 26 times: 25 breaks lasted at most
34 minutes and the one night 10.6 h, so any threshold from about 1 h to 10 h separates them; 4 h
still counts a short night (01:00 to 07:00 is 6 h) and leaves a long lunch break a day.

Keep or cancel a bid left from last night. An overnight pick stays while its buy window
(overnight.execution_schedule(...).buy_end_at) runs: the rule was replayed on fills inside that
window. Once it has ended, whatever did not fill is cancelled and its gp and slot go to today's
plan, as is a day bid left overnight. Keeping it is not worthless: in a replay of the eight-bid
rule on 32 evenings (r24 s01, crossing fills at 0.2), a bid that bought nothing overnight and was
kept for the 16 h until the next evening made +31K a bid in the hold-out (11-01 on, n = 63, 1.5M
a bid; +2.1% of its gp; 30% bought anything). Buy now made about 0.72% of its gp per 2 h session
(R4: 217K on 30M, pessimistic fills, sells resting), +18K per 2.5M slot: three sessions beat a
kept bid on gp, two on slots.

Pure: no I/O, no clock.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ge_advisor.engine.end_of_session import cancel_cash
from ge_advisor.engine.tax import net_proceeds

NIGHT_GAP_S = 4 * 3600


@dataclass(frozen=True)
class Night:
    start: int  # the logout that began it
    end: int | None  # the login that ended it; None while still logged out


def last_night(events: Iterable[tuple[int, str]], now: int) -> Night | None:
    """The latest logged-out stretch of at least NIGHT_GAP_S up to `now`, from `events` (unix
    seconds, "login" or "logout"). A logout with no login after it is a night once `now` is
    NIGHT_GAP_S past it. Repeated logouts keep the first: the account was logged out from then."""
    night, out = None, None
    for ts, kind in sorted(events, key=lambda e: e[0]):
        if ts > now:
            break
        if kind == "logout":
            out = ts if out is None else out
        elif kind == "login":
            if out is not None and ts - out >= NIGHT_GAP_S:
                night = Night(out, ts)
            out = None
    if out is not None and now - out >= NIGHT_GAP_S:
        night = Night(out, None)
    return night


def due(night: Night | None, left: int, picks_shown: bool, placed_since: bool) -> bool:
    """Whether the morning has something from the night to act on: offers placed before the night
    still in the slots (`left`), or overnight picks shown before it while nothing has been placed
    since it ended (so a night whose picks were not placed is reported once)."""
    return night is not None and (left > 0 or (picks_shown and not placed_since))


@dataclass(frozen=True)
class BidCall:
    action: str  # "leave" or "cancel"
    why: str  # "buy window open", "window over", "day bid"
    frees: int  # gp a cancel returns: the reserved gp not yet spent
    until: int | None  # leave: when the buy window ends


def open_bid_call(
    price: int,
    qty: int,
    spent: int,
    window_end: int | None,
    now: int,
    *,
    filled: int = 0,
    collected_gp: int | None = 0,
) -> BidCall:
    """A buy left open from last night: leave an overnight pick (`window_end` set) until its buy
    window ends, then cancel what is left; cancel a day bid (`window_end` None)."""
    frees = cancel_cash(price, qty, filled, spent, collected_gp)
    if window_end is not None and now < window_end:
        return BidCall("leave", "buy window open", frees, window_end)
    return BidCall("cancel", "window over" if window_end is not None else "day bid", frees, None)


@dataclass(frozen=True)
class NightResult:
    bids: int  # buy offers out over the night
    picks: int  # of them, last night's overnight picks
    filled: int  # of them, offers with a fill
    units: int  # units bought over the night (from the logout on)
    paid: int  # gp spent on them
    worth: int  # the priced units after tax at their list price: a mark, not realised
    priced_paid: int  # gp spent on the priced units, what `worth` compares with
    unpriced: int  # bought units without a list price
    idle: int  # gp the bids reserved and did not spend
    day_bids: int  # bids that were not overnight picks
    day_gp: int  # gp those reserved (price x quantity)
    picks_shown: bool  # overnight picks were shown before the night


def night_result(bids: Iterable[Mapping], picks_shown: bool) -> NightResult:
    """What the night's bids did. Each bid: price, qty, done and spent (what it bought from the
    logout on), unspent (gp it reserved and has not spent), pick (an overnight pick), list_price
    (the held_call price of the units it bought overnight, None without one) and exempt."""
    rows = list(bids)
    bought = [b for b in rows if b["done"] > 0]
    priced = [b for b in bought if b["list_price"] is not None]
    day = [b for b in rows if not b["pick"]]
    return NightResult(
        bids=len(rows),
        picks=len(rows) - len(day),
        filled=len(bought),
        units=sum(b["done"] for b in bought),
        paid=sum(b["spent"] for b in bought),
        worth=sum(b["done"] * net_proceeds(b["list_price"], b["exempt"]) for b in priced),
        priced_paid=sum(b["spent"] for b in priced),
        unpriced=sum(b["done"] for b in bought if b["list_price"] is None),
        idle=sum(b["unspent"] for b in rows),
        day_bids=len(day),
        day_gp=sum(b["price"] * b["qty"] for b in day),
        picks_shown=picks_shown,
    )
