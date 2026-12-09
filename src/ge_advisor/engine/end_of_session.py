"""End of session: which open buys to leave overnight, what the overnight bids can be sized to, and
a guard that the checklist never asks for more gp or more offers than there will be.

Leave or cancel (R8 s05/s09/s11, hold-out, per 2.5M slot): a bid at the evening instant-sell price
on a liquid item, left overnight, made -3.7K at pessimistic fills (+9.9K at the main model,
-17.0K counting only prices that reached it); tonight's overnight bids made +45.6K (+79.9K,
+21.4K) and validated dips +24.8K (+52.6K, +10.5K). So an open buy stays only when it already is
one of those: the overnight rule passes its item at a bid no lower than the open price, or the item
is at a validated dip whose bid is no lower. Every other open buy is cancelled and its gp goes to
the overnight plan. During a session, Buy now counts the same freed gp for the bids the slot board
calls to cancel (session_budget).

Pure: no I/O, no clock.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# Replay per 2.5M slot, hold-out (R8 s09: the eight-bid rule sold in the next session, 15
# evenings; s11: dips): (pessimistic, main) fill model, gp.
REPLAY_SLOT = 2_500_000
BID_RANGE = (45_600, 79_900)
DIP_RANGE = (24_800, 52_600)


@dataclass(frozen=True)
class BuyCall:
    action: str  # "leave" or "cancel"
    why: str  # "tonight's bid", "at a dip", "priced for the day"
    frees: int  # gp a cancel returns: the reserved gp not yet spent


def freed_gp(price: int, qty: int, spent: int, collected_gp: int = 0) -> int:
    """gp a cancelled buy returns: its reserved amount less spend and coins already collected."""
    return max(0, price * qty - spent - collected_gp)


def cancel_cash(price: int, qty: int, filled: int, spent: int, collected_gp: int | None) -> int:
    """Known cash freed by an active buy. Without collection evidence, price improvements
    could already be in carried cash; only the unfilled units still have certain escrow."""
    if collected_gp is None:
        return min(price * (qty - filled), freed_gp(price, qty, spent))
    return freed_gp(price, qty, spent, collected_gp)


def open_buy_call(
    price: int,
    qty: int,
    spent: int,
    rule_bid: int | None,
    dip_bid: int | None,
    *,
    filled: int = 0,
    collected_gp: int | None = 0,
) -> BuyCall:
    """Leave an open buy only when it is already tonight's bid or a dip bid for its item, at a
    price no higher; otherwise cancel it."""
    frees = cancel_cash(price, qty, filled, spent, collected_gp)
    if rule_bid is not None and price <= rule_bid:
        return BuyCall("leave", "tonight's bid", frees)
    if dip_bid is not None and price <= dip_bid:
        return BuyCall("leave", "at a dip", frees)
    return BuyCall("cancel", "priced for the day", frees)


@dataclass(frozen=True)
class Budget:
    cash: int  # coins carried (plus banked coins when known)
    freed: int  # gp the cancels return
    collect: int  # gp waiting in finished offers
    amount: int  # what the overnight bids may use: cash + freed + collect
    slots: int  # GE slots the overnight bids may use
    staying: int  # slots kept by sells that stay listed
    listing: int  # slots needed to list held stock and collected buys
    leaving: int  # slots kept by open buys left overnight


def budget(
    cash: int,
    freed: Iterable[int],
    collect: Iterable[int],
    total_slots: int,
    staying: int,
    listing: int,
    leaving: int,
) -> Budget:
    """The money and slots free once the checklist's first three steps are done. gp still in sells
    that stay listed is never counted, nor coins of unfinished sells (they may already be
    collected)."""
    freed_gp_total = sum(max(0, f) for f in freed)
    collect_gp = sum(max(0, c) for c in collect)
    cash = max(0, cash)
    amount = cash + freed_gp_total + collect_gp
    slots = max(0, total_slots - staying - listing - leaving)
    return Budget(cash, freed_gp_total, collect_gp, amount, slots, staying, listing, leaving)


@dataclass(frozen=True)
class SessionBudget:
    carried: int  # coins carried
    freed: int  # gp the bids to cancel return
    bids: int  # bids the slot board calls to cancel
    amount: int  # what Buy now may plan: carried + freed
    slots: int  # empty slots plus those the cancels free
    listing_items: frozenset[int] = frozenset()  # one sell slot retained per item still in boxes


def session_budget(
    carried: int, empty: int, cancels: Iterable[tuple[int, int, int]]
) -> SessionBudget:
    """Add the cancellable bids' available gp to carried cash. A cancel with units to list
    still needs one slot. Each row is (item ID, available gp, units to list)."""
    rows = list(cancels)
    freed = sum(max(0, cash) for _, cash, _ in rows)
    carried = max(0, carried)
    listing = frozenset(item for item, _, units in rows if units > 0)
    slots = max(0, empty) + len(rows) - len(listing)
    return SessionBudget(carried, freed, len(rows), carried + freed, slots, listing)


def fit(rows: Iterable[Mapping], amount: int, slots: int) -> list[Mapping]:
    """Rows in order, kept while both the gp (row "cost") and the number of offers fit: the last
    guard between a plan and the money and slots there will be."""
    kept, spent = [], 0
    for row in rows:
        if len(kept) >= slots:
            break
        if spent + row["cost"] <= amount and row["cost"] > 0:
            kept.append(row)
            spent += row["cost"]
    return kept


def night_range(bid_cash: Iterable[int], dip_cash: Iterable[int]) -> tuple[int, int]:
    """(pessimistic, main) expected gp for the night from the replay per 2.5M slot, each order
    scaled down by its cost when smaller than a replay slot (never up: bigger orders were not
    replayed)."""
    low = high = 0.0
    for costs, (lo, hi) in ((bid_cash, BID_RANGE), (dip_cash, DIP_RANGE)):
        for cost in costs:
            share = min(1.0, max(0, cost) / REPLAY_SLOT)
            low += lo * share
            high += hi * share
    return round(low), round(high)
