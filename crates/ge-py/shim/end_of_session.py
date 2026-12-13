"""Argument and record conversions for ge_core::end_of_session."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ge_advisor.engine._bridge import call as _native

REPLAY_SLOT = 2500000

BID_RANGE = (45600, 79900)

DIP_RANGE = (24800, 52600)


@dataclass(frozen=True)
class BuyCall:
    action: str
    why: str
    frees: int


def freed_gp(price: int, qty: int, spent: int, collected_gp: int = 0) -> int:
    return _native("end_of_session.freed_gp", price, qty, spent, collected_gp)


def cancel_cash(price: int, qty: int, filled: int, spent: int, collected_gp: int | None) -> int:
    return _native("end_of_session.cancel_cash", price, qty, filled, spent, collected_gp)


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
    return BuyCall(
        **_native(
            "end_of_session.open_buy_call",
            price,
            qty,
            spent,
            rule_bid,
            dip_bid,
            filled,
            collected_gp,
        )
    )


@dataclass(frozen=True)
class Budget:
    cash: int
    freed: int
    collect: int
    amount: int
    slots: int
    staying: int
    listing: int
    leaving: int


def budget(
    cash: int,
    freed: Iterable[int],
    collect: Iterable[int],
    total_slots: int,
    staying: int,
    listing: int,
    leaving: int,
) -> Budget:
    return Budget(
        **_native(
            "end_of_session.budget",
            cash,
            list(freed),
            list(collect),
            total_slots,
            staying,
            listing,
            leaving,
        )
    )


@dataclass(frozen=True)
class SessionBudget:
    carried: int
    freed: int
    bids: int
    amount: int
    slots: int
    listing_items: frozenset[int] = frozenset()


def session_budget(
    carried: int, empty: int, cancels: Iterable[tuple[int, int, int]]
) -> SessionBudget:
    data = _native("end_of_session.session_budget", carried, empty, list(cancels))
    data["listing_items"] = frozenset(data["listing_items"])
    return SessionBudget(**data)


def fit(rows: Iterable[Mapping], amount: int, slots: int) -> list[Mapping]:
    rows = list(rows)
    return [
        rows[i] for i in _native("end_of_session.fit", [r["cost"] for r in rows], amount, slots)
    ]


def night_range(bid_cash: Iterable[int], dip_cash: Iterable[int]) -> tuple[int, int]:
    return _native("end_of_session.night_range", list(bid_cash), list(dip_cash))
