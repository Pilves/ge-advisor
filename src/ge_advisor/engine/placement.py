"""The bid placement test (DECISIONS 130). For liquid Buy now rows the suggested bid rotates between
three fixed arms, relative to the newest instant-sell price P the quote already uses
(score.fresh_quote):

  plus1  round(P) + 1: today's rule, the control
  join   round(P)
  deep   P lowered by DEEP_BP and rounded down, at least 1 gp under join

The arm is fixed per item and UTC hour by a stable hash, so a row keeps its arm within an hour and
every item rotates through all three across hours. The shares are equal and never adapted: the
owner reads the outcomes and decides (no ML). Only the bid moves. Which items are picked, their
quantities and their fill forecasts stay the control's; unit profit, cost, break-even and the lead
follow from the bid by arithmetic. Pure: no I/O, no clock.
"""

import hashlib
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction

from ge_advisor.engine.features import HOUR
from ge_advisor.engine.model import Candidate
from ge_advisor.engine.tax import net_proceeds, unit_profit

ARMS = ("plus1", "join", "deep")
DEEP_BP = 25
# A new salt is a new experiment: every item-hour gets a fresh, independent arm.
SALT = "ge-advisor bid placement 2026-11"
# Rows whose thinner side trades at least this many units per hour (the volume flips' floor and
# R9's "liquid" cut): there 1 gp moves the queue and offers resolve within the test's 15 minutes.
LIQUID_UNITS_H = 1000.0
# The test's horizon: the outcomes look 15 min after placement, and live calls leave a test bid
# alone this long rather than tell the owner to raise it back to +1 gp.
HORIZON_S = 15 * 60


@dataclass(frozen=True)
class Arm:
    name: str  # one of ARMS
    bid: int  # the bid this arm suggests
    ref: float  # P, the newest instant-sell price the arms are set from
    control: int  # the plus1 bid: what the row would show outside the test


def arm_bids(ref: float) -> dict[str, int] | None:
    """The three bids for reference price `ref`, or None when the price grid cannot give three
    different bids of at least 1 gp. join rounds as score.fresh_quote does (Python's round), so
    plus1 is today's bid exactly; deep is exact on the gp grid (no float error at the edges)."""
    join = round(ref)
    deep = min(math.floor(Fraction(ref) * (10_000 - DEEP_BP) / 10_000), join - 1)
    if deep < 1:
        return None
    return {"plus1": join + 1, "join": join, "deep": deep}


def arm_for(item_id: int, now: int) -> str:
    """The arm of `item_id` in the UTC hour of `now`: sha256 of the salt, item and hour, mod 3."""
    key = f"{SALT}:{item_id}:{now // HOUR}".encode()
    return ARMS[int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % len(ARMS)]


def liquid(numbers: Mapping) -> bool:
    """The thinner side's recent units per hour (features.side_hourly_volumes) reach the floor."""
    buy, sell = numbers.get("hourly_buy_vol"), numbers.get("hourly_sell_vol")
    return buy is not None and sell is not None and min(buy, sell) >= LIQUID_UNITS_H


def choose(
    item_id: int, bid: int, numbers: Mapping, now: int, passes: Callable[[int], bool]
) -> Arm | None:
    """The row's arm this hour, or None when it is not in the test: not liquid, no fresh
    reference price, a bid that is not the control's (another quote rule set it), a price grid
    without three bids, or any arm's bid failing `passes` (the hard filters the row passed at
    the control's bid). Every arm must pass, not only the one drawn, so each arm gets the same
    population of items."""
    ref = numbers.get("newest_low")
    if ref is None or not liquid(numbers):
        return None
    bids = arm_bids(ref)
    if bids is None or bids["plus1"] != bid or not all(passes(b) for b in bids.values()):
        return None
    name = arm_for(item_id, now)
    return Arm(name, bids[name], ref, bids["plus1"])


def quote_passes(ask: int, exempt: bool, min_unit_profit: int, min_margin: float):
    """The hard filters keyed to the bid that a Flip now row passed at the control's bid: room
    inside the spread, the unit-profit floor and the margin floor. The fill forecast's checks are
    left out on purpose: whether a lower bid fills as often is what the test measures."""

    def passes(bid: int) -> bool:
        profit = unit_profit(bid, ask, exempt)
        return ask > bid and profit >= max(1, min_unit_profit) and profit >= min_margin * bid

    return passes


def with_arm(c: Candidate, arm: Arm, exempt: bool) -> Candidate:
    """`c` (priced at the control's bid) at the arm's bid. The quantity and the units expected
    to sell stay the control's; profit per unit, cost and the session profit follow from the bid.
    `control_ep` keeps the control's session profit, which orders the rows."""
    n = c.numbers
    profit = unit_profit(arm.bid, c.ask, exempt)
    sold = n.get("expected_sold_units")
    ep = profit * sold if type(sold) is int else c.ep
    capital = arm.bid * c.qty
    numbers = {
        **n,
        "bid": arm.bid,
        "unit_profit": profit,
        "profit_if_filled": c.qty * profit,
        "capital_tied": capital,
        "roi": profit / arm.bid,
        "margin_fraction": profit / arm.bid,
        "bid_arm": arm.name,
        "bid_ref": arm.ref,
        "control_bid": arm.control,
        "control_ep": c.ep,
    }
    if type(sold) is int:
        numbers |= {"session_profit": ep, "ep": ep, "gross": ep}
    if "expected_unsold_qty" in n:
        numbers["expected_unsold_cost"] = n["expected_unsold_qty"] * arm.bid
    if type(n.get("stress_exit")) is int:  # risk.exit_scenario at the arm's bid
        per_unit = max(0, arm.bid - net_proceeds(n["stress_exit"], exempt))
        numbers |= {"exit_loss_per_unit": per_unit, "exit_loss": c.qty * per_unit}
    return replace(
        c,
        bid=arm.bid,
        unit_profit=profit,
        capital_tied=capital,
        ep=ep,
        ep_per_capital=ep / capital if capital else 0.0,
        numbers=numbers,
    )


def flip_with_arm(f: dict, arm: Arm, exempt: bool) -> dict:
    """A volume-flip row (max_order.volume_flips) at the arm's bid, its size and the units
    expected to sell unchanged."""
    profit = unit_profit(arm.bid, f["ask"], exempt)
    ep = profit * f["sold"]
    return f | {
        "bid": arm.bid,
        "unit_profit": profit,
        "cost": arm.bid * f["max_buy"],
        "quick_profit": f["max_buy"] * profit,
        "session_profit": ep,
        "ep": ep,
        "roi": profit / arm.bid,
        "bid_arm": arm.name,
        "bid_ref": arm.ref,
        "control_bid": arm.control,
    }
