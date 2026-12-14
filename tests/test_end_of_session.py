"""End of session ("Done for today"): leave or cancel open buys, the money and slots the overnight
bids may use, and the guard that the checklist never asks for more gp or offers than there will be
(across a grid of GE Bridge states)."""

from contextlib import closing

from ge_advisor import db, ge_bridge
from ge_advisor.engine import end_of_session

# --- pure rules -------------------------------------------------------------------------------


def test_an_open_buy_stays_only_as_tonights_bid_or_a_dip_bid_at_no_higher_a_price():
    call = end_of_session.open_buy_call
    assert call(950, 100, 0, 950, None) == end_of_session.BuyCall("leave", "tonight's bid", 95_000)
    assert call(951, 100, 0, 950, None).action == "cancel"
    assert call(940, 100, 0, None, 940) == end_of_session.BuyCall("leave", "at a dip", 94_000)
    # A day bid: not one of tonight's, so its unspent gp goes to the overnight plan.
    day = call(1_000, 100, 30_000, None, None)
    assert day == end_of_session.BuyCall("cancel", "priced for the day", 70_000)
    assert end_of_session.freed_gp(1_000, 100, 120_000) == 0  # never negative


def test_budget_counts_coins_cancels_and_collects_never_listed_sells():
    money = end_of_session.budget(
        5_000_000, [1_000_000, -5], [700_000, 0], 8, staying=2, listing=3, leaving=1
    )
    assert (money.amount, money.freed, money.collect) == (6_700_000, 1_000_000, 700_000)
    assert money.slots == 8 - 2 - 3 - 1
    assert end_of_session.budget(-10, [], [], 8, staying=6, listing=4, leaving=0).slots == 0


def test_fit_keeps_rows_while_both_gp_and_slots_last():
    rows = [{"cost": 400}, {"cost": 700}, {"cost": 300}, {"cost": 100}]
    assert end_of_session.fit(rows, 1_000, 8) == [{"cost": 400}, {"cost": 300}, {"cost": 100}]
    assert end_of_session.fit(rows, 10_000, 2) == rows[:2]
    assert end_of_session.fit(rows, 0, 8) == [] and end_of_session.fit([{"cost": 0}], 5, 1) == []


def test_the_night_range_is_the_replay_per_slot_scaled_down_never_up():
    lo, hi = end_of_session.night_range([2_500_000, 5_000_000], [1_250_000])
    assert (lo, hi) == (2 * 45_600 + 12_400, 2 * 79_900 + 26_300)


# --- a grid of bridge states through the cockpit ------------------------------------------------

NOW = 1795035900  # Wed 2026-11-18 21:05Z, 23:05 in Tallinn: the end of a session
A, B, C, D, E, F, G, H = range(1001, 1009)  # items in GE slots
PICKS = range(2001, 2013)  # items the overnight screen passes


def save(
    cfg, slots, *, cash=1_000_000, bank=0, logged_in=True, at=NOW - 30, legacy=False, inventory=None
):
    rows = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    for i, (state, item, price, qty, filled, spent) in slots.items():
        rows[i].update(state=state, item_id=item, price=price, qty=qty, filled=filled, spent=spent)
        if not legacy:
            rows[i].update(collected_qty=0, collected_gp=0)
    payload = dict(saved_at=at, logged_in=logged_in, bank_seen=at, bank_loaded=True,
                   inventory_loaded=True, ge_loaded=True, bank_cash=bank, inventory_cash=cash,
                   slots=rows, inventory=inventory or [])  # fmt: skip
    with closing(db.account_connection(cfg)) as conn, conn:
        ge_bridge.save(conn, payload, at)


def expected_collect(slots):
    total = 0
    for state, _, price, qty, _filled, spent in slots.values():
        if state == "SOLD" or state == "CANCELLED_SELL":
            # These fixtures use uncapped sell limits divisible by 50; allocating all
            # improvement to one unit realizes the maximum possible total tax.
            assert price % 50 == 0
            total += spent - spent // 50
        elif state in ("BOUGHT", "CANCELLED_BUY"):
            total += max(0, price * qty - spent)
    return total


GRID = {
    "every slot a day buy": (
        {i: ("BUYING", A + i, 2_000, 1_000, 0, 0) for i in range(8)}, dict(cash=500_000), 0
    ),
    "buys and sells": (
        {0: ("BUYING", A, 2_000, 1_000, 100, 200_000), 1: ("BUYING", B, 5_000, 200, 0, 0),
         2: ("SELLING", C, 900, 1_000, 10, 9_000), 3: ("SELLING", D, 300, 500, 0, 0),
         4: ("SELLING", E, 70_000, 3, 1, 70_000)},
        dict(cash=3_000_000, bank=10_000_000), 0,
    ),
    "finished offers uncollected": (
        {0: ("SOLD", A, 1_500, 1_000, 1_000, 1_520_000), 1: ("BOUGHT", B, 800, 500, 500, 395_000),
         2: ("CANCELLED_BUY", C, 2_000, 300, 120, 240_000),
         3: ("CANCELLED_SELL", D, 4_000, 50, 20, 80_000)},
        dict(cash=200_000), 0,
    ),
    "no free cash": ({i: ("SELLING", A + i, 1_000, 10, 0, 0) for i in range(4)}, dict(cash=0), 0),
    "logged out": (
        {0: ("BUYING", A, 3_000, 2_000, 500, 1_500_000), 1: ("SELLING", B, 1_000, 100, 0, 0)},
        dict(cash=4_000_000, bank=6_000_000, logged_in=False), 0,
    ),
    "inventory full of unsold stock": ({}, dict(cash=8_000_000), 12),
}  # fmt: skip
