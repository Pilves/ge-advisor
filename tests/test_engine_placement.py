"""The bid placement test's arms (engine/placement.py)."""

from collections import Counter

import pytest

from ge_advisor.engine import placement
from ge_advisor.engine.model import Candidate
from ge_advisor.engine.placement import Arm, arm_bids, arm_for, choose, quote_passes, with_arm
from ge_advisor.engine.tax import unit_profit

HOUR = 3600
NOW = 1_795_000_000


@pytest.mark.parametrize(
    ("ref", "bids"),
    [
        (1.0, None),  # deep would be 0 gp
        (1.4, None),  # joins at 1 gp: no 1 gp bid under it
        (1.6, {"plus1": 3, "join": 2, "deep": 1}),
        (2.0, {"plus1": 3, "join": 2, "deep": 1}),
        (3.0, {"plus1": 4, "join": 3, "deep": 2}),
        (99.0, {"plus1": 100, "join": 99, "deep": 98}),  # 1 gp is 101 bp: the 1 gp floor binds
        (400.0, {"plus1": 401, "join": 400, "deep": 399}),  # 25 bp is exactly 1 gp
        (401.0, {"plus1": 402, "join": 401, "deep": 399}),  # 399.9975 rounds down
        (1_200.0, {"plus1": 1_201, "join": 1_200, "deep": 1_197}),  # exact, no float slip
        (100_000.0, {"plus1": 100_001, "join": 100_000, "deep": 99_750}),
        (100_000.4, {"plus1": 100_001, "join": 100_000, "deep": 99_750}),
    ],
)
def test_the_three_bids_at_the_edges_of_the_price_grid(ref, bids):
    assert arm_bids(ref) == bids


@pytest.mark.parametrize("ref", [99.5, 100.5, 2.5, 1_234.49, 1_234.5, 7.51])
def test_plus1_is_the_quote_rule_exactly_and_the_arms_are_three_prices(ref):
    bids = arm_bids(ref)
    assert bids["plus1"] == round(ref) + 1  # score.fresh_quote's bid, Python's rounding included
    assert bids["plus1"] > bids["join"] > bids["deep"] >= 1


def test_an_item_keeps_its_arm_within_an_hour_and_the_hash_is_stable():
    hour = NOW // HOUR * HOUR
    assert {arm_for(4151, hour + s) for s in (0, 1, 1_800, 3_599)} == {arm_for(4151, hour)}
    # Pinned: a stable hash, not Python's per-process randomised one.
    assert [arm_for(4151, hour + h * HOUR) for h in range(6)] == PINNED


# sha256 of the salt, item and hour: changing the salt or the hash starts a new experiment.
PINNED = ["deep", "plus1", "deep", "join", "deep", "plus1"]


def test_the_pinned_arms_do_not_depend_on_the_process():
    import subprocess
    import sys

    code = (
        "from ge_advisor.engine.placement import arm_for;"
        f"print([arm_for(4151, {NOW // HOUR * HOUR} + h * 3600) for h in range(6)])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONHASHSEED": "12345"},
    ).stdout
    assert out.strip() == str(PINNED)


def test_arms_have_equal_shares_and_every_item_rotates_through_all_three():
    counts = Counter()
    seen: dict[int, set] = {}
    for item in range(1, 2_001):
        for h in range(24):
            arm = arm_for(item, NOW + h * HOUR)
            counts[arm] += 1
            seen.setdefault(item, set()).add(arm)
    total = sum(counts.values())
    assert set(counts) == set(placement.ARMS)
    for arm in placement.ARMS:
        assert abs(counts[arm] / total - 1 / 3) < 0.01, counts
    # Over 24 hours every item sees all three arms, bar a negligible few.
    assert sum(len(arms) == 3 for arms in seen.values()) / len(seen) > 0.99


def liquid(buy=1_000.0, sell=1_000.0, ref=99.6):
    return {"hourly_buy_vol": buy, "hourly_sell_vol": sell, "newest_low": ref}


def anything(bid):
    return True


def test_only_liquid_rows_with_a_fresh_reference_are_in_the_test():
    assert choose(1, 101, liquid(), NOW, anything) is not None
    assert choose(1, 101, liquid(buy=999.9), NOW, anything) is None
    assert choose(1, 101, liquid(sell=10.0), NOW, anything) is None
    assert choose(1, 101, liquid(ref=None), NOW, anything) is None
    # A bid another rule set (not round(P) + 1) is left alone.
    assert choose(1, 102, liquid(), NOW, anything) is None
    # A price grid without three bids.
    assert choose(1, 2, liquid(ref=1.0), NOW, anything) is None


def test_the_drawn_arm_sets_the_bid_and_keeps_the_reference():
    arm = choose(1, 101, liquid(), NOW, anything)
    assert arm == Arm(arm_for(1, NOW), {"plus1": 101, "join": 100, "deep": 99}[arm.name], 99.6, 101)


def test_an_item_hour_where_any_arm_fails_a_filter_is_out_of_the_test():
    # Whichever arm the hash draws: the item-hour is excluded when one arm fails, so no arm's
    # population differs from another's.
    for item in range(1, 30):
        assert choose(item, 101, liquid(), NOW, lambda bid: bid != 99) is None
        assert choose(item, 101, liquid(), NOW, lambda bid: bid != 101) is None


def test_the_hard_quote_filters_are_checked_at_each_bid():
    passes = quote_passes(ask=110, exempt=False, min_unit_profit=3, min_margin=0.01)
    # net 108 (2 gp tax): 101 keeps 7 gp, 105 keeps 3, 106 keeps 2 (under the 3 gp floor).
    assert passes(101) and passes(105) and not passes(106)
    assert not passes(110)  # no room inside the spread
    # The margin floor: 1% of a 1,000 gp bid is 10 gp; 1,029 nets 1,009.
    margin = quote_passes(ask=1_029, exempt=False, min_unit_profit=3, min_margin=0.01)
    assert margin(999) and not margin(1_000)


def cand(bid=101, ask=110, qty=500, sold=40, **numbers):
    profit = unit_profit(bid, ask)
    return Candidate(
        item_id=1,
        name="Thing",
        passed=True,
        reasons=(),
        flags=(),
        bid=bid,
        ask=ask,
        unit_profit=profit,
        qty=qty,
        capital_tied=bid * qty,
        ep=float(profit * sold),
        ep_per_capital=profit * sold / (bid * qty),
        selected=True,
        numbers={
            "expected_sold_units": sold,
            "expected_completed_qty": 40.7,
            "expected_unsold_qty": 12.0,
            "rank_ep": 999.0,
        }
        | numbers,
    )


def test_an_arm_changes_the_bid_and_what_follows_from_it_only():
    c = cand()
    deep = with_arm(c, Arm("deep", 99, 99.6, 101), exempt=False)
    assert (deep.bid, deep.qty, deep.ask) == (99, 500, 110)
    assert deep.unit_profit == c.unit_profit + 2 == 9  # 110 - 2 tax - 99
    assert deep.capital_tied == 99 * 500
    assert deep.ep == 9 * 40  # the same units expected to sell, at the new margin
    n = deep.numbers
    assert (n["bid_arm"], n["bid_ref"], n["control_bid"], n["control_ep"]) == (
        "deep",
        99.6,
        101,
        c.ep,
    )
    assert n["profit_if_filled"] == 9 * 500 and n["expected_unsold_cost"] == 12 * 99
    # The stress exit scenario follows the bid (risk.exit_scenario): 99 - net(90) = 99 - 89.
    stressed = with_arm(cand(stress_exit=90, exit_loss_per_unit=0), Arm("deep", 99, 99.6, 101),
                        exempt=False)  # fmt: skip
    assert (stressed.numbers["exit_loss_per_unit"], stressed.numbers["exit_loss"]) == (10, 5_000)
    # The fill forecast and the ranking score stay the control's; the input is not mutated.
    assert n["expected_completed_qty"] == 40.7 and n["rank_ep"] == 999.0
    assert "bid_arm" not in c.numbers and c.bid == 101


def test_a_volume_flip_row_takes_the_arm_at_its_own_size():
    flip = {"item_id": 1, "bid": 101, "ask": 110, "unit_profit": 7, "max_buy": 5_000,
            "sold": 300, "cost": 505_000, "quick_profit": 35_000, "session_profit": 2_100,
            "ep": 2_100, "roi": 7 / 101}  # fmt: skip
    joined = placement.flip_with_arm(flip, Arm("join", 100, 99.6, 101), exempt=False)
    assert (joined["bid"], joined["unit_profit"], joined["cost"]) == (100, 8, 500_000)
    assert (joined["quick_profit"], joined["ep"], joined["max_buy"]) == (40_000, 2_400, 5_000)
    assert joined["bid_arm"] == "join" and flip["bid"] == 101
