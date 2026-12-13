"""Check fees and whole-coin endpoints for the two-visit membership study."""

import pytest

from ml.checkin_payment.decision import POLICIES, check_fill, payment, progress, remaining


@pytest.mark.parametrize("policy", POLICIES)
def test_due_date_needs_cash_and_earnings_and_never_charges_twice(policy):
    assert payment(policy, 28, 0, 100, 100, 100) == 100
    assert payment(policy, 28, 0, 99, 200, 100) == 0
    assert payment(policy, 28, 0, 3_000, 99, 100) == 0
    assert payment(policy, 28, 80, 3_000, 200, 100) == 0
    assert payment(policy, 28, 0, 3_000, -1, 100) == 0
    for bad in (-1, 29, 1.5, True):
        with pytest.raises(ValueError):
            payment(policy, bad, 0, 100, 100, 100)


def test_surplus_and_earliest_time_are_inclusive():
    assert payment("earned", 4, 0, 101, 101, 101) == 101
    assert payment("due", 27, 0, 104, 243, 101) == 0
    assert payment("cushion", 4, 0, 101, 106, 101) == 0
    assert payment("cushion", 4, 0, 101, 107, 101) == 101
    assert payment("last_four", 19, 0, 101, 101, 101) == 0
    assert payment("last_four", 20, 0, 101, 101, 101) == 101


def test_a_write_down_can_change_the_midpoint_reading():
    assert progress(7, 50, 51, 101) == {"marked": False, "realized": True, "buffer": False}
    assert progress(7, 51, 51, 101) == {"marked": True, "realized": True, "buffer": False}
    assert progress(7, 53, 53, 100)["buffer"]
    with pytest.raises(ValueError):
        progress(7, 55, 51, 101)


def test_no_early_knowledge_of_final_ten_result():
    row = {"count": 10, "at": 500, "sold": 9, "requested": 45}
    assert check_fill(499, row) is None
    assert check_fill(500, row) is True
    assert check_fill(501, row | {"sold": 8}) is False
    assert check_fill(501, row | {"at": None}) is None


def test_purchase_fails_sustainability_when_a_later_loss_uses_starting_gp():
    assert remaining(30, 25, 4, 12) == {"remaining": -1, "sustainable": False}
    assert remaining(30, 25, 5, 12) == {"remaining": 0, "sustainable": True}
    assert remaining(30, 5, 40, 0) == {"remaining": 15, "sustainable": False}
