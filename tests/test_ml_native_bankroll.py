import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import native_bankroll as bank  # noqa: E402


def order(
    t,
    item=1,
    *,
    bid=10,
    qty=10,
    bought=0,
    sold=0,
    dumped=0,
    proceeds=0,
    minutes=30,
    limit=100,
    group=None,
):
    residual = bought - sold - dumped
    net = proceeds - bought * bid
    return dict(
        ts=t,
        item_id=item,
        qty=qty,
        bid=bid,
        occupied_minutes=minutes,
        bought=bought,
        sold_at_ask=sold,
        liquidated=dumped,
        inventory=residual,
        realized_matched_gp=net + residual * bid,
        net_cash_flow_gp=net,
        buy_limit=limit,
        buy_limit_group=group,
        uncertain_active_buckets=0,
    )


def test_release_before_equal_issue_includes_proceeds_and_no_cash_borrowing():
    start = bank.FORWARD_START
    trades = [
        order(start, bought=10, sold=10, proceeds=120),
        order(start + 900, item=3),  # Would fail cash too, but its slot is still busy.
        order(start + 1800, item=2, qty=12, bought=12, sold=12, proceeds=132),
    ]
    out = bank.fund(trades, 100)
    assert out == bank.fund(list(reversed(trades)), 100)
    assert [e["event"] for e in out["ledger"]] == [
        "accepted",
        "busy",
        "released",
        "accepted",
        "released",
    ]
    assert [e["cash_after"] for e in out["ledger"]] == [0, 0, 120, 0, 132]
    assert out["ending_cash_gp"] == 132 and out["gain_at_cost_gp"] == 32
    assert out["occupied_minutes"] == 60
    assert out["accepted"] == 2 and out["busy"] == 1


def test_inventory_cannot_fund_a_later_order_and_is_accounted_at_acquisition_cost():
    out = bank.fund(
        [
            order(0, bought=9, sold=2, dumped=1, proceeds=35, minutes=120),
            order(
                7200, item=2, qty=5
            ),  # Only 45 GP is liquid; the 60 GP of retained units is unavailable.
        ],
        100,
    )
    assert out["accepted"] == 1 and out["cash"] == 1 and out["busy"] == 0
    assert out["inventory"] == {1: {"units": 6, "cost_gp": 60}}
    assert out["ending_cash_gp"] == 45 and out["cash_change_gp"] == -55
    assert out["gain_at_cost_gp"] == 5
    assert (
        out["gp_per_occupied_hour_at_cost"] == 2.5 and out["gp_per_occupied_hour_at_zero"] == -27.5
    )
    release = out["ledger"][1]
    assert (
        release["purchased_units"]
        == release["sold_at_ask"] + release["liquidated"] + release["retained_units"]
    )
    assert (
        release["cash_after"]
        == release["cash_before"] + release["reserved_gp"] + release["net_cash_flow_gp"]
    )


@pytest.mark.parametrize("minutes", [20, 75])
def test_actual_group_purchases_expire_on_the_conservative_boundary(minutes):
    expires = min(minutes, 30) * 60 + 4 * 3600
    group = dict(limit=10, group=5)
    trades = [
        order(0, item=7, bought=6, sold=6, proceeds=60, minutes=minutes, **group),
        order(3600 * 2, item=6, qty=4, **group),  # Exactly the remaining allowance; misses.
        order(3600 * 3, item=5, qty=10, limit=10),  # Independent item, same numeric ID as group.
        order(expires - 1, item=6, qty=5, **group),
        order(expires, item=6, qty=10, **group),
        order(expires + 3600, item=9, limit=None),
    ]
    out = bank.fund(trades, 100)
    assert out["accepted"] == 4 and out["limit"] == 2 and out["missed"] == 3
    attempts = [r for r in out["ledger"] if r["event"] != "released"]
    assert [r["allowance_remaining"] for r in attempts] == [10, 4, 10, 4, 10, None]
    assert out["ledger"][1]["allowance_expires"] == expires


def test_impossible_units_or_gain_are_rejected():
    with pytest.raises(ValueError, match="conservation"):
        bank.fund([order(0, bought=3) | {"inventory": 4}])
    with pytest.raises(ValueError, match="conservation"):
        bank.fund([order(0) | {"realized_matched_gp": 1}])


def test_forward_requires_matching_dates_and_accepts_the_original_common_clocks():
    dates = {bank.utc_date(bank.FORWARD_START + d * bank.DAY): {} for d in range(7)}
    primary = {"clock_ids": [bank.FORWARD_START], "common_clocks": 1, "days": dates}
    report = {
        "choices_sha256": "original",
        "decision": {"status": "incomplete"},
        "scenarios": {"bid30m-exit2h-touch0.5": primary},
    }
    assert bank.checked_clocks(report, "original", True) == (primary, [bank.FORWARD_START])
    with pytest.raises(ValueError):
        bank.checked_clocks(report, "changed", True)
    with pytest.raises(ValueError):
        bank.checked_clocks(report, "original", False)
    primary["clock_ids"] = [bank.FORWARD_START - 3600]
    with pytest.raises(ValueError):
        bank.checked_clocks(report, "original", True)
