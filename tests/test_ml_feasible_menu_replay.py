import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from ml import feasible_menu_replay as study  # noqa: E402


def quote(item, rank, qty, bid, limit=100, group=None):
    return dict(
        rank=rank,
        item_id=item,
        qty=qty,
        bid=bid,
        ask=bid + 3,
        buy_limit=limit,
        buy_limit_group=group,
    )


def test_only_feasible_candidates_are_shown_after_cash_inventory_and_slot_release():
    a = quote(9, 1, 8, 10)
    b = quote(12, 2, 4, 5)
    menus = {0: [a, b], 3600: [a, b], 7200: [a, b]}
    seen = []
    selected = []

    def choose(t, rows):
        seen.append((t, [r["item_id"] for r in rows]))
        return rows[0]

    def settle(t, r):
        selected.append((t, r["item_id"]))
        return dict(
            r,
            ts=t,
            status="order",
            occupied_minutes=120 if not t else 30,
            bought=r["qty"],
            sold_at_ask=0,
            liquidated=0,
            inventory=r["qty"],
            net_cash_flow_gp=-r["qty"] * r["bid"],
            realized_matched_gp=0,
            uncertain_active_buckets=0,
        )

    result = study.account_path(menus, choose, settle, capital=100)
    assert seen == [(0, [9, 12]), (7200, [12])] and selected == [(0, 9), (7200, 12)]
    assert result["status_counts"] == {"accepted": 2, "busy": 1}
    assert result["one_account"]["ending_cash_gp"] == 0
    assert result["one_account"]["inventory_at_cost_gp"] == 100
    assert result["decisions"][2]["first_status"] == "cash"
    wait = study.account_path(menus, choose, settle, first_only=True, capital=100)
    assert wait["status_counts"] == {"accepted": 1, "busy": 1, "cash": 1}


def test_shared_allowance_expires_at_the_registered_boundary_and_survives_abstention():
    x = quote(11, 1, 8, 5, limit=10, group=91)
    y = quote(12, 1, 4, 5, limit=10, group=91)
    z = quote(13, 2, 5, 5, limit=30)

    def settle(t, r):
        return dict(
            r,
            ts=t,
            status="order",
            occupied_minutes=30,
            bought=r["qty"],
            sold_at_ask=r["qty"],
            liquidated=0,
            inventory=0,
            net_cash_flow_gp=0,
            realized_matched_gp=0,
            uncertain_active_buckets=0,
        )

    result = study.account_path(
        {0: [x], 1800: [], 3600: [y, z], 16200: [y, z]}, study.ordinary, settle, capital=150
    )
    assert [d.get("item_id") for d in result["decisions"]] == [11, None, 13, 12]
    assert result["decisions"][2]["first_status"] == "limit"
    assert result["decisions"][3]["first_status"] == "feasible"
    with pytest.raises(ValueError, match="feasible set"):
        study.account_path({0: [x]}, lambda t, eligible: y, settle, capital=150)
