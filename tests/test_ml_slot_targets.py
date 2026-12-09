import itertools

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import slot_targets as target


def ticket(t, item, profit, minutes=60, *, group=None, qty=1, limit=5, uncertain=0):
    return dict(
        ts=t,
        item_id=item,
        rank=1,
        bid=10,
        ask=15,
        qty=qty,
        buy_limit=limit,
        buy_limit_group=group,
        occupied_minutes=minutes,
        realized_matched_gp=profit,
        net_cash_flow_gp=profit,
        bought=qty,
        sold_at_ask=qty,
        liquidated=0,
        inventory=0,
        uncertain_active_buckets=uncertain,
    )


def test_clock_bound_matches_exhaustive_paths_and_allows_waiting():
    clocks = [0, 3600, 7200, 10800]
    menus = {
        0: [ticket(0, 1, 13, 120), ticket(0, 2, 12, 60)],
        3600: [ticket(3600, 3, 80, 120), ticket(3600, 4, 12)],
        7200: [ticket(7200, 5, 10)],
        10800: [ticket(10800, 6, 9)],
    }
    best = target.best_schedule(menus, clocks, lambda r: True)
    feasible = []
    for choices in itertools.product(*[[None, *menus[t]] for t in clocks]):
        rows = [r for r in choices if r is not None]
        if all(
            a["ts"] + 60 * a["occupied_minutes"] <= b["ts"] for a, b in itertools.pairwise(rows)
        ):
            feasible.append(sum(r["realized_matched_gp"] for r in rows))
    assert sum(r["realized_matched_gp"] for r in best) == max(feasible) == 101
    assert [r["item_id"] for r in best] == [2, 3, 6]


def test_funded_witness_respects_group_limit_partial_fills_and_expiry():
    clocks = list(range(0, 21600, 3600))
    first = ticket(0, 1, 120, 30, group=3, qty=5)
    first.update(bought=4, sold_at_ask=4)
    menus = {t: [] for t in clocks}
    menus[0] = [first]
    menus[3600] = [ticket(3600, 2, 90, group=3, qty=2), ticket(3600, 7, 20, group=3, qty=1)]
    menus[14400] = [ticket(14400, 1, 5, group=3, qty=5)]
    menus[18000] = [ticket(18000, 1, 5, group=3, qty=4), ticket(18000, 8, 30, uncertain=1)]
    eligible = target.funded_hindsight(menus, clocks, complete_prints=True)
    assert [r["item_id"] for r in eligible] == [1, 7, 1]
    assert [r["item_id"] for r in target.funded_hindsight(menus, clocks)] == [1, 7, 8]


def test_explicit_calendar_and_occupied_rates_count_misses_and_unoccupied_hours():
    first = ticket(0, 1, 30000, 30)
    miss = ticket(7200, 2, 0, 30)
    miss.update(bought=0, sold_at_ask=0)
    path = [first, miss]
    account = target.fund(path)
    measured = target.calendar_summary(target.released_tickets(account), 0, 4 * 3600)
    assert measured["gp_per_occupied_hour"] == 30000
    assert measured["gp_per_calendar_hour"] == 7500
    assert measured["orders_meeting_occupied_target"] == {"50000": 1, "100000": 0}
    assert measured["dates"]["1970-01-01"]["calendar_hours"] == 4
    empty = target.calendar_summary([], 0, 3600)
    assert empty["gp_per_occupied_hour"] is None and empty["gp_per_calendar_hour"] == 0


def test_weekly_scorecard_requires_the_registered_clock_calendar_and_separate_cash():
    from ml import feasible_menu_forward as window
    from ml import state_screen_forward as state

    order = ticket(window.ISSUES[0], 4, 50000, 60)
    account = target.fund([order])
    path = {"decisions": [{"ts": t} for t in window.ISSUES], "account": account}
    closing = {
        "liquidation_proxy": {
            "ending_liquid_cash_gp": account["ending_cash_gp"],
            "net_proceeds_gp": 0,
            "unpriced_units_by_item": {},
        }
    }
    result = {
        "decision": "missed",
        "scheduled_hours": len(window.ISSUES),
        "paths": {str(t): {a: path for a in state.ARMS} for t in state.TOUCHES},
        "scenarios": {str(t): {"arms": {a: closing for a in state.ARMS}} for t in state.TOUCHES},
    }
    actual = target.weekly_scorecard(result)["settings"]["0.5"]["learned_five"]
    assert actual["gp_per_calendar_hour"] == 50000 / 168
    assert actual["cash_change_per_calendar_hour_after_sale"] == 50000 / 168.5
    assert actual["orders_meeting_occupied_target"] == {"50000": 1, "100000": 0}
    path["decisions"].pop()
    with pytest.raises(ValueError, match="Incomplete decision"):
        target.weekly_scorecard(result)
    assert target.weekly_scorecard({"decision": "incomplete"})["status"] == "incomplete"


def test_elapsed_hours_credit_boundary_release_once_and_include_quiet_hours():
    trades = [ticket(0, 1, 80000, 60), ticket(3600, 2, 320000, 60), ticket(8 * 3600, 3, -5000, 10)]
    actual = target.elapsed_windows(trades, 0, 9 * 3600)
    assert actual["1"]["windows"] == 9
    assert actual["1"]["windows_meeting_target"] == {"50000": 2, "100000": 1}
    assert actual["8"]["windows_meeting_target"] == {"50000": 1, "100000": 0}
    assert actual["8"]["maximum_gp_per_calendar_hour"] == 50000
