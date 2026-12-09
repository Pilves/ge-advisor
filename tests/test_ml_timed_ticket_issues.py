from types import SimpleNamespace

import pytest

from ml import timed_ticket_issues as issues


def test_preissue_calendar_strictly_excludes_same_second_and_enforces_last_placement_horizon():
    hour = 36_000
    receipts = {u: u + 315 for u in range(hour - 3900, hour, 300)}
    latest = {"1h": hour - 3000, "5m": hour - 285}
    for phase, newest in [
        (0, hour - 600),
        (15, hour - 600),
        (16, hour - 300),
        (30, hour - 300),
    ]:
        t = hour + phase
        row = issues.issue_support(t, latest, receipts, [0, 120], t + 7321)
        assert row["exclusions"] == []
        assert row["expected_trailing_5m_starts"] == [newest - 3300, newest]
    t = hour + 30
    receipts[hour - 300] = t
    row = issues.issue_support(t, {"1h": None, "5m": t - 15}, receipts, [0, 120], t + 7320)
    assert row["missing_trailing_5m_starts"] == [hour - 300]
    assert row["exclusions"] == [
        "incomplete_preissue_5m_history",
        "no_preissue_hourly_receipt",
        "two_hour_horizon_reaches_training_cutoff",
    ]


def test_two_delays_duplicate_all_five_sized_native_tickets_and_keep_engine_rank():
    candidates = [SimpleNamespace(item_id=i) for i in (1, 3, 5, 7, 9)]
    orders = [
        {
            "item_id": i,
            "bid": 10,
            "ask": 15,
            "qty": 87,
            "buy_limit_group": None,
            "rank": i,
        }
        for i in range(1, 10)
    ]
    for o in orders:
        for field in (
            "unit_profit",
            "rank_ep",
            "e_buy_rank",
            "e_sell_rank",
            "touch_rate_buy",
            "touch_rate_sell",
            "margin_fraction",
            "vol_ratio",
        ):
            o[field] = 1.0
    orders[8]["buy_limit_group"] = 1  # group 1 is distinct from item 1

    def vector(order):
        return [float(order["rank"])] * 10

    rows, reason = issues.ticket_rows(1030, candidates, orders, vector, [0, 120])
    assert reason is None
    assert [(r["rank"], r["native_rank"]) for r in rows[:5]] == [
        (j, i) for j, i in enumerate((1, 3, 5, 7, 9), 1)
    ]
    for earliest, late in zip(rows[:5], rows[5:], strict=True):
        assert earliest["shown_ts"] == earliest["placed_ts"] == 1030
        assert late == dict(earliest, placed_ts=1150)

    def incomplete(order):
        return [0.0 if order["rank"] != 7 else float("nan")] * 10

    assert issues.ticket_rows(1030, candidates, orders, incomplete, [0, 120]) == (
        [],
        "incomplete_model_inputs",
    )
    assert issues.ticket_rows(1030, candidates[:4], orders, vector, [0, 120]) == (
        [],
        "fewer_than_five_families",
    )
    orders[0]["rank_ep"] = float("nan")
    assert issues.ticket_rows(1030, candidates, orders, vector, [0, 120]) == (
        [],
        "incomplete_model_inputs",
    )
    orders[0]["rank_ep"] = 1.0
    orders[0]["buy_limit_group"] = 1
    with pytest.raises(ValueError, match="shared allowance"):
        issues.ticket_rows(1030, candidates, orders, vector, [0, 120])
