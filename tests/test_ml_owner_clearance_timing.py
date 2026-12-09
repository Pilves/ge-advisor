import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from ml import owner_clearance_timing as study  # noqa: E402


def event(t, kind, *, offline=False, unobserved=False, since=None):
    return dict(t_ms=t, type=kind, offline=offline, unobserved=unobserved, since=since)


def test_exact_clear_at_boundary_includes_its_timestamp_and_preserves_milliseconds():
    start = 100_000
    records = [
        event(start, "completed"),
        event(start + 10_000, "cleared"),
    ]
    assert study.clearance_lag(records, start, False) == (
        10_000,
        {0: 0, 10: 1, 60: 1, 300: 1, 1800: 1},
    )
    instant, states = study.clearance_lag([event(start, "cleared")], start, False)
    assert instant == 0 and states[0] == 1


def test_offline_bounds_and_an_unobserved_clear_do_not_imply_an_exact_lag():
    start = 100_000
    records = [event(start, "cancelled"), event(161_000, "cleared", offline=True, since=112_000)]
    lag, states = study.clearance_lag(records, start, False)
    assert lag is None and states == {0: 0, 10: 0, 60: None, 300: 1, 1800: 1}
    unknown = [
        event(start, "completed"),
        event(115_000, "collected"),
        event(120_000, "cleared", unobserved=True),
    ]
    assert study.clearance_lag(unknown, start, True) == (
        None,
        {0: 0, 10: 0, 60: None, 300: None, 1800: None},
    )


def test_only_reuse_at_same_issue_is_a_sensitive_decision():
    paths = {
        "0.5": {
            "engine": {
                "decisions": [
                    {"ts": 100, "action": "accepted"},
                    {"ts": 200, "action": "busy"},
                    {"ts": 300, "action": "accepted"},
                ],
                "account": {
                    "ledger": [
                        {"event": "released", "ts": 100, "purchased_units": 4, "sold_at_ask": 4},
                        {"event": "released", "ts": 200, "purchased_units": 1, "sold_at_ask": 1},
                        {"event": "released", "ts": 300, "purchased_units": 3, "sold_at_ask": 2},
                    ]
                },
            }
        }
    }
    assert study.grid_use(paths)["0.5"]["engine"] == {
        "sold_at_ask": 1,
        "missed_bid": 0,
        "forced_sale_or_residual_stock": 1,
    }
