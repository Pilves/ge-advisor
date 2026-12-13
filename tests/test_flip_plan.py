"""Schedule selection, whole-unit accounting and read-only board constraints."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from ml import flip_plan as planner  # noqa: E402
from ml.roundtrip.advise import Budget  # noqa: E402
from ml.roundtrip.market import midnight  # noqa: E402

AT = midnight("2026-12-10")
OFFER = dict(
    item_id=42,
    name="example",
    qty=10,
    bid=100,
    ask=110,
    unit_profit=8,
    cost=1000,
    remaining_limit=10,
    expected_marked_gp=11,
)


def mock_board():
    return dict(
        picks=[deepcopy(OFFER)],
        committed=1000,
        cash=2000,
        free_slots=1,
        at=AT,
        training_cutoff=AT - 3600,
        market_receipt=AT - 20,
        catalogue_receipt=AT - 100,
    )


@pytest.mark.parametrize(
    "style,policy", [("active", "repriced"), ("single", "profit"), ("fixed", "joint")]
)
def test_planner_routes_only_the_selected_policy(monkeypatch, style, policy):
    budget = Budget(5000, 2000, free=1)
    token = object()
    calls = []

    def active(market, t, model, b):
        assert market is token and t == AT and b is budget
        calls.append(model["variant"])
        return mock_board()

    def single(market, t, predictors, b, minutes, rule):
        assert market is token and t == AT and b is budget
        assert minutes == 5 and predictors[1]["fit"] == predictors[0]["fit"]
        calls.append(rule)
        return mock_board()

    def fixed(market, t, b):
        assert market is token and t == AT and b is budget
        board = mock_board()
        board["picks"][0].update(
            original_ask=110,
            lower_ask=106,
            original_expected_gp=11,
            original_minutes=40,
            lower_expected_gp=9,
            lower_minutes=20,
        )
        calls.append("joint")
        return board

    monkeypatch.setattr(planner.merchant, "plan", active)
    monkeypatch.setattr(planner.slot_time, "plan", single)
    monkeypatch.setattr(planner.passive, "plan", fixed)
    report = planner.plan(token, AT, budget, style)
    assert report["policy"] == policy and calls == [policy]
    assert report["paper_only"] and report["uncommitted"] == 1000
    assert report["picks"][0]["full_sale_gp"] == 80
    assert report["picks"][0]["expected_marked_gp"] == 11
    assert report["picks"][0]["break_even_ask"] == 102


def test_fixed_quote_output_uses_the_selected_ask_and_whole_unit_tax():
    row = {
        **OFFER,
        "ask": 106,
        "unit_profit": 4,
        "original_ask": 110,
        "lower_ask": 106,
        "lower_expected_gp": 9,
        "lower_minutes": 18.8,
    }
    result = planner.normalize("fixed", row)
    assert result["expected_marked_gp"] == 9 and result["expected_occupied_minutes"] == 18.8
    assert result["full_sale_gp"] == 40
    assert row["expected_marked_gp"] == 11
    for changes in (
        dict(remaining_limit=9),
        dict(qty=10.0),
        dict(unit_profit=5),
        dict(cost=950),
        dict(lower_ask=105),
        dict(bid=0),
    ):
        with pytest.raises(ValueError):
            planner.normalize("fixed", {**row, **changes})


def test_full_board_checks_are_applied_after_scoring(monkeypatch):
    board = mock_board()
    monkeypatch.setattr(planner.merchant, "plan", lambda *_: board)
    monkeypatch.setattr(planner.registry, "load", lambda *_: (None, None))
    for limits in (dict(free=0), dict(ignored={42}), dict(blocked={42})):
        with pytest.raises(ValueError):
            planner.plan(None, AT, Budget(5000, 2000, **limits), "active")
    with pytest.raises(ValueError):
        planner.plan(None, AT, Budget(5000, 999), "active")
    board["picks"] *= 2
    board["committed"] = 2000
    with pytest.raises(ValueError):
        planner.plan(None, AT, Budget(5000, 2000), "active")
    board = mock_board()
    board["market_receipt"] = AT + 1
    with pytest.raises(ValueError):
        planner.plan(None, AT, Budget(5000, 2000), "active")
    with pytest.raises(ValueError):
        planner.plan(None, AT, Budget(5000, 2000), "unused")


def test_overnight_has_one_fixed_clock_and_separate_funding_assumptions(monkeypatch):
    budget = Budget(100000000, 100000000)
    evening = AT + planner.START

    def output(market, at, capital, model):
        assert at == evening and capital == budget.capital
        assert model["fit"]["cutoff"] <= at
        return dict(
            audit=dict(latest=at - 3600, catalogue=at - 50),
            picks={"ml_rank": [dict(**OFFER, depth=5, expected_gp=12.8)]},
        )

    monkeypatch.setattr(planner.overnight, "boards", output)
    board = planner.plan(None, evening, budget, "overnight")
    assert board["policy"] == "ml_rank" and board["picks"][0]["expected_marked_gp"] == 13
    for invalid in (
        Budget(14000000, 400),
        Budget(30000, 30000),
        Budget(100000000, 100000000, free=7),
        Budget(14000000, 14000000, used={42: 1}),
    ):
        with pytest.raises(ValueError):
            planner.plan(None, evening, invalid, "overnight")
    with pytest.raises(ValueError):
        planner.plan(None, evening + 1, budget, "overnight")


def test_future_times_and_incompatible_arguments_are_rejected_before_io():
    args = SimpleNamespace(style="overnight", at=None, account_db=None, evening=AT, exclude=[])
    with pytest.raises(ValueError, match="observed"):
        planner.decision(args, AT)
    args.style = "active"
    with pytest.raises(ValueError, match="evening"):
        planner.decision(args, AT)
    args.evening = None
    args.at = "2026-12-11T00:00:00Z"
    with pytest.raises(ValueError, match="observed"):
        planner.decision(args, AT)
