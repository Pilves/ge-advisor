"""Quantity checks use the same event parser and per-side account reconciliation as the study."""

from contextlib import closing
from itertools import product
from types import SimpleNamespace as Record

import pytest
from test_policy_fill_labels import T, event, save
from test_stack_completion_labels import sell

from ge_advisor import db

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("scipy")

from ml import merchant_units as study  # noqa: E402
from ml.owner_quantity_labels import bounded_offers, offers  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402


def test_partial_bid_then_sale_in_same_slot_at_same_millisecond():
    end = T + 600_000
    with closing(db.connect(":memory:")) as conn:
        db.migrate(conn)
        save(
            conn,
            [
                event(T, "placed"),
                event(end, "fill", 2, units=2),
                event(end + 1, "fill", 3, units=1),
                event(end + 2, "cancelled", 3),
                event(end + 3, "cleared", 3),
                sell(end + 3, "placed"),
                sell(end + 20, "fill", 4, units=4),
                sell(end + 25, "cancelled", 4),
            ],
            until=end + 700_000,
        )
        (bid,) = bounded_offers(conn, side="buy", horizon_seconds=600)
        (listing,) = bounded_offers(conn, side="sell", horizon_seconds=600)
        assert bid[0] != listing[0]
        assert (bid[1]["lower"], bid[1]["upper"]) == (2, 2)
        assert (listing[1]["lower"], listing[1]["upper"]) == (4, 4)
        assert list(offers(conn, horizon_seconds=600)) == [listing[1]]
        with pytest.raises(ValueError, match="buy or sell"):
            list(bounded_offers(conn, side="unknown"))


def test_absolute_error_bounds_share_one_observed_counter_for_both_predictions():
    for low, high, a, b in product(range(7), repeat=4):
        if low > high:
            continue
        estimates = dict.fromkeys(study.SHARES, a)
        estimates["fitted"] = b
        obs = study.Observation(6, low, high, estimates)
        errors = [abs(a - u) / 6 for u in range(low, high + 1)]
        changes = [abs(a - u) / 6 - abs(b - u) / 6 for u in range(low, high + 1)]
        assert obs.errors("quarter") == pytest.approx(
            (min(errors), max(errors), min(changes), max(changes))
        )


def test_stacks_have_equal_weight_and_unknown_fractions_stay_unknown():
    a = study.Observation(1, 1, 1, dict.fromkeys(study.SHARES, 1))
    b = study.Observation(1000, 0, 500, dict.fromkeys(study.SHARES, 0))
    totals = study.aggregate([a, b])
    assert totals["observed"] == [0.5, 0.75] and totals["resolved"] == 1
    row = totals["models"]["fitted"]
    assert row["fraction"] == 0.5 and row["absolute_error"] == [0, 0.25]
    assert row["error_change_vs_fitted"] == [0, 0] and row["resolved_error"] == 0
    assert study.aggregate([b])["models"]["tenth"]["resolved_error"] is None
    assert study.aggregate([]) == {"offers": 0}
    with pytest.raises(ValueError):
        study.Observation(2, 2, 1, dict.fromkeys(study.SHARES, 1))
    with pytest.raises(ValueError):
        study.Observation(2, 0, 1, dict.fromkeys(study.SHARES, 3))


def test_keep_censored_bounds_and_detect_counter_conflicts():
    row = Record(qty=9, price=6, item_id=25, label=None)
    data = dict(total=9, price=6, item_id=25, placed_ms=1000, lower=0, upper=7)
    assert study.interval(data, row, 1000) == (0, 7)
    row.label = 1
    assert study.interval(data, row, 1000) == (1, 7)
    assert study.interval(None, row, 1000) == (1, 9)
    row.label = 0
    assert study.interval(data, row, 1000) == (0, 0)
    with pytest.raises(ValueError, match="disagree"):
        study.interval({**data, "lower": 1}, row, 1000)
    with pytest.raises(ValueError, match="terms"):
        study.interval(data, row, 1001)


def test_partial_exposure_and_multiple_bars_never_exceed_order_size():
    live = Record(
        position=lambda *args: None,
        scale_at=lambda *args: (0.1, False),
        tail_at=lambda *args: 0,
        _queue=lambda *args: (0, True),
        take=lambda price, side, buy, large, scale, queue, tail: (int(side.volume * scale), 0),
    )
    market = Record(history=lambda *args: [], get=lambda *args: Bar(Side(9, 300), Side(10, 300)))
    table = {"g0b.json": {"buy": {}, "sell": {}}}
    row = Record(item_id=555, ts=150, price=10, qty=31)
    buy = study.units(live, market, table, row, (150000, 600000), True)
    sell_side = study.units(live, market, table, row, (150000, 600000), False)
    assert buy == dict(
        fitted=31, half=22, quarter=10, tenth=4, buy_quarter=10, sell_quarter=31, through=30
    )
    assert sell_side == {**buy, "through": 0, "buy_quarter": 31, "sell_quarter": 10}
