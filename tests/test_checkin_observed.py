"""Bounds under cancellations and claims based on exact or better public prices."""

from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

from ml.checkin_exit.execution import Share  # noqa: E402
from ml.checkin_observed.history import (  # noqa: E402
    MS,
    Evidence,
    Flow,
    Observations,
    Record,
    bounds,
    signals,
)
from ml.checkin_observed.report import compare, observation  # noqa: E402


@pytest.mark.parametrize(
    "clock,expected",
    [(0, ((1, 12), (0, 12))), (1, ((1, 12), (0, 13))), (MS - 1, ((1, 12), (0, 13)))],
)
def test_edges_do_not_assign_the_last_exact_boundary_to_the_previous_window(clock, expected):
    assert bounds(clock, 1, False) == expected[0]
    assert bounds(clock, 1, True) == expected[1]


def test_widen_only_if_cancelled_by_the_deadline():
    assert Evidence(8, 2, 4, True).interval(False) == (2, 4)
    assert Evidence(8, 2, 4, True).interval(True) == (2, 8)
    assert Evidence(8, 2, 4, False).interval(True) == (2, 4)
    with pytest.raises(ValueError):
        Evidence(7, 8, 8, True)


def test_same_price_fractional_units_and_allowance_resets():
    market = Flow(
        143,
        143,
        ((1, 45, True), (2, 55, True), (49, 1000, False), (50, 150, False), (51, 100, False)),
    )
    assert market.estimate(Share(100, 10), 200, 3) == 6
    assert market.estimate(Share(100, 0), 200, 3) == 3
    assert market.estimate(Share(100, 10), 200, 0) == 126


def test_cancellation_uncertainty_is_not_evidence_of_a_filled_order():
    flow = Flow(11, 11, ((1, 100, True),))
    records = [
        Record(1, 1, 9, 100, True, Evidence(20, 0, 0, True), flow, flow),
        Record(1, 2, 9, 100, True, Evidence(5, 5, 5, False), flow, flow),
    ]
    info = observation(records)
    assert info["lower"] == 50 and info["unit_lower"] == 20
    assert info["recorded_upper"] == 50 and info["standing_upper"] == 100
    a = compare(records, Share(100, 100), False)
    assert a["standing_error"] == 0 and a["recorded_error"] == 25
    assert a["below"] == 0 and a["above"] == 0 and a["inside"] == 2
    b = compare(records, Share(100, 10), False)
    assert b["below"] == 1 and b["above"] == 0 and b["inside"] == 1


def test_missing_and_late_bars_keep_their_position_on_the_clock():
    market = SimpleNamespace(
        index={1: 0},
        stop=13 * 300,
        five=SimpleNamespace(
            start=0,
            seen=[0, 630, 929, 1215] + [0] * 9,
            bars={
                (2, 0): dict(low=9.1, lv=10, high=10, hv=4),
                (3, 0): dict(low=9, lv=8, high=15, hv=20),
            },
        ),
    )
    purchase = signals(market, 0, 1, 1, 9, True, False)
    assert purchase.valid == 2 and purchase.expected == 11
    assert purchase.events == ((2, 8, True),)
    sale = signals(market, 0, 1, 1, 10, False, False)
    assert sale.events == ((1, 4, True), (2, 20, False))


def test_family_overlap_includes_an_offline_fill_that_may_have_started_earlier():
    source = Observations.__new__(Observations)
    source.fills = {1: [(10, 20000, 21000)], 2: [(11, 25000, 100000000)]}
    assert not source.overlap((1,), 10, 20000)
    assert source.overlap((1, 2), 10, 20000)
    assert not source.overlap((1, 2), 10, 140000000)
