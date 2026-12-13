from types import SimpleNamespace as Record

from ml import merchant_volume_owner as check
from ml.selloff_execution import Bar, Side


def test_volume_is_only_for_the_active_fraction_of_a_bar():
    side = Side(102, 300)
    assert check.overlap(side, 0, 500, 7000) == Side(102, 6)
    assert check.overlap(side, 300000, 3000, 400000) == Side(102, 100)
    assert check.overlap(side, 300000, 300000, 600000) == side
    assert check.overlap(side, 300000, 600000, 610000) is None
    assert check.overlap(side, 0, 0, 0) is None
    assert check.overlap(None, 0, 12000, 19000) is None


def test_unknown_outcomes_keep_both_possible_extremes():
    def row(flag):
        return dict.fromkeys(check.SHARES, flag)

    result = check.count(
        [(0, row(True)), (1, row(False)), (1, row(True)), (None, row(True)), (None, row(False))]
    )
    assert (result["attempts"], result["unknown"], result["yes"], result["no"]) == (5, 2, 2, 1)
    for value in result["models"].values():
        assert value == dict(
            predicted=3,
            predicted_resolved=2,
            observed_and_predicted=1,
            missed=1,
            false_positive=1,
            predicted_unknown=1,
            excess_min=-1,
            excess_max=1,
        )
    assert check.count([]) == {"attempts": 0}


def test_crossing_requires_posted_terms_and_correct_market_side():
    seen = []

    def take(price, side, buy, large, scale, queue, tail):
        seen.append((price, side.volume, buy, scale, queue))
        return int(side.volume * scale), 0

    live = Record(
        position=lambda *args: None,
        scale_at=lambda *args: (0.1, False),
        tail_at=lambda *args: 0,
        _queue=lambda *args: (0, True),
        take=take,
    )
    table = {"g0b.json": {"buy": {}, "sell": {}}}
    row = Record(item_id=555, ts=1, price=10)
    bars = Record(history=lambda *args: [], get=lambda item, time: Bar(Side(9, 300), Side(10, 300)))
    x = check.simulated(live, bars, table, row, (1000, 200000), True)
    assert x["fitted"] and not x["through"]
    assert seen[0] == (10, 199, True, 0.1, 0)
    y = check.simulated(live, bars, table, row, (1000, 601000), True)
    assert y["through"]
    z = check.simulated(live, bars, table, row, (1000, 601000), False)
    assert z["fitted"] and not z["through"]
