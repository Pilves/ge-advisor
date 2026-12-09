from types import SimpleNamespace

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import bank_relist_price as price  # noqa: E402
from ml import bank_relist_price_training as training  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402

TS = 9030


def market():
    receipts = {start: start + 315 for start in range(0, 13000, 300)}
    records = {(1, start): Bar(Side(60, 10), None) for start in receipts}
    for t, p in ((8100, 70), (8400, 90), (8700, 110)):
        records[1, t] = Bar(Side(60, 5), Side(p, 9))
    return records, receipts


def test_receipt_time_floor_quantile_and_missing_bar_fallback():
    records, receipts = market()
    records[1, 9000] = Bar(Side(1, 200), Side(1000000, 100000))
    records[1, 7800] = Bar(Side(1, 2), Side(1000, 0))
    assert price.price_menu(TS, 1, 125, records, receipts) == [80, 100, 125]
    assert price.price_menu(TS, 1, 100, records, receipts) == [80, 100]
    receipts[8700] = TS
    assert price.choose_price("flow_price", None, TS, 1, 100, 125, 10, records, receipts) == 125
    receipts[8700] = 9015
    del records[1, 8100]
    assert price.price_menu(TS, 1, 125, records, receipts) == [125]


def test_projection_and_original_tie_and_positive_below_basis_recovery():
    assert price.nonincreasing([0.6, 0.1, 0.5]) == pytest.approx([0.6, 0.3, 0.3])
    assert price.nonincreasing([0.1, 0.5, 0.8]) == pytest.approx([1.4 / 3] * 3)
    assert price.best_price([80, 100, 120], [0.5] * 3, [0] * 3, 100, 1) == 100
    records, receipts = market()
    assert price.choose_price("flow_price", None, TS, 1, 150, 180, 8, records, receipts) == 80
    # Constant fill estimate scores the largest recovery per unit.
    model = dict(schema=price.SCHEMA, features=list(price.FEATURES), cutoff=TS, base=0.5, trees=[])
    assert price.choose_price("learned_price", model, TS, 1, 150, 180, 8, records, receipts) == 180
    model["cutoff"] = TS + 1
    with pytest.raises(ValueError, match="trained before"):
        price.choose_price("learned_price", model, TS, 1, 150, 180, 8, records, receipts)


def test_fills_use_whole_bars_half_volume_fee_correct_and_common_terminal_mark():
    records, receipts = market()
    for t, p, vol in [(9000, 999, 1000), (9300, 95, 5), (9600, 125, 3), (10800, 999, 1000)]:
        records[1, t] = Bar(Side(20, 10), Side(p, vol))
    state = SimpleNamespace(
        issue=30,
        decision=TS,
        item_id=1,
        held=5,
        bid=100,
        ask=125,
        entry_spread=64,
        now_units=1,
        known_at=12630,
        recent_fill_fraction=0,
    )
    actions = list(training.actions(state, records, receipts, False, 13000))
    assert [(a[7], a[9], a[10], a[11]) for a in actions] == [
        (80, 79, 59, 3),
        (100, 98, 59, 1),
        (125, 123, 59, 1),
    ]
    state.entry_spread = 65
    exempt = list(training.actions(state, records, receipts, True, 13000))
    assert [(a[7], a[9]) for a in exempt] == [(80, 80), (100, 100), (125, 125)]
    receipts[9300] = 12631
    with pytest.raises(ValueError, match="receipt window"):
        list(training.actions(state, records, receipts, True, 13000))
