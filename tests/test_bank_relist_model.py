from collections import Counter
from types import SimpleNamespace

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import bank_relist_model as model  # noqa: E402
from ml import bank_relist_training as train  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402

ISSUE = 30
DECISION = ISSUE + 5 * train.STEP


def market():
    grid = range(0, 13000, 300)
    receipts = {start: start + 315 for start in grid}
    tape = {(1, start): Bar(Side(100, 4), Side(105, 4)) for start in grid}
    return tape, receipts


def test_features_require_actual_receipts_and_ignore_open_bars():
    tape, receipts = market()
    tape[1, 9000] = Bar(Side(1, 9999), Side(9999, 9999))
    tape[1, 8700] = Bar(Side(90, 2), Side(120, 9))
    f, mark = model.lot_features(DECISION, 1, 100, 120, 10, tape, receipts)
    assert f["recent_fill_fraction"] == 0.4
    assert mark == 89
    receipts[8700] = DECISION
    assert model.lot_features(DECISION, 1, 100, 120, 10, tape, receipts) is None


def test_banked_partial_pair_uses_same_valuation_and_equal_posted_windows():
    tape, receipts = market()
    row = SimpleNamespace(ts=ISSUE, item_id=1, bid=100, ask=120, qty=4)
    for start, volume in [(9000, 1000), (9300, 3), (10800, 1000), (11100, 6)]:
        tape[1, start] = Bar(Side(90, 4), Side(120, volume))
    # Place no seller-side prints at the final bars after the shared 90-GP print.
    for t in (11400, 11700, 12000, 12300):
        tape[1, t] = Bar(None, Side(105, 4))
    result = list(train.group_rows(row, tape, receipts, False, 13000, Counter()))
    assert len(result) == 1
    r = result[0]
    assert (r["held"], r["now_units"], r["later_units"]) == (4, 1, 3)
    assert r["now_gp"] == 118 - 89
    assert r["later_gp"] == 3 * (118 - 89)
    receipts[9300] = 13000
    assert not list(train.group_rows(row, tape, receipts, False, 13000, Counter()))


def test_fit_embargo_and_runtime_score_match_manual_fraction():
    tape, receipts = market()
    f, mark = model.lot_features(DECISION, 1, 100, 120, 4, tape, receipts)
    template = dict(**f, decision=100, held=4, now_units=2, later_units=1)
    rows = pd.DataFrame([dict(**template, known_at=4000), dict(**template, known_at=5000)])
    fit = model.fit(rows, cutoff=5000)
    assert fit["rows"] == 1
    expected = (118 - mark) * 4 * 0.25
    assert model.predict_increment(fit, DECISION, 1, 100, 120, 4, tape, receipts) == pytest.approx(
        expected
    )
    with pytest.raises(ValueError, match="training cutoff"):
        model.predict_increment(fit, 4000, 1, 100, 120, 4, tape, receipts)
