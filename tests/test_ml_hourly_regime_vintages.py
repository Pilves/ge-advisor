import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml.hourly_regime_vintages import HOUR, window_receipt  # noqa: E402


def test_issue_inputs_omit_blind_hour_and_keep_late_vintage_and_missing_distinct():
    t = 20 * HOUR
    earliest = t - 13 * HOUR
    inputs = {s: s + HOUR for s in range(earliest, t, HOUR)}
    inputs[t - HOUR] = t + 400
    assert window_receipt(inputs, t, range(-13, -1)) == t - HOUR
    inputs[earliest] = t + 1
    assert window_receipt(inputs, t, range(-13, -1)) == t + 1
    del inputs[t - 4 * HOUR]
    assert window_receipt(inputs, t, range(-13, -1)) is None
