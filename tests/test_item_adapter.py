"""Public study records must retain their Python types across native evaluation."""

from dataclasses import replace

import pytest
import test_engine_score as session
import test_overnight_rule as night

from ge_advisor.engine import filters, overnight_rule, score


@pytest.mark.parametrize("patched", [False, True])
@pytest.mark.parametrize(
    ("scale", "delta", "buy", "sell"),
    [(1, 0, 7_200, 3_000), (0.1, 0.125, 720.125, 300.0)],
)
def test_research_volume_types_survive_policy_overrides(
    monkeypatch, patched, scale, delta, buy, sell
):
    starts, bars = session.recent_window(vol_mult=scale)
    bars[0] = replace(bars[0], low_vol=bars[0].low_vol + delta)
    original = tuple(bars)
    item = session.make_item(window=(starts, bars))
    if patched:
        seen = []

        def observe(recent):
            seen.append(recent)

        monkeypatch.setattr(filters, "sellers_dominated", observe)
    result = score.evaluate(item, session.P, session.CTX)
    assert result.passed
    for key, expected in (("xvol_buy", buy), ("xvol_sell", sell)):
        assert result.numbers[key] == expected
        assert type(result.numbers[key]) is type(expected)
    assert item.recent is bars
    assert all(a is b for a, b in zip(original, bars, strict=True))
    if patched:
        assert seen and seen[0] is bars


def test_overnight_read_preserves_fractional_hourly_volumes_and_input_records():
    item = night.item(night.market(vol=5_000.25))
    history, known = item.baseline, item.baseline_ts
    result = overnight_rule.evaluate(item, night.P, night.CTX)
    assert result.passed
    assert result.numbers["gp_per_day_7d"] == 251_712_585.0
    assert item.baseline is history and item.baseline_ts is known
