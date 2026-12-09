import pytest

pytest.importorskip("numpy")

from ge_advisor.engine.model import Bucket
from ge_advisor.engine.tax import net_proceeds
from ml import frozen_ask
from ml import learned_exit_price as pricing

T = frozen_ask.FIT_AVAILABLE_AT + 3600


class Curve:
    def __init__(self, sold):
        self.sold = sold
        self.calls = []

    def scenario_units(
        self,
        ts,
        item,
        price,
        qty,
        horizon,
        known,
        bars,
        *,
        start_after_seconds,
        allow_retrospective,
    ):
        self.calls.append((ts, item, price, qty, horizon, start_after_seconds, allow_retrospective))
        return self.sold.get(price)


def market():
    known = list(frozen_ask.prior(T))
    highs = [100.3 + k for k in range(11)] + [1000]
    bars = [Bucket(t, p, 10, 76.6, 10) for t, p in zip(known, highs, strict=True)]
    return known, bars


def test_quartile_and_robust_high_with_integer_salvage_and_exact_tax():
    known, bars = market()
    m = Curve({105: 25, 102: 10, 110: 100})
    d = pricing.decision(m, T, 42, 80, 105, 100, False, known, bars, allow_retrospective=True)
    assert d.ask == 110 and d.reason == "raised" and d.salvage_net == 75
    assert d.candidates == ((105, 25, 200), (102, 10, -250), (110, 100, 2800))
    assert m.calls == [(T, 42, p, 100, 5400, 1800, True) for p in (105, 102, 110)]


def test_fixed_native_size_can_change_winner_on_undersized_source_tape():
    known, bars = market()

    class Size(Curve):
        def scenario_units(self, ts, item, price, qty, horizon, known, bars, **kw):
            return min(qty, self.sold[price])

    m = Size({105: 10, 102: 60, 110: 10})
    assert pricing.choose(m, T, 42, 80, 105, 5, False, known, bars) == 110
    assert pricing.choose(m, T, 42, 80, 105, 100, False, known, bars) == 102


def test_price_at_or_below_after_tax_cost_is_ineligible_and_exemption_keeps_exact_gp():
    known, bars = market()
    m = Curve({105: 1, 102: 15, 110: 1})
    assert net_proceeds(102) == 100
    assert pricing.choose(m, T, 42, 100, 105, 20, False, known, bars) == 110
    assert {r[2] for r in m.calls} == {105, 110}
    assert pricing.choose(m, T, 42, 100, 105, 20, True, known, bars) == 102


def test_fallback_on_missing_side_clock_asset_or_one_missing_prediction():
    known, bars = market()
    m = Curve({105: 10, 102: 12})
    assert pricing.decision(m, T, 42, 80, 105, 100, True, known, bars).reason == "model_abstained"
    assert pricing.choose(None, T, 42, 80, 105, 100, True, known, bars) == 105
    assert (
        pricing.decision(m, T, 42, 80, 105, 100, True, known[1:], bars).reason == "market_coverage"
    )
    assert pricing.decision(m, T, 42, 80, 105, 100, True, known, bars[:5]).reason == "side_coverage"
    future = Bucket(T + 1800, 9999.0, 100, 50.0, 10)
    assert pricing.choose(m, T, 42, 80, 105, 100, True, known, [*bars, future]) == 105


def test_equal_margin_at_tax_boundary_and_gp_tolerance_prefer_native_then_nearest():
    known, _ = market()
    highs = [95.0] * 8 + [100.0] * 4
    bars = [Bucket(t, p, 30, 76, 30) for t, p in zip(known, highs, strict=True)]
    # 99 and 100 both net 98. A near-equal forecast cannot change native.
    assert net_proceeds(99) == net_proceeds(100)
    m = Curve({95: 0, 99: 1.0, 100: 1.00000001})
    assert pricing.choose(m, T, 42, 80, 99, 10, False, known, bars) == 99
    # Equal alternative value above native picks the smaller price displacement.
    m = Curve({95: 2.3, 99: 0, 100: 1.9})
    assert pricing.choose(m, T, 42, 80, 99, 10, False, known, bars) == 100
