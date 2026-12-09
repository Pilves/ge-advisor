"""Historical exit scenario: shown for information, it does not size or cap an offer."""

from dataclasses import replace

from ge_advisor.engine.model import Bucket, ItemData
from ge_advisor.engine.risk import exit_scenario


def test_historical_exit_scenario_uses_tax_and_recent_price_floor():
    rows = [Bucket(i * 3600, 120, 10, 100 + i, 10) for i in range(10)]
    item = ItemData(1, "Item", 1000, False, [0], [Bucket(0, 110, 10, 90, 10)], baseline=rows)
    assert exit_scenario(item, 100) == {"stress_exit": 90, "exit_loss_per_unit": 11}
    assert exit_scenario(replace(item, exempt=True), 100)["exit_loss_per_unit"] == 10
    # Lower-decile historical price is used when recent trades are higher.
    historic = exit_scenario(replace(item, recent=rows[-3:]), 110)
    assert historic == {"stress_exit": 100, "exit_loss_per_unit": 12}
    assert exit_scenario(replace(item, baseline=()), 100) == {}
