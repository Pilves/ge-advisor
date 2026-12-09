"""Transparent exit scenarios, not probabilistic loss bounds."""

import math
import statistics

from ge_advisor.engine.model import ItemData
from ge_advisor.engine.tax import net_proceeds


def exit_scenario(item: ItemData, bid: int) -> dict:
    """Lower-decile historical hourly instant-sell price, capped by recent median sell prints.

    This is a disclosed stress reference, not a future executable price or a maximum loss.
    """
    lows = sorted(b.avg_low for b in item.baseline if b.avg_low is not None and b.avg_low > 0)
    recent = [b.avg_low for b in item.recent if b.avg_low is not None and b.avg_low > 0]
    if not lows or not recent:
        return {}
    reference = max(
        1, math.floor(min(lows[max(0, math.ceil(len(lows) * 0.1) - 1)], statistics.median(recent)))
    )
    return {
        "stress_exit": reference,
        "exit_loss_per_unit": max(0, bid - net_proceeds(reference, item.exempt)),
    }
