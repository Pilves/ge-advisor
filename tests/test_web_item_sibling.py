"""The item page's "vs sibling" rows (web.app.sibling_views, ratio_chart)."""

import math

from ge_advisor.engine.indicators import Pair, Spread
from ge_advisor.screener import Relative
from ge_advisor.web.app import ratio_chart, sibling_views

P3, P4, OTHER = 139, 2434, 4151


def relative(values, z=-2.5):
    spread = Spread(Pair(P3, P4, 3, 4), tuple(range(len(values))), tuple(values), 0.01, 0.02, z)
    return Relative((spread,), {}, {P3: 2_850.0, P4: 4_000.0})


def test_each_side_of_a_pair_reads_it_from_its_own_side():
    values = [0.02, None, 0.0, -0.04]
    (leg,) = sibling_views(relative(values), P3)
    assert leg["partner"].item_id == P4 and leg["per_dose"]
    assert (leg["own_price"], leg["partner_price"]) == (950.0, 1_000.0)
    assert leg["z"] == -2.5 and math.isclose(leg["ratio"], math.exp(-0.04))
    assert math.isclose(leg["usual"], math.exp(0.01))
    (other,) = sibling_views(relative(values), P4)
    assert other["partner"].item_id == P3 and other["z"] == 2.5
    assert math.isclose(other["ratio"], math.exp(0.04)) and other["own_price"] == 1_000.0
    assert sibling_views(relative(values), OTHER) == []


def test_the_sparkline_breaks_at_gaps_and_draws_the_usual_band():
    chart = ratio_chart([0.02, 0.01, None, 0.0, -0.04], 0.0, 0.01)
    assert len(chart["segments"]) == 2  # two runs of values either side of the gap
    top, bottom = chart["band"]
    assert top < chart["mean_y"] < bottom  # SVG y grows downwards
    assert chart["last"][0] == 240.0
    assert ratio_chart([None, 0.01], 0.0, 0.01) == {}
