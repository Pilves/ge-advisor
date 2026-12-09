import gzip
import json
import random
from importlib.resources import files
from pathlib import Path

import pytest

from ge_advisor.engine.tax import (
    ROUND_ASK_MAX,
    TAX_CAP,
    break_even_ask,
    net_proceeds,
    off_round_ask,
    tax,
    unit_profit,
)
from ge_advisor.reference_data import load_tax_exempt

MAPPING = Path(__file__).parent / "fixtures" / "api" / "mapping.json.gz"
CAP_START = 250_000_000  # first price where 2% reaches TAX_CAP


def assert_minimal_break_even(cost: int) -> None:
    be = break_even_ask(cost)
    assert net_proceeds(be) >= cost
    assert net_proceeds(be - 1) < cost


@pytest.mark.parametrize(
    ("price", "expected"),
    [
        (49, 0),
        (50, 1),
        (99, 1),
        (1_200, 24),
        (10_000_000, 200_000),
        (300_000_000, 5_000_000),
    ],
)
def test_tax_brief_vectors(price, expected):
    assert tax(price) == expected


def test_break_even_brief_vector():
    assert break_even_ask(1000) == 1020


def test_prices_below_50_are_untaxed_by_flooring_alone():
    assert [tax(p) for p in range(50)] == [0] * 50
    assert tax(50) == 1


def test_cap_boundary():
    assert tax(CAP_START - 1) == TAX_CAP - 1
    assert tax(CAP_START) == TAX_CAP
    assert tax(CAP_START + 1) == TAX_CAP
    # net(249,999,999) == net(250,000,000) == 245,000,000: the last uncapped step reaches the
    # same net as the first capped price, so the cheaper price wins.
    assert break_even_ask(244_999_999) == 249_999_998
    assert break_even_ask(245_000_000) == 249_999_999
    assert break_even_ask(245_000_001) == 250_000_001
    assert break_even_ask(300_000_000) == 300_000_000 + TAX_CAP


def test_break_even_minimal_exhaustive_small_costs():
    for cost in range(1, 20_001):
        assert_minimal_break_even(cost)


def test_break_even_minimal_around_cap():
    for cost in range(244_990_000, 245_010_001):
        assert_minimal_break_even(cost)


def test_break_even_minimal_random_large_costs():
    # Up to 3e9 so prices exceed int32, as the API docs warn they can.
    rng = random.Random(20261117)
    for _ in range(20_000):
        assert_minimal_break_even(rng.randint(1, 3_000_000_000))


def test_break_even_zero_cost():
    assert break_even_ask(0) == 0


@pytest.mark.parametrize("price", [0, 49, 50, 1_200, 300_000_000, 3_000_000_000])
def test_exempt(price):
    assert tax(price, exempt=True) == 0
    assert net_proceeds(price, exempt=True) == price
    assert break_even_ask(price, exempt=True) == price


@pytest.mark.parametrize("bad", [1.0, 1200.0, True, False])
def test_rejects_non_int(bad):
    with pytest.raises(TypeError):
        tax(bad)
    with pytest.raises(TypeError):
        net_proceeds(bad)
    with pytest.raises(TypeError):
        break_even_ask(bad)
    with pytest.raises(TypeError):
        unit_profit(bad, 1000)
    with pytest.raises(TypeError):
        unit_profit(1000, bad)


def test_rejects_negative():
    with pytest.raises(ValueError):
        tax(-1)
    with pytest.raises(ValueError):
        net_proceeds(-1)
    with pytest.raises(ValueError):
        break_even_ask(-1)
    with pytest.raises(ValueError):
        unit_profit(-1, 1000)
    with pytest.raises(ValueError):
        unit_profit(1000, -1)


def test_unit_profit_worked_example():
    # Buy at 1,000 and sell at 1,100: tax = 1,100 * 2 // 100 = 22, so 1,100 - 22 - 1,000 = 78.
    assert unit_profit(1_000, 1_100) == 78
    assert unit_profit(1_000, 1_100, exempt=True) == 100
    # One gp under break-even (1,020) loses: 1,019 - 20 - 1,000.
    assert unit_profit(1_000, 1_019) == -1
    assert unit_profit(1_000, 1_020) == 0


# --- exempt list data integrity -------------------------------------------------------------


def _exempt_entries() -> list[dict]:
    text = files("ge_advisor.data").joinpath("tax_exempt.json").read_text(encoding="utf-8")
    return json.loads(text)


def _mapping_names() -> dict[int, str]:
    with gzip.open(MAPPING, "rt", encoding="utf-8") as f:
        return {row["id"]: row["name"] for row in json.load(f)}


def test_exempt_entries_match_mapping():
    names = _mapping_names()
    for entry in _exempt_entries():
        assert set(entry) == {"id", "name", "note"}
        assert isinstance(entry["id"], int) and isinstance(entry["note"], str)
        assert entry["id"] in names, entry
        assert entry["name"].casefold() == names[entry["id"]].casefold(), entry


def test_exempt_ids_unique():
    ids = [e["id"] for e in _exempt_entries()]
    assert len(ids) == len(set(ids))


def test_exempt_count():
    # The WIKI_FINDINGS table has 45 rows and lists 66 GE-tradeable ids: 38 rows with one id, plus
    # Energy potion (4 doses) and 6 ammo rows (base + 3 poisoned each). DECISIONS #7 drops the 21
    # ambiguous ids (energy potion (1)-(3), 18 poisoned ammo), leaving one id per row: 45.
    assert len(load_tax_exempt()) == 45


def test_ambiguous_items_are_taxed():
    energy_potion_1_to_3 = {3014, 3012, 3010}
    poisoned_ammo = {
        883, 5616, 5622, 812, 5628, 5635, 885, 5617, 5623,
        813, 5629, 5636, 887, 5618, 5624, 814, 5630, 5637,
    }  # fmt: skip
    assert load_tax_exempt().isdisjoint(energy_potion_1_to_3 | poisoned_ammo)


# --- Asks off multiples of 50 ------------------------------------------------------------------


def test_an_ask_1_gp_under_a_multiple_of_50_nets_the_same_up_to_the_cap():
    """The identity off_round_ask rests on, checked at every multiple of 50 up to 10M and around
    the cap, and where it stops: the first multiple past CAP_START (250,000,050)."""
    multiples = [*range(50, 10_000_001, 50), *range(CAP_START - 50_000, CAP_START + 1, 50)]
    assert all(net_proceeds(m - 1) == net_proceeds(m) for m in multiples)
    assert ROUND_ASK_MAX == CAP_START
    for m in range(CAP_START + 50, CAP_START + 50_001, 50):
        assert net_proceeds(m - 1) == net_proceeds(m) - 1  # both capped: 1 gp less
    # Off the multiples, 1 gp lower always nets 1 gp less below the cap.
    assert all(net_proceeds(p - 1) == net_proceeds(p) - 1 for p in range(51, 100_000) if p % 50)


@pytest.mark.parametrize(
    ("ask", "exempt", "expected"),
    [
        (49, False, 49),  # untaxed anyway
        (50, False, 49),  # 50 - 1 tax = 49 = 49 - 0
        (99, False, 99),
        (100, False, 99),
        (149, False, 149),
        (150, False, 149),
        (1, False, 1),
        (0, False, 0),  # a multiple of 50, but no price
        (1_250, True, 1_250),  # exempt: 1 gp lower is 1 gp less
        (150, True, 150),
        (CAP_START, False, CAP_START - 1),  # the last multiple where the net is equal
        (CAP_START + 50, False, CAP_START + 50),  # capped tax: 1 gp lower is 1 gp less
        (2_147_483_600, False, 2_147_483_600),
    ],
)
def test_off_round_ask_at_the_boundaries(ask, exempt, expected):
    assert off_round_ask(ask, exempt) == expected


def test_off_round_ask_never_changes_the_net_and_never_goes_under_break_even():
    rng = random.Random(25)
    asks = [*range(0, 20_000), *(rng.randrange(0, 2**31 - 1) for _ in range(20_000))]
    asks += [m for c in (CAP_START, CAP_START + 50) for m in range(c - 500, c + 500)]
    for ask in asks:
        for exempt in (False, True):
            lower = off_round_ask(ask, exempt)
            assert lower in (ask, ask - 1)
            assert net_proceeds(lower, exempt) == net_proceeds(ask, exempt)
    for cost in range(1, 30_000):  # break-even is never a multiple of 50, so never moved
        be = break_even_ask(cost)
        assert be % 50 != 0 and off_round_ask(be) == be


def test_off_round_ask_rejects_non_int():
    with pytest.raises(TypeError):
        off_round_ask(1_250.0)
