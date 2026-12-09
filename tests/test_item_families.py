"""The convertible-family reference data: ids, doses, membership and the tested pairs."""

import gzip
import json
import re
from pathlib import Path

from ge_advisor import reference_data

MAPPING = Path(__file__).parent / "fixtures" / "api" / "mapping.json.gz"


def test_every_family_item_is_a_catalog_item_with_that_exact_name():
    catalog = {row["id"]: row["name"] for row in json.loads(gzip.open(MAPPING).read())}
    for family in reference_data.load_item_families():
        for item in family.items:
            assert catalog.get(item.item_id) == item.name, item


def test_no_item_is_in_two_families_and_pairs_stay_inside_their_family():
    families = reference_data.load_item_families()
    ids = [item.item_id for family in families for item in family.items]
    assert len(ids) == len(set(ids))
    for family in families:
        members = {item.item_id for item in family.items}
        assert family.pairs and all(a in members and b in members for a, b in family.pairs)
        assert len(set(family.pairs)) == len(family.pairs)
        assert all(a != b for a, b in family.pairs)


def test_dose_families_have_doses_one_to_four_matching_their_names_and_decant_freely():
    families = reference_data.load_item_families()
    doses = [f for f in families if f.kind == "dose"]
    assert len(doses) == 19
    for family in doses:
        assert family.reversible
        assert sorted(item.doses for item in family.items) == [1, 2, 3, 4]
        for item in family.items:
            assert item.name == f"{family.name}({item.doses})"
            assert item.variant == f"({item.doses})"
        by_id = {item.item_id: item for item in family.items}
        # Every tested pair is a smaller dose against the (4).
        assert all(by_id[b].doses == 4 and by_id[a].doses < 4 for a, b in family.pairs)


def test_herb_families_are_one_way_and_pair_grimy_with_clean_and_clean_with_unf():
    herbs = [f for f in reference_data.load_item_families() if f.kind == "herb"]
    assert len(herbs) == 14
    for family in herbs:
        assert not family.reversible
        forms = {item.variant: item for item in family.items}
        assert set(forms) == {"grimy", "clean", "unf"}
        assert all(item.doses == 1 for item in family.items)
        assert forms["clean"].name == family.name
        assert re.fullmatch(r"Grimy [a-z ]+", forms["grimy"].name)
        assert forms["unf"].name.endswith(" potion (unf)")
        assert (forms["grimy"].item_id, forms["clean"].item_id) in family.pairs
        unf = (forms["clean"].item_id, forms["unf"].item_id)
        # R10 did not test Marrentill's unfinished potion, so it carries no pair.
        assert (unf in family.pairs) == (family.name != "Marrentill")


def test_the_pairs_are_r10s_56():
    families = reference_data.load_item_families()
    assert sum(len(f.pairs) for f in families) == 56
    assert sum(len(f.items) for f in families) == 118
