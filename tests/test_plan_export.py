import json

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

from ml import plan_export as export  # noqa: E402


def example():
    return dict(
        paper_only=True,
        style="active",
        policy="repriced",
        at="2026-12-10T00:00:00+00:00",
        market_receipt=1000,
        catalogue_receipt=800,
        training_cutoff=400,
        cash=14_000_000,
        capital=14_000_000,
        free_slots=8,
        committed=400,
        uncommitted=13_999_600,
        picks=[
            dict(
                item_id=555,
                name="Water rune",
                qty=100,
                bid=4,
                ask=5,
                cost=400,
                unit_profit=1,
                remaining_limit=200,
                break_even_ask=4,
                full_sale_gp=100,
                expected_marked_gp=40,
                expected_occupied_minutes=20,
                private_field="test",
            )
        ],
    )


def pack(v):
    return export.compact(v, export.instant("2026-12-10T00:00:00Z"), "active", 14_000_000, 8)


def test_export_whitelists_aggregates_and_validates_every_order():
    actual = pack(example())
    assert len(actual["picks"]) == 1
    assert "private_field" not in actual["picks"][0]
    assert "training_cutoff" not in actual
    for field in ("committed", "free_slots", "cash", "capital", "uncommitted", "market_receipt"):
        bad = example()
        bad[field] = 2**40
        with pytest.raises(ValueError):
            pack(bad)
    for field in ("qty", "unit_profit", "cost", "full_sale_gp", "break_even_ask"):
        bad = example()
        bad["picks"][0][field] += 1
        with pytest.raises(ValueError):
            pack(bad)


def test_export_requires_all_choices_and_escapes_names():
    doc = "<html>" + export.TAG + "[]</script></html>"
    grids = [
        dict(style=style, capital=gp, free=n, picks=[{"name": "</script><script>"}])
        for style in export.flip_plan.POLICIES
        for gp in export.CAPITALS
        for n in range(1, 9)
        if style != "overnight" or n == 8
    ]
    assert len(grids) == 75
    page = export.populate(doc, grids)
    assert page.count("</script>") == 1
    assert json.loads(page.split(export.TAG)[1].split("</script>")[0]) == grids
    for missing in (grids[:-1], grids + [grids[0]], grids[1:] + grids[-1:]):
        with pytest.raises(ValueError):
            export.populate(doc, missing)
